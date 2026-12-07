#!/usr/bin/env python3
"""Compare CPU/GPU physics and run state-based Cartpole PPO on S5000."""

import argparse
from dataclasses import asdict
from importlib.util import find_spec
import math
import os
from pathlib import Path
from time import perf_counter


def package_dir(name):
    spec = find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"Package {name!r} is missing from the overlay")
    return Path(next(iter(spec.submodule_search_locations)))


def physics(args, wp=None):
    import mujoco
    import numpy as np

    if wp is not None:
        import mujoco_warp as mjw

    assets = {
        "Cartpole": package_dir("mjlab") / "tasks/cartpole/cartpole.xml",
        "Humanoid": package_dir("mujoco_warp") / "test_data/humanoid/humanoid.xml",
        "G1": package_dir("mjlab") / "asset_zoo/robots/unitree_g1/xmls/g1.xml",
    }
    for name, path in assets.items():
        if name == "G1":
            spec = mujoco.MjSpec.from_file(str(path))
            spec.worldbody.add_geom(
                name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1]
            )
            model = spec.compile()
        else:
            model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        if wp is not None:
            model_gpu = mjw.put_model(model)
            model_gpu.opt.graph_conditional = False
            if name == "G1":
                data_gpu = mjw.put_data(model, data, nconmax=128, njmax=256)
            else:
                data_gpu = mjw.put_data(model, data)
        peak = {"qpos": 0.0, "qvel": 0.0}
        peak_ratio = {"qpos": 0.0, "qvel": 0.0}
        contact_steps = 0
        for step in range(args.physics_steps):
            data.ctrl[:] = 0.01 * math.sin((step + 1) * 0.25)
            if wp is not None and model.nu:
                data_gpu.ctrl.assign(data.ctrl.astype(np.float32)[None, :])
            mujoco.mj_step(model, data)
            contact_steps += int(data.ncon > 0)
            if wp is not None:
                mjw.step(model_gpu, data_gpu)
            for field in peak:
                reference = getattr(data, field)
                if not np.isfinite(reference).all():
                    raise RuntimeError(f"{name} step {step + 1}: nonfinite CPU {field}")
                if wp is None:
                    continue
                result = getattr(data_gpu, field).numpy()[0]
                if not np.isfinite(result).all():
                    raise RuntimeError(f"{name} step {step + 1}: nonfinite GPU {field}")
                error = np.abs(result - reference)
                ratio = error / (args.atol + args.rtol * np.abs(reference))
                peak[field] = max(peak[field], float(error.max()))
                peak_ratio[field] = max(peak_ratio[field], float(ratio.max()))
        print(
            f"{name}: steps={args.physics_steps} nq={model.nq} nv={model.nv} "
            f"meshes={model.nmesh} CPU_contact_steps={contact_steps}"
        )
        if wp is not None:
            print(f"  max_abs_error={peak} max_tolerance_ratio={peak_ratio}", flush=True)
            if max(peak_ratio.values()) > 1:
                raise RuntimeError(f"{name}: CPU/GPU parity exceeded the requested tolerance")


def check_interop(wp, torch, device):
    stream = wp.Stream(device)
    with wp.ScopedStream(stream):
        array = wp.zeros(4, dtype=wp.float32, device=device)
        tensor = wp.to_torch(array)
        raw = stream.cuda_stream
        external = torch.cuda.ExternalStream(raw, device=tensor.device)
        if tensor.device.type != "musa" or not raw or external.cuda_stream != raw:
            raise RuntimeError("Warp and PyTorch did not share the same MUSA device and stream")
        if tensor.data_ptr() != array.ptr or wp.from_torch(tensor).ptr != array.ptr:
            raise RuntimeError("Warp/PyTorch tensor conversion did not preserve the pointer")
        with torch.cuda.stream(external):
            tensor.fill_(3)
        wp.synchronize_stream(stream)
        if not (array.numpy() == 3).all():
            raise RuntimeError("Warp did not see the PyTorch write on the shared stream")
    print("Warp/PyTorch zero-copy and external stream passed", flush=True)


def train_ppo(args, torch, device):
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    class RewardMonitor(RslRlVecEnvWrapper):
        reward_sums = None

        def step(self, actions):
            obs, rewards, dones, extras = super().step(actions)
            if self.reward_sums is not None:
                self.reward_sums.append(rewards.detach().mean())
            return obs, rewards, dones, extras

    def evaluate(runner, env):
        env.seed(args.seed + 1)
        obs, _ = env.reset()
        policy = runner.get_inference_policy()
        with torch.inference_mode():
            rewards = []
            for _ in range(args.eval_steps):
                obs, reward, _, _ = env.step(policy(obs.to(device)))
                rewards.append(reward.mean())
            score = torch.stack(rewards).mean().item()
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite deterministic evaluation reward")
        return score

    task = "Mjlab-Cartpole-Balance"
    env_cfg = load_env_cfg(task)
    agent_cfg = load_rl_cfg(task)
    env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    if args.solver_iterations > 0:
        env_cfg.sim.mujoco.iterations = args.solver_iterations
    agent_cfg.num_steps_per_env = args.rollout_steps
    agent_cfg.logger = "tensorboard"
    torch.manual_seed(args.seed)
    env = RewardMonitor(
        ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None),
        clip_actions=agent_cfg.clip_actions,
    )
    try:
        if env.unwrapped.sim.use_cuda_graph or env.unwrapped.sim.wp_model.opt.graph_conditional:
            raise RuntimeError("Apply the S5000 MjLab patch before running PPO")
        runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), log_dir=None, device=device)
        before = evaluate(runner, env)
        policy = runner.get_inference_policy()
        initial = [p.detach().clone() for p in policy.parameters()]
        env.seed(args.seed)
        env.reset()
        env.reward_sums = []
        torch.musa.synchronize()
        started = perf_counter()
        runner.learn(args.iterations, init_at_random_ep_len=True)
        torch.musa.synchronize()
        elapsed = perf_counter() - started
        steps = args.iterations * args.rollout_steps
        if len(env.reward_sums) != steps:
            raise RuntimeError(f"Expected {steps} rollout steps, collected {len(env.reward_sums)}")
        progress = torch.stack(env.reward_sums).reshape(args.iterations, -1).mean(dim=1)
        if not torch.isfinite(progress).all().item():
            raise RuntimeError("Nonfinite training reward")
        env.reward_sums = None
        after = evaluate(runner, env)
        params = list(runner.get_inference_policy().parameters())
        if not all(torch.isfinite(now).all().item() for now in params):
            raise RuntimeError("Nonfinite policy weights")
        if not any(not torch.equal(old, now) for old, now in zip(initial, params, strict=True)):
            raise RuntimeError("PPO did not update policy weights")
        gain = after - before
        print(f"PPO train mean step reward per iteration: {progress.cpu().tolist()}")
        print(
            f"PPO eval mean step reward {before:.6f} -> {after:.6f} (gain={gain:+.6f}); "
            f"{steps * args.num_envs} environment steps in {elapsed:.3f}s, "
            f"{steps * args.num_envs / elapsed:.0f} steps/s",
            flush=True,
        )
        if gain <= args.min_reward_gain:
            raise RuntimeError(f"PPO evaluation reward gain must exceed {args.min_reward_gain}")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "parity", "ppo", "all"), default="all")
    parser.add_argument("--physics-steps", type=int, default=30)
    parser.add_argument("--atol", type=float, default=0.005)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--solver-iterations", type=int, default=10)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=256)
    parser.add_argument("--min-reward-gain", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.physics_steps, args.num_envs, args.rollout_steps, args.iterations, args.eval_steps) < 1:
        parser.error("step counts, environment count and iterations must be positive")
    if not all(math.isfinite(v) for v in (args.atol, args.rtol, args.min_reward_gain)):
        parser.error("tolerances and reward gain must be finite")
    if args.atol <= 0 or args.rtol < 0:
        parser.error("require atol > 0 and rtol >= 0")
    os.environ["MUJOCO_GL"] = "disable"
    if args.mode == "cpu":
        physics(args)
        return

    visible = os.environ.get("MUSA_VISIBLE_DEVICES", "")
    if not visible.isdigit():
        parser.error("Expose exactly one physical GPU with MUSA_VISIBLE_DEVICES=<id>")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("The smoke test uses a single process")
    os.environ["MJLAB_USE_MUSA"] = "1"
    import torch
    import torch_musa  # noqa: F401
    import torchada  # noqa: F401
    try:
        import warp as wp
    except ModuleNotFoundError as exc:
        if exc.name != "warp":
            raise
        parser.exit(1, "Warp-MUSA is missing from the overlay or PYTHONPATH.\n")

    if not torch.musa.is_available() or torch.musa.device_count() != 1:
        raise RuntimeError("Expected exactly one visible MUSA device")
    print(f"Torch {torch.__version__}, Warp {wp.__version__} from {wp.__file__}", flush=True)
    wp.init()
    devices = [device.alias for device in wp.get_devices() if not device.is_cpu]
    if len(devices) != 1 or devices[0] not in ("musa:0", "cuda:0"):
        raise RuntimeError(f"Expected exactly one supported Warp GPU, found {devices}")
    device = devices[0]
    with wp.ScopedDevice(device):
        check_interop(wp, torch, device)
        if args.mode in {"all", "parity"}:
            physics(args, wp)
        if args.mode in {"all", "ppo"}:
            from mjlab.sim.sim_data import _musa_torch_stream

            with torch.cuda.stream(_musa_torch_stream(wp.get_device(device))):
                train_ppo(args, torch, device)


if __name__ == "__main__":
    main()
