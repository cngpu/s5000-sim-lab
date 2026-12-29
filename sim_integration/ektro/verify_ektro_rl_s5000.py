"""S5000 A/B verification. Run as a module via launch_s5000_dist.sh."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from dataclasses import asdict
from importlib.metadata import distribution
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["MJLAB_USE_MUSA"] = "1"
os.environ.setdefault("MUJOCO_GL", "disable")

import torchada  # noqa: F401

# isort: split
import mjlab.tasks  # noqa: F401
import mujoco
import numpy as np
import torch
import torch.distributed as dist
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scene import Scene
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.sim.sim_data import _musa_torch_stream
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from rsl_rl.env import VecEnv
from sim_integration.distributed.verify_dist_rl_s5000 import (
    _check_obs_diversity,
    _check_weight_sync,
)
from sim_integration.ektro import install_mjlab_ektro_backend
from sim_integration.ektro.hand_contact import TASK as BLOCK
from sim_integration.ektro.hand_contact import (
    BlockEnv,
    block_simulation,
    contact_benchmark,
)
from tensordict import TensorDict

G1 = "Mjlab-Velocity-Flat-Unitree-G1"
CART = "Mjlab-Cartpole-Balance"
HAND = "ShadowHand"
DEVICE = f"cuda:{int(os.getenv('LOCAL_RANK', '0'))}"
RANK = int(os.getenv("RANK", "0"))
WORLD = int(os.getenv("WORLD_SIZE", "1"))
SEED = 42
ROLLOUT = 24


def simulation(cls: type[Simulation], task: str, count: int) -> Simulation:
    if task == HAND:
        path = distribution("gymnasium-robotics").locate_file(
            "gymnasium_robotics/envs/assets/hand/reach.xml"
        )
        model = mujoco.MjModel.from_xml_path(str(path))
        cfg = SimulationCfg(
            mujoco=MujocoCfg(iterations=20, disableflags=("multiccd", "nativeccd")),
            nconmax=64,
            njmax=256,
        )
        return cls(count, cfg, model=model, device=DEVICE)
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = count
    scene = Scene(cfg.scene, device=DEVICE)
    return cls(count, cfg.sim, spec=scene.spec, device=DEVICE)


class HandEnv(VecEnv):
    """Finite-horizon joint posture tracking with the actual Shadow Hand actuators."""

    device = DEVICE
    max_episode_length = 96

    def __init__(self, sim: Simulation) -> None:
        self.sim = sim
        self.cfg = sim.cfg
        model = sim.mj_model
        self.num_envs = sim.num_envs
        self.num_actions = model.nu
        self.episode_length_buf = torch.zeros(
            self.num_envs, device=DEVICE, dtype=torch.long
        )
        self.bounds = torch.tensor(
            model.actuator_ctrlrange, device=DEVICE, dtype=torch.float32
        )
        limits = torch.tensor(model.jnt_range, device=DEVICE, dtype=torch.float32)
        self.batch_steps = (
            hasattr(sim, "step_n") and os.getenv("MJLAB_EKTRO_BATCH_STEPS", "1") != "0"
        )
        self.target = limits[:, 0] + (limits[:, 1] - limits[:, 0]) * torch.empty(
            self.num_envs, model.nq, device=DEVICE
        ).uniform_(0.35, 0.65)
        sim.reset()

    def get_observations(self) -> TensorDict:
        q = self.sim.data.qpos[:]
        obs = torch.cat((q, self.sim.data.qvel[:] * 0.05, self.target - q), -1)
        return TensorDict({"actor": obs, "critic": obs}, batch_size=[self.num_envs])

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        lo, hi = self.bounds.unbind(-1)
        self.sim.data.ctrl[:] = lo + (hi - lo) * (actions.tanh() + 1) * 0.5
        if self.batch_steps:
            self.sim.step_n(4)
        else:
            for _ in range(4):
                self.sim.step()
        error = (self.sim.data.qpos[:] - self.target).square().mean(-1)
        reward = torch.exp(-4.0 * error) - 0.001 * actions.square().mean(-1)
        self.episode_length_buf += 1
        done = self.episode_length_buf >= self.max_episode_length
        ids = done.nonzero().flatten()
        if ids.numel():
            self.sim.reset(ids)
            self.episode_length_buf[ids] = 0
        return self.get_observations(), reward, done.long(), {}


def barrier() -> float:
    torch.cuda.synchronize()
    if WORLD > 1:
        dist.barrier()
    return perf_counter()


class RolloutMeter:
    """Observe the runner's existing logging callbacks, including on nonzero ranks."""

    def __init__(self, logger: Any) -> None:
        self.logger = logger
        self.rewards: list[torch.Tensor] = []
        self.steady_start = 0.0
        self.losses: list[dict[str, float]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.logger, name)

    def process_env_step(self, rewards: torch.Tensor, *args: Any) -> None:
        self.rewards.append(rewards.mean())
        self.logger.process_env_step(rewards, *args)

    def log(self, **kwargs: Any) -> None:
        self.losses.append(kwargs["loss_dict"])
        self.logger.log(**kwargs)
        if len(self.losses) == 1:
            self.steady_start = barrier()


def training(
    cls: type[Simulation], task: str, count: int, iterations: int, profile: bool = False
) -> dict:
    seed = SEED + RANK
    torch.manual_seed(seed)
    agent = load_rl_cfg(G1 if task == G1 else CART)
    agent.seed = seed
    agent.logger = "tensorboard"
    agent.num_steps_per_env = ROLLOUT
    agent.max_iterations = iterations
    raw = None
    if task == G1:
        cfg = load_env_cfg(G1)
        cfg.seed = seed
        cfg.scene.num_envs = count
        raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
        sim = raw.sim
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        decimation = cfg.decimation
    elif task == BLOCK:
        sim = block_simulation(cls, count, DEVICE)
        env = BlockEnv(sim)
        decimation = 4
    else:
        sim = simulation(cls, HAND, count)
        env = HandEnv(sim)
        decimation = 4
    assert type(sim) is cls
    try:
        runner = MjlabOnPolicyRunner(env, asdict(agent), log_dir=None, device=DEVICE)
        meter = RolloutMeter(runner.logger)
        runner.logger = meter
        diversity = _check_obs_diversity(
            env.get_observations()["actor"], WORLD, RANK, torch, dist
        )
        actor = list(runner.alg._raw_actor.parameters())
        before = [p.detach().clone() for p in actor]
        contact = {}
        if task == BLOCK:
            contact["eval_before"] = env.evaluate(runner)
        torch.cuda.reset_peak_memory_stats()
        report = {}
        tracing = nullcontext()
        if profile:
            from .profile_ektro import profile_training

            tracing = profile_training(sim, raw, runner, report)
        with tracing:
            start = barrier()
            runner.learn(
                num_learning_iterations=iterations, init_at_random_ep_len=task != BLOCK
            )
            end = barrier()
        free, total = torch.cuda.mem_get_info()
        vram = torch.tensor(
            [(total - free) / 2**20, torch.cuda.max_memory_allocated() / 2**20],
            device=DEVICE,
        )
        memory = [torch.empty_like(vram) for _ in range(WORLD)]
        rewards = torch.stack(meter.rewards).view(iterations, ROLLOUT).mean(1)
        if WORLD > 1:
            dist.all_gather(memory, vram)
            dist.all_reduce(rewards)
            rewards /= WORLD
        else:
            memory = [vram]
        actor_diff, critic_diff, finite = _check_weight_sync(
            runner, WORLD, RANK, torch, dist
        )
        assert WORLD == 1 or diversity > 0
        assert actor_diff == critic_diff == 0 and finite
        assert any(not torch.equal(a, b) for a, b in zip(actor, before))
        assert torch.isfinite(rewards).all()
        assert len(meter.losses) == iterations
        assert all(np.isfinite(v) for losses in meter.losses for v in losses.values())
        if task == BLOCK:
            contact["training"] = env.grasp.stats()
            contact["eval_after"] = env.evaluate(runner)
            print(contact, rewards.tolist(), flush=True)
            assert contact["eval_after"]["reward"] > contact["eval_before"]["reward"]
            assert rewards[-1] > rewards[0]
        wall = end - start
        steady = end - meter.steady_start
        frames = count * WORLD * ROLLOUT
        fps = frames * iterations / wall
        steady_fps = frames * (iterations - 1) / steady
        return {
            "task": task,
            **({"contact": contact} if contact else {}),
            **({"batch_steps": env.batch_steps} if task == HAND else {}),
            **({"profile": report} if profile else {}),
            "graph": sim.use_cuda_graph,
            "graph_conditional": bool(sim.wp_model.opt.graph_conditional),
            "parallel_reset": getattr(sim, "parallel_reset", False),
            "ranks": WORLD,
            "distributed": dist.get_backend() if WORLD > 1 else "single",
            "envs_per_rank": count,
            "iterations": iterations,
            "rollout": ROLLOUT,
            "decimation": decimation,
            "seed": SEED,
            "wall_s": wall,
            "env_fps": fps,
            "phys_fps": fps * decimation,
            "steady_s": steady,
            "steady_env_fps": steady_fps,
            "steady_phys_fps": steady_fps * decimation,
            "mean_reward": rewards.tolist(),
            "actor_max_param_diff": actor_diff,
            "critic_max_param_diff": critic_diff,
            "all_ranks_finite": finite,
            "actor_updated": True,
            "losses_finite": True,
            "min_obs_diff": diversity,
            "used_mib": [v[0].item() for v in memory],
            "torch_peak_mib": [v[1].item() for v in memory],
        }
    finally:
        if raw is not None:
            raw.close()


def hand_speed(cls: type[Simulation]) -> list[dict]:
    rows = []
    steps = 100
    for count in (64, 512, 2048, 4096):
        sim = simulation(cls, HAND, count)
        sim.data.ctrl[:] = 0.1
        for _ in range(10):
            sim.step()
        start = barrier()
        for _ in range(steps):
            sim.step()
        wall = barrier() - start
        assert torch.isfinite(sim.data.qpos[:]).all()
        assert torch.isfinite(sim.data.qvel[:]).all()
        assert torch.allclose(
            sim.data.time[:],
            torch.full_like(sim.data.time[:], 0.002 * (steps + 10)),
            atol=1e-5,
        )
        row = {
            "nworld": count,
            "steps": steps,
            "graph": sim.use_cuda_graph,
            "wall_s": wall,
            "phys_fps": count * steps / wall,
        }
        print(row, flush=True)
        rows.append(row)
        del sim
    return rows


def hand_state(cls: type[Simulation]) -> dict:
    """Replay the largest throughput case and compare all worlds with CPU."""
    count, steps = 4096, 110
    sim = simulation(cls, HAND, count)
    model = sim.mj_model
    cpu = mujoco.MjData(model)
    cpu.ctrl[:] = np.float32(0.1)
    sim.data.ctrl[:] = 0.1
    contacts = 0
    if hasattr(sim, "step_n"):
        for _ in range(steps // 4):
            sim.step_n(4)
        for _ in range(steps % 4):
            sim.step()
    else:
        for _ in range(steps):
            sim.step()
    for _ in range(steps):
        mujoco.mj_step(model, cpu)
        contacts = max(contacts, cpu.ncon)
    q = sim.data.qpos.cpu().numpy()
    v = sim.data.qvel.cpu().numpy()
    max_q = float(np.abs(q - cpu.qpos).max())
    max_v = float(np.abs(v - cpu.qvel).max())
    movement = float(np.abs(q - model.qpos0).max())
    result = {
        "nworld": count,
        "steps": steps,
        "graph": sim.use_cuda_graph,
        "max_abs_qpos": max_q,
        "max_abs_qvel": max_v,
        "max_joint_motion": movement,
        "cpu_peak_contacts": int(contacts),
    }
    print(result, flush=True)
    assert movement > 0.01 and max_q < 1e-3 and max_v < 0.05
    return result


def parity(cls: type[Simulation]) -> list[dict]:
    """Compare independent worlds to CPU MuJoCo under identical controls."""
    rows = []
    count, steps = 4, 8
    for task in (CART, G1, HAND):
        sim = simulation(cls, task, count)
        model = sim.mj_model
        cpu = [mujoco.MjData(model) for _ in range(count)]
        rng = np.random.default_rng(SEED)
        sim.reset()
        vel = rng.normal(0, 0.025, (count, model.nv)).astype(np.float32)
        sim.data.qvel[:] = torch.as_tensor(vel, device=DEVICE)
        for d, v in zip(cpu, vel):
            d.qvel[:] = v
        max_err = np.zeros(2)
        for _ in range(steps):
            ctrl = rng.uniform(-0.05, 0.05, (count, model.nu)).astype(np.float32)
            sim.data.ctrl[:] = torch.as_tensor(ctrl, device=DEVICE)
            sim.step()
            for d, u in zip(cpu, ctrl):
                d.ctrl[:] = u
                mujoco.mj_step(model, d)
            for i, field in enumerate(("qpos", "qvel")):
                gpu = getattr(sim.data, field).cpu().numpy()
                ref = np.stack([getattr(d, field) for d in cpu])
                max_err[i] = np.maximum(max_err[i], np.abs(gpu - ref).max())
        old = sim.data.qpos.clone()
        sim.reset(torch.tensor([0, 2], device=DEVICE))
        assert torch.equal(old[1::2], sim.data.qpos[1::2])
        np.testing.assert_allclose(
            sim.data.qpos[::2].cpu(), np.tile(model.qpos0, (2, 1)), atol=1e-6
        )
        row = {
            "task": task,
            "nv": model.nv,
            "nu": model.nu,
            "nworld": count,
            "steps": steps,
            "graph": sim.use_cuda_graph,
            "partial_reset": True,
            "max_abs_qpos": max_err[0],
            "max_abs_qvel": max_err[1],
        }
        print(row, flush=True)
        assert max_err[0] < 1e-3 and max_err[1] < 0.05
        rows.append(row)
    return rows


def vision(cls: type[Simulation]) -> dict:
    from sim_integration.vision.musa_batch_camera import MusaBatchCamera
    from sim_integration.vision.verify_vision_s5000 import _cpu_raycast_image

    count = 4
    sim = simulation(cls, G1, count)
    model = sim.mj_model
    groups = (0, 1, 2)
    camera = MusaBatchCamera(
        model,
        count,
        width=64,
        height=64,
        fovy=50,
        pos=(2, -1.2, 1.35),
        lookat=(0, 0, 0.72),
        geom_groups=groups,
        device=DEVICE,
        backend="native",
    )
    metadata, poses = sim.camera_inputs()
    for name in ("geom_xpos", "geom_xmat", "xpos", "xmat"):
        tensor = getattr(sim.data, name)
        assert tensor.device.type == "musa"
        assert (
            tensor.data_ptr()
            == getattr(sim.wp_data, name).ptr
            == getattr(poses, name).ptr
        )
    before = camera.render(metadata, poses).rgb.clone()
    sim.data.qvel[:, 0] = torch.linspace(-1, 1, count, device=DEVICE)
    for _ in range(8):
        sim.step()
    sim.forward()
    frame = camera.render(metadata, poses)
    assert torch.isfinite(frame.rgb).all() and frame.rgb.std() > 0
    assert (before != frame.rgb).any()
    depth = frame.depth.cpu().numpy()
    ids = frame.seg_geom_id.cpu().numpy()
    assert np.isfinite(depth).any() and np.unique(ids).size > 2
    mismatches = 0
    errors = []
    for i, q in enumerate(sim.data.qpos.cpu().numpy()):
        d = mujoco.MjData(model)
        d.qpos[:] = q
        mujoco.mj_forward(model, d)
        origin, dirs = camera.compute_world_rays_cpu(d)
        ref_depth, ref_id = _cpu_raycast_image(model, d, origin, dirs, groups)
        match = ids[i] == ref_id
        mismatches += int((~match).sum())
        hits = match & (ref_id >= 0)
        errors.extend(np.abs(depth[i][hits] - ref_depth[hits]))
    assert mismatches / ids.size < 0.005 and max(errors) < 0.005
    return {
        "nworld": count,
        "graph": sim.use_cuda_graph,
        "zero_copy": True,
        "rgb_std": frame.rgb.std().item(),
        "changed": True,
        "geom_ids": int(np.unique(ids).size),
        "pixels": int(ids.size),
        "mismatched_ids": mismatches,
        "matched_hits": len(errors),
        "mean_depth_error_m": float(np.mean(errors)),
        "max_depth_error_m": float(max(errors)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test",
        choices=[
            "unit",
            "parity",
            "g1",
            "hand",
            "hand-ppo",
            "hand-state",
            "vision",
            "hand-contact",
            "hand-contact-ppo",
        ],
        required=True,
    )
    parser.add_argument("--backend", choices=["ektro", "warp"], default="ektro")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.profile and (
        args.backend != "ektro" or args.test not in ("g1", "hand-ppo") or WORLD != 1
    ):
        parser.error("Profiling requires single-rank Ektro G1 or hand-ppo")
    if args.iterations < 2 or args.count < 1:
        parser.error("Use at least two iterations and one environment")
    if args.test in ("unit", "parity", "vision") and args.backend != "ektro":
        parser.error("Unit, parity and camera checks require Ektro")
    if args.test != "g1" and WORLD != 1:
        parser.error("Only G1 training uses multiple GPUs")
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    wp.config.enable_mempools_at_init = False
    wp.init()
    device = wp.get_device(DEVICE)
    cls = install_mjlab_ektro_backend() if args.backend == "ektro" else Simulation
    try:
        with wp.ScopedDevice(device), torch.cuda.stream(_musa_torch_stream(device)):
            if args.test == "unit":
                from .verify_reset import verify_reset

                results = verify_reset(cls, DEVICE)
            elif args.test == "parity":
                results = parity(cls)
            elif args.test == "vision":
                results = vision(cls)
            elif args.test == "hand-state":
                results = hand_state(cls)
            elif args.test == "hand":
                results = hand_speed(cls)
            elif args.test == "hand-contact":
                results = contact_benchmark(cls, DEVICE)
            else:
                task = {"g1": G1, "hand-ppo": HAND, "hand-contact-ppo": BLOCK}[
                    args.test
                ]
                results = training(cls, task, args.count, args.iterations, args.profile)
            if RANK == 0:
                record = {
                    "backend": args.backend,
                    "test": args.test,
                    "results": results,
                }
                payload = json.dumps(record, indent=2, allow_nan=False)
                if args.output is not None:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(payload + "\n")
                print(payload, flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
