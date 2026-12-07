#!/usr/bin/env python3
"""Benchmark MjLab parallel physics throughput & PPO training on Moore Threads MTT S5000."""

import argparse
from dataclasses import asdict
import os
from time import perf_counter


def bench_step(task_id: str, num_envs: int, steps: int, solver_iters: int | None, torch, wp):
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task_id)
    cfg.scene.num_envs = num_envs
    cfg.seed = 42
    if solver_iters is not None:
        cfg.sim.mujoco.iterations = solver_iters
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
    try:
        obs, _ = env.reset()
        act = torch.zeros((num_envs, env.action_manager.total_action_dim), device="cuda:0")
        for _ in range(3):
            env.step(act)
        torch.musa.synchronize()
        t0 = perf_counter()
        for _ in range(steps):
            obs, r, _, _, _ = env.step(act)
        torch.musa.synchronize()
        dt = perf_counter() - t0
        env_fps = (steps * num_envs) / dt
        phys_fps = env_fps * cfg.decimation
        finite = torch.isfinite(obs["actor"]).all().item() and torch.isfinite(r).all().item()
        print(
            f"[STEP] {task_id} n={num_envs:4d} iters={env.sim.wp_model.opt.iterations:2d} "
            f"ms/step={dt / steps * 1000:6.2f} env_fps={env_fps:9,.0f} "
            f"phys_fps={phys_fps:10,.0f} finite={finite}",
            flush=True,
        )
    finally:
        env.close()


def bench_g1_ppo(num_envs: int, iterations: int, rollout_steps: int, torch, wp):
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    task = "Mjlab-Velocity-Flat-Unitree-G1"
    env_cfg = load_env_cfg(task)
    agent_cfg = load_rl_cfg(task)
    env_cfg.seed = agent_cfg.seed = 42
    env_cfg.scene.num_envs = num_envs
    agent_cfg.num_steps_per_env = rollout_steps
    agent_cfg.logger = "tensorboard"
    torch.manual_seed(42)
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0", render_mode=None),
        clip_actions=agent_cfg.clip_actions,
    )
    try:
        runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), log_dir=None, device="cuda:0")
        p0 = [p.detach().clone() for p in runner.get_inference_policy().parameters()]
        torch.musa.synchronize()
        t0 = perf_counter()
        runner.learn(iterations, init_at_random_ep_len=True)
        torch.musa.synchronize()
        dt = perf_counter() - t0
        p1 = list(runner.get_inference_policy().parameters())
        finite_w = all(torch.isfinite(p).all().item() for p in p1)
        updated = any(not torch.equal(a, b) for a, b in zip(p0, p1))
        total_steps = iterations * rollout_steps * num_envs
        print(
            f"[PPO]  {task} n={num_envs} iters={iterations} steps={total_steps:,} "
            f"elapsed={dt:.2f}s env_fps={total_steps / dt:,.0f} "
            f"finite_weights={finite_w} weights_updated={updated}",
            flush=True,
        )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cartpole-envs", type=int, nargs="+", default=[256, 1024, 2048, 4096])
    parser.add_argument("--g1-envs", type=int, default=512)
    parser.add_argument("--g1-ppo-iters", type=int, default=5)
    args = parser.parse_args()

    os.environ["MUJOCO_GL"] = "disable"
    os.environ["MJLAB_USE_MUSA"] = "1"
    import torch
    import torch_musa  # noqa: F401
    import torchada  # noqa: F401
    import warp as wp
    from mjlab.sim.sim_data import _musa_torch_stream

    wp.init()
    dev = wp.get_device("cuda:0")
    with wp.ScopedDevice(dev), torch.cuda.stream(_musa_torch_stream(dev)):
        for n in args.cartpole_envs:
            bench_step("Mjlab-Cartpole-Balance", n, steps=30, solver_iters=10, torch=torch, wp=wp)
        bench_step("Mjlab-Velocity-Flat-Unitree-G1", args.g1_envs, steps=25, solver_iters=None, torch=torch, wp=wp)
        bench_g1_ppo(args.g1_envs, iterations=args.g1_ppo_iters, rollout_steps=24, torch=torch, wp=wp)


if __name__ == "__main__":
    main()
