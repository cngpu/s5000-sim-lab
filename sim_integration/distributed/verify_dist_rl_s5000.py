#!/usr/bin/env python3
"""Multi-GPU MCCL distributed RL verification and scaling benchmark for MjLab + RSL-RL on MTT S5000.

Modes:
  - sync-proof: Verifies per-rank seed/observation diversity (rank 0 != rank i) and
                post-training MCCL parameter synchronization across ALL ranks
                (actor & critic max_abs_diff <= 1e-6).
  - cartpole:   Runs distributed PPO on Mjlab-Cartpole-Balance, verifies deterministic
                evaluation reward gain, finite losses/weights, and cross-rank sync.
  - g1-scale:   Benchmarks Mjlab-Velocity-Flat-Unitree-G1 distributed PPO throughput
                (warmup + steady-state and total wall time, aggregate env FPS, aggregate
                physics FPS, and cross-rank weight synchronization).

Launch with launch_s5000_dist.sh, e.g.:
  ./launch_s5000_dist.sh --gpus 2,3,4,5 -- verify_dist_rl_s5000.py --mode g1-scale
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from time import perf_counter


def _rank_env() -> tuple[int, int, int]:
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  rank = int(os.environ.get("RANK", "0"))
  local_rank = int(os.environ.get("LOCAL_RANK", "0"))
  return world_size, rank, local_rank


def _check_obs_diversity(obs_tensor, world_size: int, rank: int, torch, dist) -> float:
  """Gather initial actor observation sample across ranks and return min pairwise L_inf diff."""
  sample = obs_tensor[: min(16, obs_tensor.shape[0])].detach().float().contiguous()
  if world_size <= 1:
    return 0.0
  gathered = [torch.empty_like(sample) for _ in range(world_size)]
  dist.all_gather(gathered, sample)
  min_diff = float("inf")
  for i in range(world_size):
    for j in range(i + 1, world_size):
      diff = (gathered[i] - gathered[j]).abs().max().item()
      if diff < min_diff:
        min_diff = diff
  return min_diff


def _check_weight_sync(runner, world_size: int, rank: int, torch, dist) -> tuple[float, float, bool]:
  """Verify actor & critic parameter synchronization and finiteness across all ranks."""
  actor_params = [p.detach().float().contiguous() for p in runner.alg._raw_actor.parameters()]
  critic_params = [p.detach().float().contiguous() for p in runner.alg._raw_critic.parameters()]

  all_finite = all(torch.isfinite(p).all().item() for p in actor_params + critic_params)
  if world_size <= 1:
    return 0.0, 0.0, all_finite

  def _max_diff_across_ranks(params) -> float:
    flat = torch.cat([p.reshape(-1) for p in params]).contiguous()
    gathered = [torch.empty_like(flat) for _ in range(world_size)]
    dist.all_gather(gathered, flat)
    max_diff = 0.0
    ref = gathered[0]
    for r in range(1, world_size):
      d = (gathered[r] - ref).abs().max().item()
      if d > max_diff:
        max_diff = d
    return max_diff

  actor_max_diff = _max_diff_across_ranks(actor_params)
  critic_max_diff = _max_diff_across_ranks(critic_params)

  finite_flag = torch.tensor([1 if all_finite else 0], device=actor_params[0].device, dtype=torch.int32)
  dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
  all_ranks_finite = bool(finite_flag.item() == 1)
  return actor_max_diff, critic_max_diff, all_ranks_finite


def _eval_deterministic_reward(env, runner, steps: int, device: str, torch) -> float:
  """Run a deterministic greedy evaluation rollout on the current rank."""
  policy = runner.get_inference_policy(device=device)
  obs, _ = env.unwrapped.reset()
  obs_td = env.get_observations().to(device)
  total_rew = 0.0
  with torch.inference_mode():
    for _ in range(steps):
      actions = policy(obs_td)
      obs_td, rewards, _, _ = env.step(actions.to(env.device))
      obs_td = obs_td.to(device)
      total_rew += rewards.mean().item()
  runner.alg.train_mode()
  return total_rew / max(steps, 1)


def _snapshot_params(runner) -> list:
  return [
    p.detach().clone()
    for p in list(runner.alg._raw_actor.parameters()) + list(runner.alg._raw_critic.parameters())
  ]


def _params_changed(p0, runner, torch) -> bool:
  p1 = list(runner.alg._raw_actor.parameters()) + list(runner.alg._raw_critic.parameters())
  return any(not torch.equal(a, b) for a, b in zip(p0, p1))


def _build_env_and_runner(
  task_id: str,
  envs_per_rank: int,
  rollout_steps: int,
  base_seed: int,
  solver_iters: int | None,
  device: str,
  rank: int,
  torch,
):
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  seed = base_seed + rank
  env_cfg = load_env_cfg(task_id)
  agent_cfg = load_rl_cfg(task_id)
  env_cfg.scene.num_envs = envs_per_rank
  env_cfg.seed = seed
  agent_cfg.seed = seed
  agent_cfg.num_steps_per_env = rollout_steps
  agent_cfg.logger = "tensorboard"
  if solver_iters is not None:
    env_cfg.sim.mujoco.iterations = solver_iters

  torch.manual_seed(seed)
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), log_dir=None, device=device)
  return env, env_cfg, agent_cfg, runner


def run_sync_proof(args, device: str, world_size: int, rank: int, torch, dist) -> None:
  env, env_cfg, _, runner = _build_env_and_runner(
    task_id="Mjlab-Cartpole-Balance",
    envs_per_rank=args.envs_per_rank,
    rollout_steps=args.rollout_steps,
    base_seed=args.seed,
    solver_iters=args.solver_iters,
    device=device,
    rank=rank,
    torch=torch,
  )
  try:
    init_obs = env.get_observations()["actor"].to(device)
    min_obs_diff = _check_obs_diversity(init_obs, world_size, rank, torch, dist)
    p0 = _snapshot_params(runner)

    torch.cuda.synchronize()
    if world_size > 1:
      dist.barrier()
    t0 = perf_counter()
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    torch.cuda.synchronize()
    if world_size > 1:
      dist.barrier()
    dt = perf_counter() - t0

    actor_diff, critic_diff, all_finite = _check_weight_sync(runner, world_size, rank, torch, dist)
    updated = _params_changed(p0, runner, torch)

    if world_size > 1:
      assert min_obs_diff > 1e-4, f"Per-rank initial obs did not differ: min_obs_diff={min_obs_diff}"
      assert actor_diff <= 1e-6, f"Actor parameters diverged across ranks: max_diff={actor_diff}"
      assert critic_diff <= 1e-6, f"Critic parameters diverged across ranks: max_diff={critic_diff}"
    assert all_finite, "Non-finite actor/critic weights detected!"
    assert updated, "Model parameters did not update during PPO!"

    if rank == 0:
      backend = dist.get_backend() if dist.is_initialized() else "single"
      result = {
        "mode": "sync-proof",
        "backend": backend,
        "world_size": world_size,
        "envs_per_rank": args.envs_per_rank,
        "total_envs": args.envs_per_rank * world_size,
        "iterations": args.iterations,
        "elapsed_s": round(dt, 3),
        "min_pairwise_init_obs_diff": min_obs_diff,
        "actor_max_param_diff": actor_diff,
        "critic_max_param_diff": critic_diff,
        "finite_weights": all_finite,
        "weights_updated": updated,
        "passed": True,
      }
      print(f"[SYNC-PROOF] {json.dumps(result)}", flush=True)
  finally:
    env.close()


def run_cartpole(args, device: str, world_size: int, rank: int, torch, dist) -> None:
  env, env_cfg, _, runner = _build_env_and_runner(
    task_id="Mjlab-Cartpole-Balance",
    envs_per_rank=args.envs_per_rank,
    rollout_steps=args.rollout_steps,
    base_seed=args.seed,
    solver_iters=args.solver_iters,
    device=device,
    rank=rank,
    torch=torch,
  )
  try:
    init_obs = env.get_observations()["actor"].to(device)
    min_obs_diff = _check_obs_diversity(init_obs, world_size, rank, torch, dist)

    # Synchronize initial weights before pre-eval so rank 0 evaluates exact starting policy.
    if world_size > 1:
      runner.alg.broadcast_parameters()
      dist.barrier()

    eval_before = _eval_deterministic_reward(env, runner, args.eval_steps, device, torch) if rank == 0 else 0.0
    # Re-reset env after pre-eval so training starts cleanly.
    env.unwrapped.reset()
    if world_size > 1:
      dist.barrier()

    p0 = _snapshot_params(runner)
    torch.cuda.synchronize()
    t0 = perf_counter()
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    torch.cuda.synchronize()
    if world_size > 1:
      dist.barrier()
    dt = perf_counter() - t0

    actor_diff, critic_diff, all_finite = _check_weight_sync(runner, world_size, rank, torch, dist)
    updated = _params_changed(p0, runner, torch)
    eval_after = _eval_deterministic_reward(env, runner, args.eval_steps, device, torch) if rank == 0 else 0.0

    if world_size > 1:
      assert min_obs_diff > 1e-4, f"Per-rank initial obs did not differ: {min_obs_diff}"
      assert actor_diff <= 1e-6, f"Actor parameters diverged: {actor_diff}"
      assert critic_diff <= 1e-6, f"Critic parameters diverged: {critic_diff}"
    assert all_finite, "Non-finite weights!"
    assert updated, "Weights did not update!"
    if rank == 0:
      reward_gain = eval_after - eval_before
      assert reward_gain > 0.0, f"Expected positive reward gain, got {eval_before:.4f} -> {eval_after:.4f}"
      total_steps = world_size * args.envs_per_rank * args.rollout_steps * args.iterations
      env_fps = total_steps / dt
      phys_fps = env_fps * env_cfg.decimation
      result = {
        "mode": "cartpole",
        "backend": dist.get_backend() if dist.is_initialized() else "single",
        "world_size": world_size,
        "envs_per_rank": args.envs_per_rank,
        "total_envs": args.envs_per_rank * world_size,
        "iterations": args.iterations,
        "elapsed_s": round(dt, 3),
        "agg_env_fps": round(env_fps, 1),
        "agg_phys_fps": round(phys_fps, 1),
        "eval_reward_before": round(eval_before, 4),
        "eval_reward_after": round(eval_after, 4),
        "eval_reward_gain": round(reward_gain, 4),
        "min_pairwise_init_obs_diff": min_obs_diff,
        "actor_max_param_diff": actor_diff,
        "critic_max_param_diff": critic_diff,
        "finite_weights": all_finite,
        "passed": True,
      }
      print(f"[CARTPOLE] {json.dumps(result)}", flush=True)
  finally:
    env.close()


def run_g1_scale(args, device: str, world_size: int, rank: int, torch, dist) -> None:
  env, env_cfg, _, runner = _build_env_and_runner(
    task_id="Mjlab-Velocity-Flat-Unitree-G1",
    envs_per_rank=args.envs_per_rank,
    rollout_steps=args.rollout_steps,
    base_seed=args.seed,
    solver_iters=None,
    device=device,
    rank=rank,
    torch=torch,
  )
  try:
    init_obs = env.get_observations()["actor"].to(device)
    min_obs_diff = _check_obs_diversity(init_obs, world_size, rank, torch, dist)
    p0 = _snapshot_params(runner)

    # Measure warmup + steady-state inside a single runner.learn() invocation.
    # (Calling runner.learn() twice on tasks with EmpiricalNormalization hits an
    # upstream rsl_rl 5.4.0 inference-tensor copy error in broadcast_parameters.)
    total_iters = args.warmup_iters + args.iterations
    steady_start_box: list[float | None] = [None]
    iter_counter = [0]
    orig_update = runner.alg.update

    def _timed_update():
      out = orig_update()
      iter_counter[0] += 1
      if args.warmup_iters > 0 and iter_counter[0] == args.warmup_iters:
        torch.cuda.synchronize()
        if world_size > 1:
          dist.barrier()
        steady_start_box[0] = perf_counter()
      return out

    runner.alg.update = _timed_update

    torch.cuda.synchronize()
    if world_size > 1:
      dist.barrier()
    t_total_start = perf_counter()
    if args.warmup_iters == 0:
      steady_start_box[0] = t_total_start

    runner.learn(num_learning_iterations=total_iters, init_at_random_ep_len=True)
    torch.cuda.synchronize()
    if world_size > 1:
      dist.barrier()
    t_end = perf_counter()

    assert steady_start_box[0] is not None
    steady_dt = t_end - steady_start_box[0]
    total_dt = t_end - t_total_start

    actor_diff, critic_diff, all_finite = _check_weight_sync(runner, world_size, rank, torch, dist)
    updated = _params_changed(p0, runner, torch)

    if world_size > 1:
      assert min_obs_diff > 1e-4, f"Per-rank initial obs did not differ: {min_obs_diff}"
      assert actor_diff <= 1e-6, f"Actor parameters diverged: {actor_diff}"
      assert critic_diff <= 1e-6, f"Critic parameters diverged: {critic_diff}"
    assert all_finite, "Non-finite weights!"
    assert updated, "Weights did not update!"

    if rank == 0:
      total_envs = world_size * args.envs_per_rank
      steady_steps = total_envs * args.rollout_steps * args.iterations
      total_steps = total_envs * args.rollout_steps * (args.warmup_iters + args.iterations)
      steady_env_fps = steady_steps / steady_dt
      steady_phys_fps = steady_env_fps * env_cfg.decimation
      total_env_fps = total_steps / total_dt
      total_phys_fps = total_env_fps * env_cfg.decimation
      result = {
        "mode": "g1-scale",
        "task": "Mjlab-Velocity-Flat-Unitree-G1",
        "backend": dist.get_backend() if dist.is_initialized() else "single",
        "world_size": world_size,
        "envs_per_rank": args.envs_per_rank,
        "total_envs": total_envs,
        "decimation": env_cfg.decimation,
        "rollout_steps": args.rollout_steps,
        "warmup_iters": args.warmup_iters,
        "bench_iters": args.iterations,
        "steady_elapsed_s": round(steady_dt, 3),
        "total_elapsed_s": round(total_dt, 3),
        "steady_agg_env_fps": round(steady_env_fps, 1),
        "steady_agg_phys_fps": round(steady_phys_fps, 1),
        "total_agg_env_fps": round(total_env_fps, 1),
        "total_agg_phys_fps": round(total_phys_fps, 1),
        "min_pairwise_init_obs_diff": min_obs_diff,
        "actor_max_param_diff": actor_diff,
        "critic_max_param_diff": critic_diff,
        "finite_weights": all_finite,
        "weights_updated": updated,
        "passed": True,
      }
      print(f"[G1-SCALE] {json.dumps(result)}", flush=True)
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--mode",
    choices=["sync-proof", "cartpole", "g1-scale"],
    required=True,
    help="Verification / benchmark mode to execute.",
  )
  parser.add_argument("--envs-per-rank", type=int, default=512)
  parser.add_argument("--iterations", type=int, default=5)
  parser.add_argument("--warmup-iters", type=int, default=1)
  parser.add_argument("--rollout-steps", type=int, default=24)
  parser.add_argument("--solver-iters", type=int, default=10)
  parser.add_argument("--eval-steps", type=int, default=64)
  parser.add_argument("--seed", type=int, default=42)
  args = parser.parse_args()

  os.environ["MJLAB_USE_MUSA"] = "1"
  os.environ.setdefault("MUJOCO_GL", "disable")

  import torchada  # noqa: F401
  import torch
  import torch.distributed as dist
  import warp as wp
  from mjlab.sim.sim_data import _musa_torch_stream

  world_size, rank, local_rank = _rank_env()
  torch.cuda.set_device(local_rank)
  wp.init()
  wp_dev = wp.get_device(f"cuda:{local_rank}")
  device = wp_dev.alias

  try:
    with wp.ScopedDevice(wp_dev), torch.cuda.stream(_musa_torch_stream(wp_dev)):
      if args.mode == "sync-proof":
        run_sync_proof(args, device, world_size, rank, torch, dist)
      elif args.mode == "cartpole":
        run_cartpole(args, device, world_size, rank, torch, dist)
      elif args.mode == "g1-scale":
        run_g1_scale(args, device, world_size, rank, torch, dist)
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()


if __name__ == "__main__":
  main()
