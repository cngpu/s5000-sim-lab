#!/usr/bin/env python3
"""Headless Viser (mjviser) 3D remote viewer for mjlab on Moore Threads MTT S5000.

Runs 100% headlessly (MUJOCO_GL=disable, no EGL/X11) on S5000 MUSA GPU and serves
an interactive Viser 3D web viewer (mesh geometry, live poses, playback & scene GUI).

Usage (interactive on S5000 GPU 1):
    MUSA_VISIBLE_DEVICES=1 MUJOCO_GL=disable \\
      python sim_integration/packaging/run_viser_s5000.py \\
      --task Mjlab-Velocity-Flat-Unitree-G1 --num-envs 16 --host 127.0.0.1 --port 8085

Then forward the port from your local workstation:
    ssh -L 8085:127.0.0.1:8085 <user>@<s5000-host>
and open http://localhost:8085 in your browser.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any


def _ensure_musa_ld_for_vendor_torch() -> None:
    """Verify warp imports with current env, then ensure MUSA lib dir for vendor torch_musa.

    Our warp-musa wheel embeds RUNPATH=[$ORIGIN:/usr/local/musa/lib] so `import warp`
    works with an empty LD_LIBRARY_PATH. However, vendor `torch_musa._MUSAC` only sets
    RUNPATH=[$ORIGIN/lib] and depends on cyclic libmudnn*.so.3 / libmufft.so.1 libraries
    in $MUSA_HOME/lib. If LD_LIBRARY_PATH lacks $MUSA_HOME/lib, we verify `import warp`
    first (proving zero-LD_LIBRARY_PATH warp wheel load) and then re-exec once with
    LD_LIBRARY_PATH=$MUSA_HOME/lib so vendor torch_musa loads cleanly.
    """
    musa_lib = str(Path(os.environ.get("MUSA_HOME", "/usr/local/musa")) / "lib")
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    ld_entries = [p for p in current_ld.split(":") if p]
    if musa_lib in ld_entries or not Path(musa_lib).is_dir():
        return
    if os.environ.get("_S5000_VISER_LD_BOOTSTRAPPED") == "1":
        return

    # Confirm warp wheel itself loads without LD_LIBRARY_PATH before bootstrapping torch_musa.
    import warp as _wp_probe  # noqa: F401

    new_env = os.environ.copy()
    new_env["LD_LIBRARY_PATH"] = f"{musa_lib}:{current_ld}" if current_ld else musa_lib
    new_env["_S5000_VISER_LD_BOOTSTRAPPED"] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], new_env)


class SinusoidalPolicy:
    """Smooth sinusoidal demo policy so robots move visibly without a checkpoint."""

    def __init__(
        self,
        action_shape: tuple[int, ...],
        device: Any,
        scale: float = 0.35,
        freq_hz: float = 1.0,
        step_dt: float = 0.02,
    ) -> None:
        import torch

        self._shape = action_shape
        self._device = device
        self._scale = float(scale)
        self._omega = 2.0 * math.pi * float(freq_hz) * float(step_dt)
        self._step = 0
        num_envs = action_shape[0]
        act_dim = action_shape[-1]
        env_phase = torch.linspace(0.0, 2.0 * math.pi, num_envs, device=device).unsqueeze(-1)
        joint_phase = torch.linspace(0.0, math.pi, act_dim, device=device).unsqueeze(0)
        self._phase = env_phase + joint_phase

    def reset(self) -> None:
        self._step = 0

    def __call__(self, obs: Any) -> Any:
        del obs
        import torch

        t = self._step * self._omega
        self._step += 1
        return self._scale * torch.sin(self._phase + t)


class RandomPolicy:
    """Bounded random demo policy."""

    def __init__(self, action_shape: tuple[int, ...], device: Any, scale: float = 0.35) -> None:
        self._shape = action_shape
        self._device = device
        self._scale = float(scale)

    def __call__(self, obs: Any) -> Any:
        del obs
        import torch

        return self._scale * (2.0 * torch.rand(self._shape, device=self._device) - 1.0)


class ZeroPolicy:
    """Zero-action policy."""

    def __init__(self, action_shape: tuple[int, ...], device: Any) -> None:
        self._shape = action_shape
        self._device = device

    def __call__(self, obs: Any) -> Any:
        del obs
        import torch

        return torch.zeros(self._shape, device=self._device)


def _count_scene_handles(scene: Any) -> dict[str, int]:
    """Inspect populated Viser mesh/geom handles on MjlabViserScene."""
    dynamic_groups = len(getattr(scene, "_mesh_groups", []))
    dynamic_instances = 0
    for grp in getattr(scene, "_mesh_groups", []):
        body_ids = getattr(grp, "body_ids", None)
        env_ids = getattr(grp, "env_ids", None)
        if env_ids is not None:
            dynamic_instances += len(env_ids)
        elif body_ids is not None:
            dynamic_instances += len(body_ids) * int(getattr(scene, "num_envs", 1))
    fixed_handles = len(getattr(scene, "_fixed_geom_handles", {}))
    return {
        "dynamic_mesh_groups": dynamic_groups,
        "dynamic_mesh_instances": dynamic_instances,
        "fixed_geom_handles": fixed_handles,
        "total_visual_handles": dynamic_groups + fixed_handles,
    }


def _check_finite_sim_state(sim_data: Any) -> tuple[bool, float]:
    """Verify GPU simulation pose arrays are finite and return mean body position norm."""
    import numpy as np

    xpos = sim_data.xpos.cpu().numpy()
    qpos = sim_data.qpos.cpu().numpy()
    qvel = sim_data.qvel.cpu().numpy()
    finite = bool(np.isfinite(xpos).all() and np.isfinite(qpos).all() and np.isfinite(qvel).all())
    pos_norm = float(np.linalg.norm(xpos, axis=-1).mean()) if xpos.size else 0.0
    return finite, pos_norm


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        type=str,
        default="Mjlab-Velocity-Flat-Unitree-G1",
        help="Registered mjlab task ID (e.g. Mjlab-Velocity-Flat-Unitree-G1, Mjlab-Cartpole-Balance)",
    )
    parser.add_argument("--num-envs", type=int, default=16, help="Number of parallel environments")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Viser server bind host")
    parser.add_argument("--port", type=int, default=8085, help="Viser server bind port")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional RSL-RL .pt checkpoint path; uses demo policy when omitted",
    )
    parser.add_argument(
        "--policy",
        choices=("sinusoidal", "random", "zero"),
        default="sinusoidal",
        help="Demo policy used when --checkpoint is omitted",
    )
    parser.add_argument(
        "--action-scale",
        type=float,
        default=0.35,
        help="Action amplitude for sinusoidal/random demo policy",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Target viewer frame rate in interactive mode",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Number of GPU physics+sync steps to run before clean exit (0 = infinite interactive loop)",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Pace stepping to wall-clock step_dt even when --max-steps > 0",
    )
    parser.add_argument(
        "--show-all-envs",
        action="store_true",
        default=True,
        help="Render all parallel envs simultaneously in Viser (default: enabled)",
    )
    parser.add_argument(
        "--single-env-view",
        action="store_true",
        help="Render only env 0 initially (can still be toggled in Viser UI)",
    )
    parser.add_argument(
        "--solver-iterations",
        type=int,
        default=0,
        help="Optional MuJoCo solver iterations override (0 keeps task default)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--ready-file",
        type=str,
        default=None,
        help="Optional file path written with JSON metadata once Viser server & scene are ready",
    )
    parser.add_argument(
        "--metrics-json",
        type=str,
        default=None,
        help="Optional file path to write JSON execution metrics on completion",
    )
    parser.add_argument(
        "--hold-after-steps",
        type=float,
        default=0.0,
        help="Seconds to keep Viser server alive after --max-steps completes (useful for automated HTTP checks)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.num_envs < 1:
        raise SystemExit("--num-envs must be >= 1")
    if args.max_steps < 0:
        raise SystemExit("--max-steps must be >= 0")

    # Enforce 100% headless MuJoCo + MUSA backend before importing heavy packages.
    os.environ["MUJOCO_GL"] = "disable"
    os.environ["MJLAB_USE_MUSA"] = "1"
    _ensure_musa_ld_for_vendor_torch()

    import numpy as np
    import torch
    import torch_musa  # noqa: F401
    import torchada  # noqa: F401
    import viser
    import warp as wp

    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.sim.sim_data import _musa_torch_stream
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.viewer.base import VerbosityLevel
    from mjlab.viewer.viser import ViserPlayViewer

    class MusaViserPlayViewer(ViserPlayViewer):
        """ViserPlayViewer with main-thread MUSA tensor readback for thread safety."""

        def sync_scene_now(self) -> None:
            sim = self.env.unwrapped.sim
            with self._sim_lock:
                with self._server.atomic():
                    self._scene.update(sim.data)
                    self._server.flush()

        def _submit_scene_update_if_needed(self, sim, has_pending_updates: bool) -> None:
            if self._scene.needs_update:
                self._scene.needs_update = False
                has_pending_updates = True
            if not self._should_submit_scene_update(
                self._counter, self._is_paused, has_pending_updates
            ):
                return
            t0 = time.perf_counter()
            self.sync_scene_now()
            self._scene_update_last_ms = (time.perf_counter() - t0) * 1000.0
            self._pending_update_reasons.clear()

    if not torch.musa.is_available():
        raise RuntimeError("MUSA GPU is not available (check MUSA_VISIBLE_DEVICES)")

    wp.init()
    gpu_devices = [d.alias for d in wp.get_devices() if not d.is_cpu]
    if not gpu_devices:
        raise RuntimeError("No Warp GPU device detected")
    device = gpu_devices[0]

    print(
        f"[Viser-S5000] Torch {torch.__version__} | Warp {wp.__version__} ({wp.__file__}) | "
        f"device={device} | MUJOCO_GL={os.environ.get('MUJOCO_GL')}",
        flush=True,
    )

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[Viser-S5000] Received signal {signum}, shutting down cleanly...", flush=True)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    env_cfg = load_env_cfg(args.task, play=True)
    agent_cfg = load_rl_cfg(args.task)
    env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    if args.solver_iterations > 0:
        env_cfg.sim.mujoco.iterations = args.solver_iterations

    torch.manual_seed(args.seed)

    server: viser.ViserServer | None = None
    viewer: MusaViserPlayViewer | None = None
    env: RslRlVecEnvWrapper | None = None

    with wp.ScopedDevice(device):
        musa_stream = _musa_torch_stream(wp.get_device(device))
        with torch.cuda.stream(musa_stream):
            try:
                raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
                env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

                if args.checkpoint is not None:
                    ckpt_path = Path(args.checkpoint)
                    if not ckpt_path.exists():
                        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
                    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
                    runner = runner_cls(env, asdict(agent_cfg), log_dir=None, device=device)
                    runner.load(
                        str(ckpt_path),
                        load_cfg={"actor": True},
                        strict=True,
                        map_location=device,
                    )
                    policy: Any = runner.get_inference_policy(device=device)
                    policy_desc = f"checkpoint:{ckpt_path.name}"
                else:
                    action_shape = tuple(env.unwrapped.action_space.shape)
                    if args.policy == "zero":
                        policy = ZeroPolicy(action_shape, device=env.unwrapped.device)
                    elif args.policy == "random":
                        policy = RandomPolicy(
                            action_shape, device=env.unwrapped.device, scale=args.action_scale
                        )
                    else:
                        policy = SinusoidalPolicy(
                            action_shape,
                            device=env.unwrapped.device,
                            scale=args.action_scale,
                            step_dt=float(env.unwrapped.step_dt),
                        )
                    policy_desc = f"demo:{args.policy}(scale={args.action_scale})"

                server = viser.ViserServer(
                    host=args.host,
                    port=args.port,
                    label=f"mjlab S5000 - {args.task}",
                    verbose=False,
                )
                viewer = MusaViserPlayViewer(
                    env=env,
                    policy=policy,
                    frame_rate=args.fps,
                    verbosity=VerbosityLevel.SILENT,
                    viser_server=server,
                )
                viewer.setup()
                viewer._scene.show_all_envs = args.show_all_envs and not args.single_env_view

                # Reset and perform initial pose sync so scene is immediately populated.
                env.reset()
                torch.musa.synchronize()
                viewer.sync_scene_now()

                mj_model = env.unwrapped.sim.mj_model
                handle_stats = _count_scene_handles(viewer._scene)
                initial_qpos = env.unwrapped.sim.data.qpos.cpu().numpy().copy()
                initial_finite, initial_norm = _check_finite_sim_state(env.unwrapped.sim.data)
                if not initial_finite:
                    raise RuntimeError("Initial simulation state contains non-finite values")

                url = f"http://{args.host}:{args.port}"
                print(
                    f"[Viser-S5000] Ready at {url} | task={args.task} | num_envs={args.num_envs} | "
                    f"nmesh={mj_model.nmesh} nbody={mj_model.nbody} ngeom={mj_model.ngeom} | "
                    f"handles={handle_stats} | policy={policy_desc}",
                    flush=True,
                )
                if args.max_steps == 0:
                    print(
                        f"[Viser-S5000] SSH tunnel: ssh -L {args.port}:{args.host}:{args.port} "
                        f"<user>@<s5000-host> -> open http://localhost:{args.port}",
                        flush=True,
                    )

                if args.ready_file:
                    Path(args.ready_file).write_text(
                        json.dumps(
                            {
                                "url": url,
                                "task": args.task,
                                "num_envs": args.num_envs,
                                "nmesh": int(mj_model.nmesh),
                                "nbody": int(mj_model.nbody),
                                "ngeom": int(mj_model.ngeom),
                                "handles": handle_stats,
                                "policy": policy_desc,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                step_dt = float(env.unwrapped.step_dt)
                steps_completed = 0
                sync_count = 0
                all_finite = True
                max_qpos_delta = 0.0
                torch.musa.synchronize()
                t_start = time.perf_counter()

                with torch.inference_mode():
                    while not stop_requested:
                        if args.max_steps > 0 and steps_completed >= args.max_steps:
                            break

                        t_step_start = time.perf_counter()
                        viewer._process_actions()
                        if not viewer._is_paused:
                            obs = env.get_observations()
                            actions = viewer.policy(obs)
                            env.step(actions)
                            viewer._step_count += 1
                            steps_completed += 1

                            if args.max_steps > 0:
                                # Sync every step in bounded verification/benchmark mode.
                                viewer.sync_scene_now()
                                sync_count += 1
                            else:
                                viewer.sync_env_to_viewer()
                                sync_count += 1

                            if steps_completed % 10 == 0 or steps_completed == args.max_steps:
                                finite, _ = _check_finite_sim_state(env.unwrapped.sim.data)
                                if not finite:
                                    all_finite = False
                                    raise RuntimeError(
                                        f"Non-finite simulation state at step {steps_completed}"
                                    )
                                cur_qpos = env.unwrapped.sim.data.qpos.cpu().numpy()
                                delta = float(np.abs(cur_qpos - initial_qpos).max())
                                max_qpos_delta = max(max_qpos_delta, delta)
                        else:
                            viewer.sync_env_to_viewer()
                            time.sleep(1.0 / max(args.fps, 1.0))

                        if args.max_steps == 0 or args.realtime:
                            elapsed_step = time.perf_counter() - t_step_start
                            sleep_time = step_dt - elapsed_step
                            if sleep_time > 0:
                                time.sleep(sleep_time)

                torch.musa.synchronize()
                elapsed = max(time.perf_counter() - t_start, 1e-9)
                fps = steps_completed / elapsed
                final_finite, final_norm = _check_finite_sim_state(env.unwrapped.sim.data)
                all_finite = all_finite and final_finite

                metrics = {
                    "task": args.task,
                    "num_envs": args.num_envs,
                    "device": device,
                    "warp_file": str(wp.__file__),
                    "warp_version": str(wp.__version__),
                    "policy": policy_desc,
                    "url": url,
                    "nmesh": int(mj_model.nmesh),
                    "nbody": int(mj_model.nbody),
                    "ngeom": int(mj_model.ngeom),
                    "handles": handle_stats,
                    "steps_completed": steps_completed,
                    "sync_count": sync_count,
                    "elapsed_sec": round(elapsed, 4),
                    "step_and_sync_fps": round(fps, 2),
                    "env_steps_per_sec": round(fps * args.num_envs, 1),
                    "all_finite": all_finite,
                    "initial_xpos_norm": round(initial_norm, 6),
                    "final_xpos_norm": round(final_norm, 6),
                    "max_qpos_delta": round(max_qpos_delta, 6),
                }

                print(
                    f"[Viser-S5000] Completed {steps_completed} steps + {sync_count} Viser syncs "
                    f"in {elapsed:.3f}s ({fps:.2f} step+sync FPS, {fps * args.num_envs:.1f} env-steps/s) | "
                    f"all_finite={all_finite} | max_qpos_delta={max_qpos_delta:.5f}",
                    flush=True,
                )

                if args.metrics_json:
                    Path(args.metrics_json).write_text(
                        json.dumps(metrics, indent=2), encoding="utf-8"
                    )

                if args.hold_after_steps > 0 and not stop_requested:
                    deadline = time.perf_counter() + args.hold_after_steps
                    while time.perf_counter() < deadline and not stop_requested:
                        time.sleep(0.05)

                if not all_finite:
                    return 1
                return 0
            finally:
                if viewer is not None:
                    try:
                        viewer.close()
                    except Exception:
                        pass
                if server is not None:
                    try:
                        server.stop()
                    except Exception:
                        pass
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
                try:
                    torch.musa.synchronize()
                    torch.musa.empty_cache()
                except Exception:
                    pass


if __name__ == "__main__":
    sys.exit(main())
