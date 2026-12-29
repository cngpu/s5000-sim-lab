#!/usr/bin/env python3
"""Export a self-contained mjlab / mujoco_warp rollout bundle for Cycles MUSA rendering.

Runs a real GPU physics rollout on MTT S5000 (supporting
``Mjlab-Velocity-Flat-Unitree-G1``, ``Mjlab-Velocity-Flat-Unitree-Go1``, or any
registered ``mjlab`` task) and exports:
  - Geometry assets: triangle meshes (``.npz`` or ``.obj``) and analytic
    primitives (planes, boxes, capsules, spheres, cylinders, ellipsoids) with
    exact ``geom_id``, ``body_id``, and MuJoCo RGBA colors.
  - Per-frame transforms: ``geom_xpos`` ``[T, G, 3]`` and ``geom_xmat``
    ``[T, G, 9]`` plus smooth tracking camera poses (``cam_pos``,
    ``cam_lookat``, ``cam_fovy``) in ``transforms.npz``.
  - Metadata: ``trajectory.json`` so Blender requires zero ``mjlab``, ``warp``,
    or ``torch`` dependencies.
  - Optional pixel-aligned ``MusaBatchCamera`` fast RL renders for direct
    side-by-side comparison against photorealistic Cycles MUSA PBR frames.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Sequence

import numpy as np


GEOM_TYPE_NAMES = {
    0: "plane",
    1: "hfield",
    2: "sphere",
    3: "capsule",
    4: "ellipsoid",
    5: "cylinder",
    6: "box",
    7: "mesh",
}


def _ensure_repo_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _resolve_track_body_id(mjm, requested: str | None) -> int:
    import mujoco

    candidates = []
    if requested:
        candidates.append(requested)
    candidates.extend(
        [
            "robot/pelvis",
            "pelvis",
            "robot/torso_link",
            "torso_link",
            "robot/trunk",
            "trunk",
            "robot/base",
            "base",
            "torso",
            "cart",
        ]
    )
    for name in candidates:
        bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            return int(bid)
    for bid in range(mjm.nbody):
        bname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if any(bname.endswith(f"/{k}") for k in ("pelvis", "torso_link", "trunk", "base")):
            return int(bid)
    return min(1, mjm.nbody - 1)


def _write_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    lines = ["# Exported from s5000-sim-lab MuJoCo MjModel\n"]
    for v in verts:
        lines.append(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n")
    for f in faces:
        lines.append(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _export_meshes(
    mjm,
    geom_ids: Sequence[int],
    out_dir: Path,
    mesh_format: str,
) -> dict[int, str]:
    import mujoco

    meshes_dir = out_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    needed_mesh_ids = sorted(
        {
            int(mjm.geom_dataid[gid])
            for gid in geom_ids
            if int(mjm.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH)
            and int(mjm.geom_dataid[gid]) >= 0
        }
    )

    mesh_files: dict[int, str] = {}
    for mid in needed_mesh_ids:
        v_start = int(mjm.mesh_vertadr[mid])
        v_end = v_start + int(mjm.mesh_vertnum[mid])
        verts = np.asarray(mjm.mesh_vert[v_start:v_end], dtype=np.float32)

        f_start = int(mjm.mesh_faceadr[mid])
        f_end = f_start + int(mjm.mesh_facenum[mid])
        faces = np.asarray(mjm.mesh_face[f_start:f_end], dtype=np.int32)

        if mesh_format == "obj":
            rel = f"meshes/mesh_{mid:03d}.obj"
            _write_obj(out_dir / rel, verts, faces)
        else:
            rel = f"meshes/mesh_{mid:03d}.npz"
            np.savez_compressed(out_dir / rel, vertices=verts, faces=faces)
        mesh_files[mid] = rel
    return mesh_files


def _geom_rgba(mjm, gid: int) -> list[float]:
    mat_id = int(mjm.geom_matid[gid])
    if 0 <= mat_id < mjm.nmat:
        rgba = mjm.mat_rgba[mat_id]
    else:
        rgba = mjm.geom_rgba[gid]
    return [round(float(x), 5) for x in rgba]


def _build_joint_name_map(env) -> list[str]:
    """Return ordered actuator/action joint names from an mjlab ManagerBasedRlEnv."""
    try:
        term = env.action_manager.get_term("joint_pos")
        if hasattr(term, "_joint_names"):
            return list(term._joint_names)
    except Exception:
        pass
    try:
        robot = env.scene["robot"]
        if hasattr(robot, "joint_names"):
            return list(robot.joint_names)
    except Exception:
        pass
    return []


def _procedural_gait_action(
    step_idx: int,
    num_steps: int,
    action_dim: int,
    joint_names: Sequence[str],
    task_name: str,
    device,
):
    """Smooth athletic/locomotion PD action targets inside real mjlab GPU physics.

    Generates expressive, physically balanced motion (torso yaw/pitch, waving and
    swinging arms, gentle rhythmic knee/ankle weight shift for humanoids; smooth
    trotting/crouching gait cycle for quadrupeds) while preserving real ground
    contact and closed-loop PD stability in ``mujoco_warp``.
    """
    import torch

    act = torch.zeros((1, action_dim), dtype=torch.float32, device=device)
    t = 2.0 * math.pi * (step_idx / max(num_steps, 1))
    ramp = min(1.0, step_idx / 8.0)

    is_g1 = "g1" in task_name.lower()
    is_go1 = "go1" in task_name.lower()

    if joint_names and len(joint_names) == action_dim:
        for j, raw_name in enumerate(joint_names):
            name = raw_name.lower()
            val = 0.0
            if is_g1:
                # Dynamic upright athletic showcase: expressive arms + torso yaw + balanced knee flex
                if "waist_yaw" in name:
                    val = 0.75 * math.sin(t)
                elif "waist_roll" in name:
                    val = 0.06 * math.sin(t)
                elif "waist_pitch" in name:
                    val = 0.05 * math.sin(2.0 * t)
                elif "left_shoulder_pitch" in name:
                    val = -1.35 - 0.95 * math.sin(t)
                elif "right_shoulder_pitch" in name:
                    val = -1.65 + 0.95 * math.sin(t)
                elif "left_shoulder_roll" in name:
                    val = 0.75 + 0.35 * math.cos(t)
                elif "right_shoulder_roll" in name:
                    val = -0.85 - 0.35 * math.cos(t)
                elif "left_shoulder_yaw" in name:
                    val = 0.45 * math.sin(2.0 * t)
                elif "right_shoulder_yaw" in name:
                    val = -0.45 * math.sin(2.0 * t)
                elif "left_elbow" in name:
                    val = -0.95 - 0.55 * math.sin(2.0 * t)
                elif "right_elbow" in name:
                    val = -1.15 + 0.55 * math.sin(2.0 * t)
                elif "left_hip_pitch" in name or "right_hip_pitch" in name:
                    val = -0.14 * (0.5 + 0.5 * math.sin(2.0 * t))
                elif "left_knee" in name or "right_knee" in name:
                    val = 0.28 * (0.5 + 0.5 * math.sin(2.0 * t))
                elif "left_ankle_pitch" in name or "right_ankle_pitch" in name:
                    val = -0.14 * (0.5 + 0.5 * math.sin(2.0 * t))
            elif is_go1:
                phase = 0.0 if ("fl_" in name or "rr_" in name) else math.pi
                if "hip" in name:
                    val = 0.12 * math.sin(t)
                elif "thigh" in name:
                    val = 0.32 * math.sin(2.0 * t + phase)
                elif "calf" in name:
                    val = -0.45 * math.sin(2.0 * t + phase)
            else:
                val = 0.25 * math.sin(t + 0.3 * j)
            act[0, j] = ramp * val
    else:
        for j in range(action_dim):
            act[0, j] = ramp * 0.20 * math.sin(t + 0.35 * j)
    return act


def _load_rsl_rl_policy(env, task: str, checkpoint: Path, device: str):
    import torch
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg

    agent_cfg = load_rl_cfg(task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), log_dir=None, device=device)
    try:
        runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=device)
    except TypeError:
        runner.load(str(checkpoint), load_optimizer=False)
    policy = runner.get_inference_policy(device=device)
    return wrapped, policy


def _compute_camera_pose(
    target_xyz: np.ndarray,
    frame_idx: int,
    num_frames: int,
    distance: float,
    elevation_deg: float,
    azimuth_start_deg: float,
    orbit_deg: float,
    target_z_offset: float,
) -> tuple[np.ndarray, np.ndarray]:
    frac = frame_idx / max(num_frames - 1, 1)
    az = math.radians(azimuth_start_deg + orbit_deg * frac)
    el = math.radians(elevation_deg)
    lookat = np.array(
        [
            float(target_xyz[0]),
            float(target_xyz[1]),
            float(target_xyz[2]) + target_z_offset,
        ],
        dtype=np.float32,
    )
    horiz = distance * math.cos(el)
    pos = np.array(
        [
            lookat[0] + horiz * math.cos(az),
            lookat[1] + horiz * math.sin(az),
            max(0.25, lookat[2] + distance * math.sin(el)),
        ],
        dtype=np.float32,
    )
    return pos, lookat


def export_rollout(args: argparse.Namespace) -> dict[str, Any]:
    _ensure_repo_on_path()
    os.environ.setdefault("MUJOCO_GL", "disable")
    os.environ.setdefault("MJLAB_USE_MUSA", "1")

    import mujoco
    import torch
    try:
        import torch_musa  # noqa: F401
        import torchada  # noqa: F401
    except ImportError:
        pass
    import warp as wp
    import mjlab.tasks  # noqa: F401
    if args.backend == "ektro":
        from sim_integration.ektro import install_mjlab_ektro_backend

        install_mjlab_ektro_backend()
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cache_dir = os.environ.get("WARP_CACHE_PATH") or os.environ.get("WARP_CACHE_DIR")
    if cache_dir:
        wp.config.kernel_cache_dir = cache_dir

    wp.init()
    gpu_devs = [d.alias for d in wp.get_devices() if not d.is_cpu]
    if args.device == "auto":
        device = gpu_devs[0] if gpu_devs else "cpu"
    else:
        device = args.device

    env_cfg = load_env_cfg(args.task)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = 1
    # Disable random push/command perturbations for clean showcase rollouts.
    if hasattr(env_cfg, "episode_length_s"):
        env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 30.0)
    if hasattr(env_cfg, "events") and isinstance(env_cfg.events, dict):
        env_cfg.events.pop("push_robot", None)

    torch.manual_seed(args.seed)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    torch_device = env.device
    mjm = env.sim.mj_model

    # Select visual geom groups (default: 0,1,2 matching MusaBatchCamera visual meshes + ground).
    geom_groups = None
    if args.geom_groups.lower() != "all":
        geom_groups = tuple(int(x.strip()) for x in args.geom_groups.split(",") if x.strip())

    export_geom_ids: list[int] = []
    for gid in range(mjm.ngeom):
        gtype = int(mjm.geom_type[gid])
        if gtype not in GEOM_TYPE_NAMES or GEOM_TYPE_NAMES[gtype] == "hfield":
            continue
        if geom_groups is not None and int(mjm.geom_group[gid]) not in geom_groups:
            continue
        export_geom_ids.append(gid)

    track_body_id = _resolve_track_body_id(mjm, args.track_body)
    track_body_name = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, track_body_id) or f"body_{track_body_id}"
    joint_names = _build_joint_name_map(env)

    # Policy setup.
    wrapped_env = None
    rl_policy = None
    if args.policy == "checkpoint":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required when --policy checkpoint")
        wrapped_env, rl_policy = _load_rsl_rl_policy(env, args.task, Path(args.checkpoint), torch_device)
        obs, _ = wrapped_env.reset()
    else:
        obs, _ = env.reset()

    action_dim = int(env.action_manager.total_action_dim)

    # Optional MusaBatchCamera for pixel-aligned fast RL view comparison.
    fast_cam = None
    fast_cam_dir = None
    if args.render_fast_camera:
        from sim_integration.vision.musa_batch_camera import MusaBatchCamera

        fast_cam_dir = args.out_dir / "fast_camera"
        fast_cam_dir.mkdir(parents=True, exist_ok=True)
        fast_cam = MusaBatchCamera(
            mjm,
            nworld=1,
            width=args.width,
            height=args.height,
            fovy=args.fovy,
            pos=(args.cam_distance, 0.0, 1.2),
            lookat=(0.0, 0.0, 0.7),
            geom_groups=geom_groups,
            checkerboard_ground=True,
            max_dist=35.0,
            device=device,
        )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_files = _export_meshes(mjm, export_geom_ids, out_dir, args.mesh_format)

    num_frames = int(args.num_frames)
    num_geoms = len(export_geom_ids)
    geom_xpos_all = np.zeros((num_frames, num_geoms, 3), dtype=np.float32)
    geom_xmat_all = np.zeros((num_frames, num_geoms, 9), dtype=np.float32)
    cam_pos_all = np.zeros((num_frames, 3), dtype=np.float32)
    cam_lookat_all = np.zeros((num_frames, 3), dtype=np.float32)
    cam_fovy_all = np.full((num_frames,), float(args.fovy), dtype=np.float32)

    is_go1 = "go1" in args.task.lower()
    cam_dist = args.cam_distance if args.cam_distance > 0 else (1.35 if is_go1 else 2.38)
    cam_el = args.cam_elevation_deg if args.cam_elevation_deg is not None else (20.0 if is_go1 else 14.0)
    cam_z_off = args.cam_target_z_offset if args.cam_target_z_offset is not None else (0.02 if is_go1 else -0.05)

    # Warmup settle steps.
    for _ in range(args.warmup_steps):
        if rl_policy is not None and wrapped_env is not None:
            with torch.inference_mode():
                act = rl_policy(obs)
            obs, _, _, _ = wrapped_env.step(act)
        else:
            zero_act = torch.zeros((1, action_dim), dtype=torch.float32, device=torch_device)
            obs, _, _, _, _ = env.step(zero_act)

    # Anchor camera azimuth relative to robot's actual initial forward (+X) heading
    # so the hero camera always frames the front 3/4 view regardless of reset yaw.
    if args.backend == "ektro":
        init_xmat = env.sim.data.xmat[0, track_body_id].detach().cpu().numpy().reshape(3, 3)
    else:
        wp.synchronize()
        init_xmat = env.sim.wp_data.xmat.numpy()[0, track_body_id].reshape(3, 3)
    robot_heading_deg = math.degrees(math.atan2(float(init_xmat[1, 0]), float(init_xmat[0, 0])))
    cam_az_start = robot_heading_deg + float(args.cam_azimuth_deg)

    t0 = perf_counter()
    smooth_target: np.ndarray | None = None
    pelvis_heights: list[float] = []

    try:
        from PIL import Image
    except ImportError:
        Image = None

    for f_idx in range(num_frames):
        # Step real GPU physics `substeps_per_frame` times per exported frame.
        for _ in range(args.substeps_per_frame):
            if rl_policy is not None and wrapped_env is not None:
                with torch.inference_mode():
                    act = rl_policy(obs)
                obs, _, _, _ = wrapped_env.step(act)
            elif args.policy == "zero":
                act = torch.zeros((1, action_dim), dtype=torch.float32, device=torch_device)
                obs, _, _, _, _ = env.step(act)
            else:
                act = _procedural_gait_action(
                    f_idx, num_frames, action_dim, joint_names, args.task, torch_device
                )
                obs, _, _, _, _ = env.step(act)

        if args.backend == "ektro":
            g_xpos = env.sim.data.geom_xpos[0].detach().cpu().numpy()  # [ngeom, 3]
            g_xmat = env.sim.data.geom_xmat[0].detach().cpu().numpy().reshape(-1, 9)  # [ngeom, 9]
            b_xpos = env.sim.data.xpos[0].detach().cpu().numpy()  # [nbody, 3]
        else:
            wp.synchronize()
            wp_data = env.sim.wp_data
            g_xpos = wp_data.geom_xpos.numpy()[0]  # [ngeom, 3]
            g_xmat = wp_data.geom_xmat.numpy()[0].reshape(-1, 9)  # [ngeom, 9]
            b_xpos = wp_data.xpos.numpy()[0]  # [nbody, 3]

        geom_xpos_all[f_idx] = g_xpos[export_geom_ids]
        geom_xmat_all[f_idx] = g_xmat[export_geom_ids]

        raw_target = b_xpos[track_body_id].astype(np.float32)
        pelvis_heights.append(float(raw_target[2]))
        if smooth_target is None:
            smooth_target = raw_target.copy()
        else:
            smooth_target = 0.80 * smooth_target + 0.20 * raw_target

        c_pos, c_look = _compute_camera_pose(
            smooth_target,
            f_idx,
            num_frames,
            distance=cam_dist,
            elevation_deg=cam_el,
            azimuth_start_deg=cam_az_start,
            orbit_deg=args.cam_orbit_deg,
            target_z_offset=cam_z_off,
        )
        cam_pos_all[f_idx] = c_pos
        cam_lookat_all[f_idx] = c_look

        if fast_cam is not None and fast_cam_dir is not None:
            fast_cam.set_pose(pos=c_pos, lookat=c_look)
            if hasattr(env.sim, "camera_inputs"):
                cam_model, cam_data = env.sim.camera_inputs()
                frame = fast_cam.render(cam_model, cam_data, refit_bvh=True)
            else:
                frame = fast_cam.render(env.sim.wp_model, env.sim.wp_data, refit_bvh=True)
            wp.synchronize()
            rgb_u8 = np.clip(frame.rgb[0].cpu().numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
            if Image is not None:
                Image.fromarray(rgb_u8).save(fast_cam_dir / f"rgb_{f_idx:04d}.png")
            if f_idx in (0, num_frames // 2):
                np.save(fast_cam_dir / f"depth_{f_idx:04d}.npy", frame.depth[0].cpu().numpy())
                np.save(fast_cam_dir / f"seg_{f_idx:04d}.npy", frame.seg_geom_id[0].cpu().numpy())

    elapsed_s = perf_counter() - t0

    # Save binary transforms archive.
    np.savez_compressed(
        out_dir / "transforms.npz",
        geom_xpos=geom_xpos_all,
        geom_xmat=geom_xmat_all,
        cam_pos=cam_pos_all,
        cam_lookat=cam_lookat_all,
        cam_fovy=cam_fovy_all,
    )

    # Compute motion statistics (confirming real dynamic simulation).
    robot_indices = [
        idx
        for idx, gid in enumerate(export_geom_ids)
        if int(mjm.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_PLANE)
    ]
    if robot_indices and num_frames > 1:
        pos_disp = np.linalg.norm(
            geom_xpos_all[1:, robot_indices] - geom_xpos_all[:-1, robot_indices], axis=-1
        )
        mean_geom_step_disp_m = float(pos_disp.mean())
        max_geom_total_disp_m = float(
            np.linalg.norm(
                geom_xpos_all[-1, robot_indices] - geom_xpos_all[0, robot_indices], axis=-1
            ).max()
        )
    else:
        mean_geom_step_disp_m = 0.0
        max_geom_total_disp_m = 0.0

    geom_entries: list[dict[str, Any]] = []
    for export_idx, gid in enumerate(export_geom_ids):
        gtype = int(mjm.geom_type[gid])
        gtype_name = GEOM_TYPE_NAMES[gtype]
        bid = int(mjm.geom_bodyid[gid])
        mid = int(mjm.geom_dataid[gid]) if gtype == int(mujoco.mjtGeom.mjGEOM_MESH) else -1
        gname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        bname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        geom_entries.append(
            {
                "export_idx": export_idx,
                "geom_id": int(gid),
                "pass_index": int(gid) + 1,
                "body_id": bid,
                "geom_name": gname,
                "body_name": bname,
                "geom_group": int(mjm.geom_group[gid]),
                "geom_type": gtype_name,
                "size": [round(float(x), 6) for x in mjm.geom_size[gid]],
                "rgba": _geom_rgba(mjm, gid),
                "mesh_id": mid if mid >= 0 else None,
                "mesh_file": mesh_files.get(mid),
            }
        )

    step_dt = float(env.step_dt) * float(args.substeps_per_frame)
    fps = float(args.fps) if args.fps > 0 else round(1.0 / max(step_dt, 1e-6), 3)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "task": args.task,
        "physics_backend": args.backend,
        "policy_mode": args.policy,
        "num_frames": num_frames,
        "fps": fps,
        "sim_step_dt_s": round(step_dt, 6),
        "substeps_per_frame": int(args.substeps_per_frame),
        "num_geoms": num_geoms,
        "num_meshes": len(mesh_files),
        "mesh_format": args.mesh_format,
        "track_body": track_body_name,
        "camera": {
            "width": int(args.width),
            "height": int(args.height),
            "fovy_deg": float(args.fovy),
            "distance_m": float(cam_dist),
            "elevation_deg": float(cam_el),
            "azimuth_start_deg": float(args.cam_azimuth_deg),
            "orbit_deg": float(args.cam_orbit_deg),
        },
        "transforms_file": "transforms.npz",
        "fast_camera_dir": "fast_camera" if fast_cam is not None else None,
        "rollout_stats": {
            "export_elapsed_s": round(elapsed_s, 4),
            "sim_frames_per_sec": round(num_frames / max(elapsed_s, 1e-6), 2),
            "mean_track_body_z_m": round(float(np.mean(pelvis_heights)), 4),
            "min_track_body_z_m": round(float(np.min(pelvis_heights)), 4),
            "mean_geom_step_disp_m": round(mean_geom_step_disp_m, 5),
            "max_geom_total_disp_m": round(max_geom_total_disp_m, 5),
        },
        "geoms": geom_entries,
    }

    manifest_path = out_dir / "trajectory.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    env.close()

    print(
        f"[export_trajectory] Exported {args.task} (backend={args.backend}): {num_frames} frames, "
        f"{num_geoms} geoms ({len(mesh_files)} meshes), "
        f"track_z={manifest['rollout_stats']['mean_track_body_z_m']:.3f}m, "
        f"mean_step_disp={mean_geom_step_disp_m:.4f}m in {elapsed_s:.2f}s -> {manifest_path}",
        flush=True,
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--task",
        default="Mjlab-Velocity-Flat-Unitree-G1",
        help="Registered mjlab task (e.g. Mjlab-Velocity-Flat-Unitree-G1 or Mjlab-Velocity-Flat-Unitree-Go1)",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for trajectory bundle")
    ap.add_argument("--policy", choices=["gait", "zero", "checkpoint"], default="gait")
    ap.add_argument("--checkpoint", type=str, default="", help="Optional RSL-RL model_*.pt checkpoint path")
    ap.add_argument("--num-frames", type=int, default=48, help="Number of trajectory frames to export")
    ap.add_argument("--warmup-steps", type=int, default=6, help="Physics settle steps before recording")
    ap.add_argument("--substeps-per-frame", type=int, default=2, help="Env steps per exported frame")
    ap.add_argument("--fps", type=float, default=24.0, help="Target playback FPS metadata")
    ap.add_argument("--geom-groups", default="0,1,2", help="Comma-separated MuJoCo geom groups or 'all'")
    ap.add_argument("--mesh-format", choices=["npz", "obj"], default="npz")
    ap.add_argument("--track-body", default=None, help="Body name to track with camera (auto-detected if omitted)")
    ap.add_argument("--width", type=int, default=640, help="Camera width (metadata & optional MusaBatchCamera)")
    ap.add_argument("--height", type=int, default=360, help="Camera height (metadata & optional MusaBatchCamera)")
    ap.add_argument("--fovy", type=float, default=38.0, help="Vertical FOV in degrees")
    ap.add_argument("--cam-distance", type=float, default=0.0, help="Camera orbit radius (<=0 for robot default)")
    ap.add_argument("--cam-elevation-deg", type=float, default=None, help="Camera elevation angle in degrees")
    ap.add_argument("--cam-azimuth-deg", type=float, default=32.0, help="Initial camera azimuth offset relative to robot front (+X) in degrees")
    ap.add_argument("--cam-orbit-deg", type=float, default=-56.0, help="Total smooth camera orbit sweep in degrees")
    ap.add_argument("--cam-target-z-offset", type=float, default=None, help="Vertical lookat offset from tracked body")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--backend",
        choices=["warp", "ektro"],
        default="warp",
        help="Physics backend for mjlab rollout: default 'warp' (mujoco_warp) or 'ektro' (MuJoCo-Ektro)",
    )
    ap.add_argument("--device", default="auto", help="Warp device (default: auto-detect MUSA GPU)")
    ap.add_argument(
        "--render-fast-camera",
        action="store_true",
        help="Also render pixel-aligned MusaBatchCamera frames for direct side-by-side comparison",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    export_rollout(args)


if __name__ == "__main__":
    main()
