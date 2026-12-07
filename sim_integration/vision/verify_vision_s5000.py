#!/usr/bin/env python3
"""Comprehensive S5000 GPU 0 verification & benchmark suite for MusaBatchCamera & MusaLidarSensor.

Verifies:
  1. Ground-truth geometric parity vs CPU mujoco.mj_ray (Cartpole + Unitree G1 35 meshes,
     fixed + body-attached ego-centric cameras + all-geom + LiDAR across nworld=8 randomized poses).
  2. Zero-copy end-to-end visual RL policy (Mjlab-Cartpole-Balance & Mjlab-Velocity-Flat-Unitree-G1)
     feeding zero-copy [B, 4, 64, 64] RGB-D directly into nn.Conv2d + MLP + Adam on shared MUSA
     external stream with zero host sync (20 iterations + race-freedom check).
  3. Batched throughput benchmarks (Cartpole & Unitree G1 at 64x64 and 128x128 for
     nworld=1, 16, 64, 256; plus MusaLidarSensor 512 envs x 256 rays).
  4. Visual proof PNG generation for Unitree G1 (rgb, depth, normal, segmentation).
"""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

# Ensure local module import works both on host and remote /tmp staging dir.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))


def _package_dir(name: str) -> Path:
    spec = find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"Package {name!r} is missing")
    return Path(next(iter(spec.submodule_search_locations)))


def _load_cartpole_model():
    import mujoco

    xml = _package_dir("mjlab") / "tasks/cartpole/cartpole.xml"
    return mujoco.MjModel.from_xml_path(str(xml))


def _load_g1_model():
    import mujoco

    xml = _package_dir("mjlab") / "asset_zoo/robots/unitree_g1/xmls/g1.xml"
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        rgba=[0.65, 0.70, 0.75, 1.0],
    )
    return spec.compile()


def _randomize_qpos(mjm, rng: np.random.Generator, scale: float, is_g1: bool) -> np.ndarray:
    import mujoco

    mjd = mujoco.MjData(mjm)
    mujoco.mj_resetData(mjm, mjd)
    q = mjd.qpos.copy()
    if is_g1:
        # Free joint: [x, y, z, qw, qx, qy, qz]
        q[0] += rng.uniform(-0.35, 0.35)
        q[1] += rng.uniform(-0.35, 0.35)
        q[2] = max(0.76, q[2] + rng.uniform(-0.02, 0.06))
        yaw = rng.uniform(-0.6, 0.6)
        pitch = rng.uniform(-0.08, 0.08)
        cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
        q[3:7] = np.array([cy * cp, -sy * sp, cy * sp, sy * cp])
        q[3:7] /= np.linalg.norm(q[3:7])
        # Perturb articulated joints smoothly within safe limits.
        if mjm.nq > 7:
            q[7:] += rng.uniform(-scale, scale, size=mjm.nq - 7)
    else:
        q += rng.uniform(-scale, scale, size=mjm.nq)
    return q


def _cpu_raycast_image(
    mjm,
    mjd,
    origin: np.ndarray,
    dirs_hw3: np.ndarray,
    geom_groups: tuple[int, ...] | None,
    flg_static: bool = True,
    body_exclude: int = -1,
    max_dist: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    import mujoco

    h, w, _ = dirs_hw3.shape
    depth_cpu = np.full((h, w), np.inf, dtype=np.float64)
    gid_cpu = np.full((h, w), -1, dtype=np.int32)
    gg = None
    if geom_groups is not None:
        gg = np.zeros(6, dtype=np.uint8)
        for g in geom_groups:
            gg[g] = 1
    out_gid = np.zeros(1, dtype=np.int32)
    p = np.ascontiguousarray(origin, dtype=np.float64)
    for py in range(h):
        for px in range(w):
            v = np.ascontiguousarray(dirs_hw3[py, px], dtype=np.float64)
            d = mujoco.mj_ray(mjm, mjd, p, v, gg, int(flg_static), int(body_exclude), out_gid)
            if d >= 0.0 and d < max_dist:
                depth_cpu[py, px] = d
                gid_cpu[py, px] = int(out_gid[0])
    return depth_cpu, gid_cpu


def run_parity_suite(device: str) -> dict[str, Any]:
    """Compare GPU MusaBatchCamera & MusaLidarSensor pixel-by-pixel against CPU mujoco.mj_ray."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from musa_batch_camera import MusaBatchCamera, MusaLidarSensor

    print("\n=== [1/4] Ground-Truth Geometric Parity vs CPU mujoco.mj_ray ===", flush=True)
    rng = np.random.default_rng(12345)
    nworld = 8
    results: dict[str, Any] = {}

    cases = [
        {
            "name": "cartpole_fixed_nworld8",
            "model_fn": _load_cartpole_model,
            "is_g1": False,
            "scale": 0.45,
            "cam_kwargs": dict(
                width=64,
                height=64,
                fovy=50.0,
                pos=(0.0, -3.2, 0.6),
                lookat=(0.0, 0.0, 0.3),
                geom_groups=(0, 1, 2),
                max_dist=50.0,
            ),
        },
        {
            "name": "cartpole_body_attached_nworld8",
            "model_fn": _load_cartpole_model,
            "is_g1": False,
            "scale": 0.45,
            "cam_kwargs": dict(
                width=48,
                height=48,
                fovy=55.0,
                pos=(0.0, -1.8, 0.4),
                lookat=(0.0, 0.0, 0.3),
                body="cart",
                track_mode="rigid",
                body_exclude="cart",
                geom_groups=(0, 1, 2),
                max_dist=50.0,
            ),
        },
        {
            "name": "g1_35meshes_thirdperson_nworld8",
            "model_fn": _load_g1_model,
            "is_g1": True,
            "scale": 0.35,
            "cam_kwargs": dict(
                width=64,
                height=64,
                fovy=50.0,
                pos=(2.0, -1.2, 1.35),
                lookat=(0.0, 0.0, 0.72),
                geom_groups=(0, 1, 2),
                max_dist=50.0,
            ),
        },
        {
            "name": "g1_35meshes_nonsquare_48x80_nworld8",
            "model_fn": _load_g1_model,
            "is_g1": True,
            "scale": 0.35,
            "cam_kwargs": dict(
                width=80,
                height=48,
                fovy=52.0,
                pos=(2.1, -1.1, 1.30),
                lookat=(0.0, 0.0, 0.72),
                geom_groups=(0, 1, 2),
                max_dist=50.0,
            ),
        },
        {
            "name": "g1_35meshes_ego_torso_nworld8",
            "model_fn": _load_g1_model,
            "is_g1": True,
            "scale": 0.35,
            "cam_kwargs": dict(
                width=64,
                height=64,
                fovy=65.0,
                pos=(0.14, 0.0, 0.25),
                lookat=(1.2, 0.0, -0.45),
                body="torso_link",
                track_mode="rigid",
                body_exclude="torso_link",
                geom_groups=(0, 1, 2),
                max_dist=50.0,
            ),
        },
        {
            "name": "g1_all_geoms_meshes_and_primitives_nworld8",
            "model_fn": _load_g1_model,
            "is_g1": True,
            "scale": 0.30,
            "cam_kwargs": dict(
                width=48,
                height=48,
                fovy=50.0,
                pos=(1.9, 1.1, 1.25),
                lookat=(0.0, 0.0, 0.70),
                geom_groups=None,
                max_dist=50.0,
            ),
        },
    ]

    for case in cases:
        mjm = case["model_fn"]()
        qpos_batch = np.stack(
            [_randomize_qpos(mjm, rng, case["scale"], case["is_g1"]) for _ in range(nworld)],
            axis=0,
        )
        # Prepare CPU reference MjData per world.
        mjds = []
        for w in range(nworld):
            d_cpu = mujoco.MjData(mjm)
            d_cpu.qpos[:] = qpos_batch[w]
            mujoco.mj_forward(mjm, d_cpu)
            mjds.append(d_cpu)

        with wp.ScopedDevice(device):
            m_gpu = mjw.put_model(mjm)
            m_gpu.opt.graph_conditional = False
            d_gpu = mjw.put_data(mjm, mjds[0], nworld=nworld, nconmax=128, njmax=256)
            d_gpu.qpos.assign(qpos_batch.astype(np.float32))
            mjw.forward(m_gpu, d_gpu)

            cam = MusaBatchCamera(mjm, nworld=nworld, device=device, **case["cam_kwargs"])
            frame = cam.render(m_gpu, d_gpu, refit_bvh=True)
            wp.synchronize()

            depth_gpu = frame.depth.cpu().numpy()
            normal_gpu = frame.normal.cpu().numpy()
            gid_gpu = frame.seg_geom_id.cpu().numpy()
            rgb_gpu = frame.rgb.cpu().numpy()

        # Verify unit normals and valid RGB range.
        hit_mask_gpu = gid_gpu >= 0
        if hit_mask_gpu.any():
            n_norms = np.linalg.norm(normal_gpu[hit_mask_gpu], axis=-1)
            max_norm_err = float(np.max(np.abs(n_norms - 1.0)))
        else:
            max_norm_err = 0.0
        assert max_norm_err < 1e-4, f"{case['name']}: non-unit normal err={max_norm_err}"
        assert np.isfinite(rgb_gpu).all() and rgb_gpu.min() >= 0.0 and rgb_gpu.max() <= 1.0

        total_rays = 0
        gid_matches = 0
        non_grazing_errs = []
        all_match_errs = []
        hit_count = 0

        for w in range(nworld):
            origin, dirs_hw3 = cam.compute_world_rays_cpu(mjds[w])
            d_cpu, g_cpu = _cpu_raycast_image(
                mjm,
                mjds[w],
                origin,
                dirs_hw3,
                geom_groups=cam.geom_groups,
                flg_static=cam.flg_static,
                body_exclude=cam.body_exclude,
                max_dist=cam.max_dist,
            )
            g_g = gid_gpu[w]
            d_g = depth_gpu[w]
            n_g = normal_gpu[w]

            match = g_g == g_cpu
            total_rays += int(match.size)
            gid_matches += int(match.sum())

            both_hit = match & (g_cpu >= 0)
            hit_count += int(both_hit.sum())
            if both_hit.any():
                errs = np.abs(d_g[both_hit] - d_cpu[both_hit])
                all_match_errs.append(float(errs.max()))
                # Non-grazing mask: |dot(ray_dir, normal)| > 0.05
                cos_inc = np.abs(np.sum(dirs_hw3[both_hit] * n_g[both_hit], axis=-1))
                ng = cos_inc > 0.05
                if ng.any():
                    non_grazing_errs.append(float(errs[ng].max()))

        match_rate = 100.0 * gid_matches / total_rays
        max_ng_err = max(non_grazing_errs) if non_grazing_errs else 0.0
        max_all_err = max(all_match_errs) if all_match_errs else 0.0

        results[case["name"]] = {
            "total_rays": total_rays,
            "hits": hit_count,
            "geom_id_match_pct": round(match_rate, 4),
            "max_depth_err_non_grazing_m": max_ng_err,
            "max_depth_err_all_matching_m": max_all_err,
            "max_normal_unit_err": max_norm_err,
        }
        print(
            f"  [PASS] {case['name']}: rays={total_rays}, hits={hit_count}, "
            f"geom_id_match={match_rate:.3f}%, max_depth_err(non-grazing)={max_ng_err:.2e} m, "
            f"max_depth_err(all)={max_all_err:.2e} m, norm_err={max_norm_err:.2e}",
            flush=True,
        )
        assert match_rate >= 99.5, f"{case['name']}: match_rate={match_rate:.3f}% < 99.5%"
        assert max_ng_err < 1e-3, f"{case['name']}: max_ng_err={max_ng_err:.4e} >= 1e-3 m"

    # Also verify MusaLidarSensor parity on Unitree G1 (nworld=8, 256 rays).
    mjm = _load_g1_model()
    qpos_batch = np.stack([_randomize_qpos(mjm, rng, 0.30, True) for _ in range(nworld)], axis=0)
    mjds = []
    for w in range(nworld):
        d_cpu = mujoco.MjData(mjm)
        d_cpu.qpos[:] = qpos_batch[w]
        mujoco.mj_forward(mjm, d_cpu)
        mjds.append(d_cpu)

    with wp.ScopedDevice(device):
        m_gpu = mjw.put_model(mjm)
        m_gpu.opt.graph_conditional = False
        d_gpu = mjw.put_data(mjm, mjds[0], nworld=nworld, nconmax=128, njmax=256)
        d_gpu.qpos.assign(qpos_batch.astype(np.float32))
        mjw.forward(m_gpu, d_gpu)

        lidar = MusaLidarSensor.spherical(
            mjm,
            nworld=nworld,
            num_channels=8,
            num_azimuth=32,
            vfov_deg=(-35.0, 15.0),
            body="pelvis",
            alignment="body",
            mount_pos=(0.15, 0.0, 0.25),
            body_exclude="pelvis",
            geom_groups=(0, 1, 2),
            max_dist=30.0,
            device=device,
        )
        scan = lidar.scan(m_gpu, d_gpu, refit_bvh=True)
        wp.synchronize()
        r_gpu = scan.ranges.cpu().numpy()
        g_gpu = scan.geom_ids.cpu().numpy()
        pts_gpu = scan.hit_points.cpu().numpy()
        n_gpu = scan.normals.cpu().numpy()
        local_dirs = lidar._local_dirs_wp.numpy()
        mount_p = np.array([0.15, 0.0, 0.25], dtype=np.float64)

    gg = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    out_gid = np.zeros(1, dtype=np.int32)
    bid = lidar.body_id
    l_total = 0
    l_match = 0
    l_ng_err = 0.0
    l_pt_err = 0.0
    for w in range(nworld):
        bpos = mjds[w].xpos[bid]
        bmat = mjds[w].xmat[bid].reshape(3, 3)
        ori = bpos + bmat @ mount_p
        for r in range(lidar.num_rays):
            v = bmat @ local_dirs[r].astype(np.float64)
            v /= np.linalg.norm(v)
            dc = mujoco.mj_ray(mjm, mjds[w], ori, v, gg, 1, bid, out_gid)
            gc = int(out_gid[0]) if (dc >= 0.0 and dc < 30.0) else -1
            l_total += 1
            if int(g_gpu[w, r]) == gc:
                l_match += 1
                if gc >= 0:
                    err = abs(float(r_gpu[w, r]) - dc)
                    cos_i = abs(float(np.dot(v, n_gpu[w, r])))
                    if cos_i > 0.05:
                        l_ng_err = max(l_ng_err, err)
                        pt_ref = ori + dc * v
                        l_pt_err = max(l_pt_err, float(np.linalg.norm(pts_gpu[w, r] - pt_ref)))

    l_match_pct = 100.0 * l_match / l_total
    results["g1_lidar_spherical_nworld8"] = {
        "total_rays": l_total,
        "geom_id_match_pct": round(l_match_pct, 4),
        "max_range_err_non_grazing_m": l_ng_err,
        "max_hitpoint_err_non_grazing_m": l_pt_err,
    }
    print(
        f"  [PASS] g1_lidar_spherical_nworld8: rays={l_total}, "
        f"geom_id_match={l_match_pct:.3f}%, max_range_err={l_ng_err:.2e} m, "
        f"max_hitpoint_err={l_pt_err:.2e} m",
        flush=True,
    )
    assert l_match_pct >= 99.5 and l_ng_err < 1e-3
    return results


def run_visual_policy_e2e(device: str) -> dict[str, Any]:
    """Attach MusaBatchCamera to mjlab Cartpole & Unitree G1 envs; train Conv2d+MLP zero-copy."""
    import torch
    import torch.nn as nn
    import warp as wp
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from musa_batch_camera import MjlabVisionWrapper

    print("\n=== [2/4] Zero-Copy Visual Policy End-to-End (Shared MUSA Stream) ===", flush=True)

    class VisualPolicyNet(nn.Module):
        def __init__(self, action_dim: int) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(4, 16, kernel_size=4, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((2, 2)),
                nn.Flatten(),
            )
            self.head = nn.Sequential(
                nn.Linear(64 * 4, 64),
                nn.Tanh(),
                nn.Linear(64, action_dim),
                nn.Tanh(),
            )

        def forward(self, rgbd_chw: torch.Tensor) -> torch.Tensor:
            return self.head(self.encoder(rgbd_chw))

    task_specs = [
        (
            "Mjlab-Cartpole-Balance",
            16,
            {
                "main": dict(
                    width=64,
                    height=64,
                    fovy=50.0,
                    pos=(0.0, -3.2, 0.6),
                    lookat=(0.0, 0.0, 0.3),
                    geom_groups=(0, 1, 2),
                    max_dist=20.0,
                )
            },
            None,
        ),
        (
            "Mjlab-Velocity-Flat-Unitree-G1",
            16,
            {
                "ego": dict(
                    width=64,
                    height=64,
                    fovy=65.0,
                    pos=(0.14, 0.0, 0.25),
                    lookat=(1.3, 0.0, -0.4),
                    body="torso_link",
                    track_mode="rigid",
                    body_exclude="torso_link",
                    geom_groups=(0, 1, 2),
                    max_dist=20.0,
                ),
                "chase": dict(
                    width=64,
                    height=64,
                    fovy=50.0,
                    pos=(2.0, -1.3, 0.8),
                    target_offset=(0.0, 0.0, 0.0),
                    body="pelvis",
                    track_mode="lookat_body",
                    geom_groups=(0, 1, 2),
                    max_dist=25.0,
                ),
            },
            {
                "height_scan": dict(
                    kind="height_scan",
                    grid_size=(1.6, 1.2),
                    grid_shape=(16, 16),
                    body="pelvis",
                    alignment="yaw",
                    body_exclude="pelvis",
                    geom_groups=(0, 1, 2),
                    max_dist=10.0,
                )
            },
        ),
    ]

    summary: dict[str, Any] = {}
    for task_name, num_envs, cams_cfg, lidars_cfg in task_specs:
        cfg = load_env_cfg(task_name)
        cfg.scene.num_envs = num_envs
        cfg.seed = 42

        env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
        wrapper = MjlabVisionWrapper(env, cameras=cams_cfg, lidars=lidars_cfg, enabled_geom_groups=(0, 1, 2))
        try:
            torch_dev = wrapper.cameras[next(iter(cams_cfg))].rgbd_chw.device
            act_dim = env.action_manager.total_action_dim
            torch.manual_seed(7)
            policy = VisualPolicyNet(act_dim).to(torch_dev)
            opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
            init_weights = [p.detach().clone() for p in policy.parameters()]

            primary_cam_name = next(iter(cams_cfg))
            primary_cam = wrapper.cameras[primary_cam_name]
            expected_ptrs = {
                "rgbd_chw": primary_cam._rgbd_chw_wp.ptr,
                "rgb": primary_cam._rgb_wp.ptr,
                "depth": primary_cam._depth_wp.ptr,
                "normal": primary_cam._normal_wp.ptr,
                "seg_geom_id": primary_cam._seg_wp.ptr,
            }

            # All 20 iterations run completely asynchronously on the shared MUSA external stream!
            with torch.cuda.stream(wrapper.torch_stream):
                _, extras = wrapper.reset()
                losses = []
                for step_idx in range(20):
                    frame = extras["vision"][primary_cam_name]
                    # Verify zero pointer copies on every single step!
                    assert frame.rgbd_chw.data_ptr() == expected_ptrs["rgbd_chw"]
                    assert frame.rgb.data_ptr() == expected_ptrs["rgb"]
                    assert frame.depth.data_ptr() == expected_ptrs["depth"]
                    assert frame.normal.data_ptr() == expected_ptrs["normal"]
                    assert frame.seg_geom_id.data_ptr() == expected_ptrs["seg_geom_id"]
                    assert frame.rgbd_chw.shape == (num_envs, 4, 64, 64)
                    assert frame.rgbd_chw.device.type == "musa"

                    actions = policy(frame.rgbd_chw)
                    # Differentiable surrogate visual control loss (encourage non-trivial action norm)
                    target = 0.25 * torch.sin(frame.rgbd_chw.mean(dim=(1, 2, 3), keepdim=True))
                    loss = ((actions - target) ** 2).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.detach())

                    _, _, _, _, extras = wrapper.step(actions.detach())

                # Stream-race verification: capture async policy output immediately after render,
                # then synchronize and re-run identical forward pass -> must match bit-for-bit!
                async_frame = extras["vision"][primary_cam_name]
                async_out = policy(async_frame.rgbd_chw).detach().clone()

            # Single host sync AFTER all 20 iterations + async check.
            wp.synchronize()
            torch.musa.synchronize()

            with torch.cuda.stream(wrapper.torch_stream):
                sync_out = policy(extras["vision"][primary_cam_name].rgbd_chw).detach().clone()
            torch.musa.synchronize()

            race_diff = float((async_out - sync_out).abs().max().item())
            assert race_diff == 0.0, f"{task_name}: stream race detected! max_diff={race_diff}"

            loss_vals = [float(l.item()) for l in losses]
            assert all(math.isfinite(v) for v in loss_vals), f"{task_name}: nonfinite loss"
            for p in policy.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all().item()
                assert torch.isfinite(p).all().item()
            updated = any(not torch.equal(a, b) for a, b in zip(init_weights, policy.parameters()))
            assert updated, f"{task_name}: policy weights did not update"

            lidar_ok = True
            if lidars_cfg:
                hscan = extras["lidar"]["height_scan"]
                assert hscan.ranges.shape == (num_envs, 256)
                assert torch.isfinite(hscan.ranges).all().item()
                assert hscan.ranges.data_ptr() == wrapper.lidars["height_scan"]._ranges_wp.ptr

            summary[task_name] = {
                "num_envs": num_envs,
                "iterations_no_sync": 20,
                "zero_copy_ptrs_verified": True,
                "stream_race_max_diff": race_diff,
                "loss_start": round(loss_vals[0], 6),
                "loss_end": round(loss_vals[-1], 6),
                "finite_grads_and_weights": True,
                "lidar_verified": bool(lidars_cfg and lidar_ok),
            }
            print(
                f"  [PASS] {task_name} (B={num_envs}, 20x async steps): "
                f"zero_copy=True, race_diff={race_diff:.1e}, "
                f"loss {loss_vals[0]:.5f} -> {loss_vals[-1]:.5f}",
                flush=True,
            )
        finally:
            wrapper.close()

    return summary


def run_benchmarks(device: str) -> dict[str, Any]:
    """Benchmark batched camera rendering and LiDAR throughput on S5000 (plus Warp vs Native A/B)."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from musa_batch_camera import MusaBatchCamera, MusaLidarSensor

    print("\n=== [3/4] Batched Throughput Benchmarks & A/B Comparison (Warp vs Native mp_31) ===", flush=True)
    bench: dict[str, Any] = {"camera": [], "lidar": [], "ab_comparison": []}

    # Back-to-back A/B benchmark (Pure-Warp baseline vs Native mp_31 SMEM-BVH2) with refit vs ray breakdown.
    ab_cases = [
        (
            "Unitree-G1 (35 meshes)",
            _load_g1_model,
            dict(pos=(2.0, -1.2, 1.35), lookat=(0.0, 0.0, 0.72), geom_groups=(0, 1, 2)),
            [(64, 256), (128, 256)],
        ),
        (
            "Cartpole (primitives)",
            _load_cartpole_model,
            dict(pos=(0.0, -3.2, 0.6), lookat=(0.0, 0.0, 0.3), geom_groups=(0, 1, 2)),
            [(64, 256)],
        ),
    ]
    print("  --- Back-to-Back A/B Breakdown (Pure-Warp vs Native mp_31 SMEM-BVH2) ---", flush=True)
    for scene_name, model_fn, cam_pose, res_nworld_list in ab_cases:
        mjm = model_fn()
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        for res, nworld in res_nworld_list:
            with wp.ScopedDevice(device):
                m_gpu = mjw.put_model(mjm)
                m_gpu.opt.graph_conditional = False
                d_gpu = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=64, njmax=128)
                mjw.forward(m_gpu, d_gpu)

                ab_entry: dict[str, Any] = {
                    "scene": scene_name,
                    "resolution": f"{res}x{res}",
                    "nworld": nworld,
                }
                for bk in ("warp", "native"):
                    cam = MusaBatchCamera(
                        mjm,
                        nworld=nworld,
                        width=res,
                        height=res,
                        fovy=50.0,
                        device=device,
                        backend=bk,
                        **cam_pose,
                    )
                    for _ in range(5):
                        cam.render(m_gpu, d_gpu, refit_bvh=True)
                    wp.synchronize()

                    iters_refit = 30
                    t0 = perf_counter()
                    for _ in range(iters_refit):
                        cam.scene_bvh.refit(m_gpu, d_gpu)
                    wp.synchronize()
                    refit_ms = 1000.0 * (perf_counter() - t0) / iters_refit

                    iters = 20 if (bk == "warp" and res == 128) else 40
                    t0 = perf_counter()
                    for _ in range(iters):
                        cam.render(m_gpu, d_gpu, refit_bvh=False)
                    wp.synchronize()
                    ray_ms = 1000.0 * (perf_counter() - t0) / iters

                    t0 = perf_counter()
                    for _ in range(iters):
                        cam.render(m_gpu, d_gpu, refit_bvh=True)
                    wp.synchronize()
                    total_ms = 1000.0 * (perf_counter() - t0) / iters

                    ab_entry[bk] = {
                        "backend": cam.active_backend,
                        "refit_ms": round(refit_ms, 3),
                        "ray_shade_ms": round(ray_ms, 3),
                        "total_ms": round(total_ms, 3),
                        "fps": round(nworld * 1000.0 / total_ms, 1),
                        "mpix_per_sec": round((nworld * res * res) / (total_ms * 1e3), 1),
                    }
                ab_entry["speedup_total"] = round(
                    ab_entry["warp"]["total_ms"] / max(ab_entry["native"]["total_ms"], 1e-6), 2
                )
                ab_entry["speedup_ray_shade"] = round(
                    ab_entry["warp"]["ray_shade_ms"] / max(ab_entry["native"]["ray_shade_ms"], 1e-6), 2
                )
                bench["ab_comparison"].append(ab_entry)
                w_r = ab_entry["warp"]
                n_r = ab_entry["native"]
                print(
                    f"  A/B | {scene_name:22s} | {res:3d}x{res:<3d} B={nworld:3d} | "
                    f"Warp: {w_r['total_ms']:7.3f} ms ({w_r['fps']:8.1f} FPS, refit={w_r['refit_ms']:.3f} ray={w_r['ray_shade_ms']:.3f}) -> "
                    f"Native: {n_r['total_ms']:6.3f} ms ({n_r['fps']:9.1f} FPS, refit={n_r['refit_ms']:.3f} ray={n_r['ray_shade_ms']:.3f}) | "
                    f"Speedup={ab_entry['speedup_total']:.2f}x (ray {ab_entry['speedup_ray_shade']:.2f}x)",
                    flush=True,
                )

    print("  --- Full Batch Sweep (Active Default Backend) ---", flush=True)

    scenes = [
        (
            "Unitree-G1 (35 meshes)",
            _load_g1_model,
            dict(pos=(2.0, -1.2, 1.35), lookat=(0.0, 0.0, 0.72), geom_groups=(0, 1, 2)),
        ),
        (
            "Cartpole (primitives)",
            _load_cartpole_model,
            dict(pos=(0.0, -3.2, 0.6), lookat=(0.0, 0.0, 0.3), geom_groups=(0, 1, 2)),
        ),
    ]

    for scene_name, model_fn, cam_pose in scenes:
        mjm = model_fn()
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        for res in (64, 128):
            for nworld in (1, 16, 64, 256):
                with wp.ScopedDevice(device):
                    m_gpu = mjw.put_model(mjm)
                    m_gpu.opt.graph_conditional = False
                    d_gpu = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=64, njmax=128)
                    mjw.forward(m_gpu, d_gpu)

                    cam = MusaBatchCamera(
                        mjm,
                        nworld=nworld,
                        width=res,
                        height=res,
                        fovy=50.0,
                        device=device,
                        **cam_pose,
                    )
                    # Warmup
                    for _ in range(5):
                        cam.render(m_gpu, d_gpu, refit_bvh=True)
                    wp.synchronize()

                    iters = 40 if (res == 64 or nworld <= 64) else 20
                    t0 = perf_counter()
                    for _ in range(iters):
                        cam.render(m_gpu, d_gpu, refit_bvh=True)
                    wp.synchronize()
                    elapsed = perf_counter() - t0

                ms_batch = 1000.0 * elapsed / iters
                fps = (nworld * iters) / elapsed
                mpix_s = (nworld * res * res * iters) / (elapsed * 1e6)
                row = {
                    "scene": scene_name,
                    "resolution": f"{res}x{res}",
                    "nworld": nworld,
                    "ms_per_batch": round(ms_batch, 3),
                    "fps": round(fps, 1),
                    "mpix_per_sec": round(mpix_s, 1),
                }
                bench["camera"].append(row)
                print(
                    f"  CAM | {scene_name:22s} | {res:3d}x{res:<3d} | B={nworld:3d} | "
                    f"{ms_batch:7.3f} ms/batch | {fps:10.1f} FPS | {mpix_s:7.1f} MPix/s",
                    flush=True,
                )

    # LiDAR benchmark: 512 envs x 256 rays on Unitree G1 (both spherical 16x16 and height-scan 16x16).
    mjm = _load_g1_model()
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    nworld_l = 512
    with wp.ScopedDevice(device):
        m_gpu = mjw.put_model(mjm)
        m_gpu.opt.graph_conditional = False
        d_gpu = mjw.put_data(mjm, mjd, nworld=nworld_l, nconmax=32, njmax=64)
        mjw.forward(m_gpu, d_gpu)

        lidar_configs = [
            (
                "spherical_16x16",
                MusaLidarSensor.spherical(
                    mjm,
                    nworld=nworld_l,
                    num_channels=16,
                    num_azimuth=16,
                    vfov_deg=(-25.0, 20.0),
                    body="torso_link",
                    alignment="body",
                    mount_pos=(0.12, 0.0, 0.25),
                    body_exclude="torso_link",
                    geom_groups=(0, 1, 2),
                    device=device,
                ),
            ),
            (
                "height_scan_16x16",
                MusaLidarSensor.height_scan(
                    mjm,
                    nworld=nworld_l,
                    grid_size=(1.6, 1.2),
                    grid_shape=(16, 16),
                    body="pelvis",
                    alignment="yaw",
                    body_exclude="pelvis",
                    geom_groups=(0, 1, 2),
                    device=device,
                ),
            ),
        ]

        for mode_name, lidar in lidar_configs:
            for _ in range(5):
                lidar.scan(m_gpu, d_gpu, refit_bvh=True)
            wp.synchronize()

            iters = 60
            t0 = perf_counter()
            for _ in range(iters):
                lidar.scan(m_gpu, d_gpu, refit_bvh=True)
            wp.synchronize()
            elapsed = perf_counter() - t0

            ms_batch = 1000.0 * elapsed / iters
            scans_s = (nworld_l * iters) / elapsed
            mrays_s = (nworld_l * lidar.num_rays * iters) / (elapsed * 1e6)
            row = {
                "scene": "Unitree-G1 (35 meshes)",
                "mode": mode_name,
                "backend": lidar.active_backend,
                "nworld": nworld_l,
                "num_rays": lidar.num_rays,
                "ms_per_batch": round(ms_batch, 3),
                "scans_per_sec": round(scans_s, 1),
                "mrays_per_sec": round(mrays_s, 2),
            }
            bench["lidar"].append(row)
            print(
                f"  LIDAR | {mode_name:18s} | B={nworld_l} x {lidar.num_rays} rays | "
                f"{ms_batch:7.3f} ms/batch | {scans_s:10.1f} scans/s | {mrays_s:6.2f} MRays/s ({lidar.active_backend})",
                flush=True,
            )

        # Back-to-back LiDAR A/B (Warp vs Native) on spherical_16x16 & height_scan_16x16
        bench["lidar_ab"] = []
        for mode_name, ctor_kwargs in (
            (
                "spherical_16x16",
                dict(
                    kind="spherical",
                    num_channels=16,
                    num_azimuth=16,
                    vfov_deg=(-25.0, 20.0),
                    body="torso_link",
                    alignment="body",
                    mount_pos=(0.12, 0.0, 0.25),
                    body_exclude="torso_link",
                    geom_groups=(0, 1, 2),
                ),
            ),
            (
                "height_scan_16x16",
                dict(
                    kind="height_scan",
                    grid_size=(1.6, 1.2),
                    grid_shape=(16, 16),
                    body="pelvis",
                    alignment="yaw",
                    body_exclude="pelvis",
                    geom_groups=(0, 1, 2),
                ),
            ),
        ):
            ab_l: dict[str, Any] = {"mode": mode_name, "nworld": nworld_l, "num_rays": 256}
            for bk in ("warp", "native"):
                kw = dict(ctor_kwargs)
                kind = kw.pop("kind")
                sensor = (
                    MusaLidarSensor.spherical(mjm, nworld=nworld_l, device=device, backend=bk, **kw)
                    if kind == "spherical"
                    else MusaLidarSensor.height_scan(mjm, nworld=nworld_l, device=device, backend=bk, **kw)
                )
                for _ in range(5):
                    sensor.scan(m_gpu, d_gpu, refit_bvh=True)
                wp.synchronize()
                iters_l = 40
                t0 = perf_counter()
                for _ in range(iters_l):
                    sensor.scan(m_gpu, d_gpu, refit_bvh=True)
                wp.synchronize()
                ms_tot = 1000.0 * (perf_counter() - t0) / iters_l
                ab_l[bk] = {
                    "ms_per_batch": round(ms_tot, 3),
                    "scans_per_sec": round(nworld_l * 1000.0 / ms_tot, 1),
                    "mrays_per_sec": round((nworld_l * 256) / (ms_tot * 1e3), 2),
                }
            ab_l["speedup_total"] = round(ab_l["warp"]["ms_per_batch"] / max(ab_l["native"]["ms_per_batch"], 1e-6), 2)
            bench["lidar_ab"].append(ab_l)
            print(
                f"  LIDAR A/B | {mode_name:18s} | B={nworld_l}x256 | "
                f"Warp: {ab_l['warp']['ms_per_batch']:.3f} ms -> Native: {ab_l['native']['ms_per_batch']:.3f} ms | "
                f"Speedup={ab_l['speedup_total']:.2f}x",
                flush=True,
            )

    return bench


def generate_visual_samples(device: str, out_dir: Path) -> dict[str, Any]:
    """Render high-resolution Unitree G1 visual proof PNGs (third-person + ego-centric)."""
    import mujoco
    import mujoco_warp as mjw
    from PIL import Image
    import warp as wp
    from musa_batch_camera import MusaBatchCamera

    print(f"\n=== [4/4] Generating Unitree G1 Visual Proof PNGs -> {out_dir} ===", flush=True)
    mjm = _load_g1_model()
    mjd = mujoco.MjData(mjm)
    mujoco.mj_resetData(mjm, mjd)
    # Give Unitree G1 a lively athletic pose (slight knee bend + raised waving arm).
    mjd.qpos[2] = 0.79
    joint_tweaks = {
        "left_shoulder_pitch_joint": -0.55,
        "left_shoulder_roll_joint": 0.35,
        "left_elbow_joint": 0.85,
        "right_shoulder_pitch_joint": -0.95,
        "right_shoulder_roll_joint": -0.45,
        "right_elbow_joint": 0.65,
        "left_hip_pitch_joint": -0.22,
        "left_knee_joint": 0.42,
        "left_ankle_pitch_joint": -0.20,
        "right_hip_pitch_joint": 0.15,
        "right_knee_joint": 0.25,
        "right_ankle_pitch_joint": -0.20,
        "waist_yaw_joint": 0.18,
    }
    for jname, val in joint_tweaks.items():
        try:
            jid = mjm.joint(jname).id
            mjd.qpos[mjm.jnt_qposadr[jid]] = val
        except KeyError:
            pass
    mujoco.mj_forward(mjm, mjd)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Any] = {}

    with wp.ScopedDevice(device):
        m_gpu = mjw.put_model(mjm)
        m_gpu.opt.graph_conditional = False
        d_gpu = mjw.put_data(mjm, mjd, nworld=1, nconmax=128, njmax=256)
        mjw.forward(m_gpu, d_gpu)

        # 1) Third-person studio view (256x256)
        cam_tp = MusaBatchCamera(
            mjm,
            nworld=1,
            width=256,
            height=256,
            fovy=45.0,
            pos=(1.75, -1.15, 1.28),
            lookat=(0.0, 0.0, 0.72),
            geom_groups=(0, 1, 2),
            checkerboard_ground=True,
            max_dist=35.0,
            device=device,
        )
        cam_tp.render(m_gpu, d_gpu, refit_bvh=True)
        tp_paths = cam_tp.save_samples_png(out_dir, env_idx=0, prefix="g1", depth_max_vis=4.5)

        # 2) Ego-centric torso_link camera view (256x256)
        cam_ego = MusaBatchCamera(
            mjm,
            nworld=1,
            width=256,
            height=256,
            fovy=68.0,
            pos=(0.14, 0.0, 0.28),
            lookat=(1.2, 0.0, -0.45),
            body="torso_link",
            track_mode="rigid",
            body_exclude="torso_link",
            geom_groups=(0, 1, 2),
            checkerboard_ground=True,
            max_dist=25.0,
            device=device,
            scene_bvh=cam_tp.scene_bvh,
        )
        cam_ego.render(m_gpu, d_gpu, refit_bvh=False)
        ego_paths = cam_ego.save_samples_png(out_dir, env_idx=0, prefix="g1_ego", depth_max_vis=4.5)

    for label, pdict in (("thirdperson", tp_paths), ("ego_torso", ego_paths)):
        saved[label] = {}
        for kind, path in pdict.items():
            img = Image.open(path)
            arr = np.asarray(img)
            std = float(arr.std())
            assert img.size == (256, 256) and arr.ndim == 3 and std > 5.0, (
                f"Invalid or blank sample PNG: {path} (shape={arr.shape}, std={std})"
            )
            saved[label][kind] = {
                "path": str(path),
                "size": list(img.size),
                "bytes": path.stat().st_size,
                "std": round(std, 2),
            }
            print(
                f"  [SAVED] {path.name}: {img.size[0]}x{img.size[1]}, "
                f"{path.stat().st_size} bytes, pixel_std={std:.2f}",
                flush=True,
            )

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=THIS_DIR / "samples")
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument(
        "--skip-bench", action="store_true", help="Skip throughput benchmarks for quick iteration"
    )
    args = parser.parse_args()

    os.environ["MUJOCO_GL"] = "disable"
    os.environ["MJLAB_USE_MUSA"] = "1"
    visible = os.environ.get("MUSA_VISIBLE_DEVICES", "")
    if not visible.isdigit():
        raise RuntimeError(f"Expected a single physical GPU ID in MUSA_VISIBLE_DEVICES, got {visible!r}")

    import torch
    import torch_musa  # noqa: F401
    import torchada  # noqa: F401
    import warp as wp

    cache_dir = os.environ.get("WARP_CACHE_DIR")
    if cache_dir:
        wp.config.kernel_cache_dir = cache_dir

    wp.init()
    devices = [d.alias for d in wp.get_devices() if not d.is_cpu]
    if len(devices) != 1:
        raise RuntimeError(f"Expected 1 GPU device, found {devices}")
    device = devices[0]
    print(f"S5000 Vision Verification on {device} | torch={torch.__version__} | warp={wp.__version__}")

    report: dict[str, Any] = {"device": device}
    from musa_batch_camera import get_native_kernel_stats

    native_stats = get_native_kernel_stats()
    if native_stats is not None:
        report["native_kernel_stats"] = native_stats
        print("\n=== Native mp_31 SMEM-BVH Kernel Stats ===", flush=True)
        for kname, kst in native_stats.items():
            print(
                f"  {kname:24s}: regs={kst['regs']:3d} | priv={kst['priv_bytes']:3d} B | "
                f"smem={kst['smem_bytes']:6d} B | blocks/SM={kst['active_blocks_per_sm']:2d} | "
                f"occ={kst['occupancy_pct']:5.1f}%",
                flush=True,
            )
    report["parity"] = run_parity_suite(device)
    report["visual_policy_e2e"] = run_visual_policy_e2e(device)
    if not args.skip_bench:
        report["benchmarks"] = run_benchmarks(device)
    report["samples"] = generate_visual_samples(device, args.samples_dir)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2))
        print(f"\nWrote JSON report -> {args.report_json}", flush=True)

    print("\nALL S5000 ZERO-EGL VISION VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
