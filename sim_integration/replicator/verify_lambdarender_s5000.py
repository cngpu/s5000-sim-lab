#!/usr/bin/env python3
"""End-to-end MTT S5000 verification & multi-GPU benchmark for LambdaRender-Ektro.

Verifies the native MTT S5000 ``LambdaRender-Ektro`` R2S2R photorealistic
rendering pipeline (zero Blender, zero Docker, zero per-frame PNG disk roundtrips):
  1. Consumes a real ``Unitree G1`` (35 meshes, 48 frames) rollout bundle from
     ``export_trajectory.py`` (or exports one on the fly via ``--export-python``).
  2. Benchmarks **1 GPU vs 2 GPUs** persistent worker pool at ``640x360 @ 16 spp``:
     - Raw path tracing (``--denoise none``): 1-GPU vs 2-GPU cold init, steady FPS,
       multi-GPU scaling efficiency, peak VRAM delta, and zero-disk H.264 pipe overhead
     - OIDN denoised (``--denoise oidn``): 1-GPU vs 2-GPU cold init vs steady-state FPS,
       plus back-to-back amortized trajectory pass on the SAME warm 2-GPU pool!
  3. Verifies pixel-for-pixel alignment against ``MusaBatchCamera`` fast RL renders
     (exact ``geom_id`` segmentation match rate and metric Z-depth MAE / P99).
  4. Verifies R2S2R lighting & PBR material randomization produces distinct, finite,
     non-blank frames (``mean_l1 > 0``) while preserving 100% invariant ``geom_id``
     segmentation & metric depth.
  5. Generates verified hero sample media (``g1_lambdarender_beauty.png``,
     ``g1_lambdarender_passes.png``, ``g1_lambdarender_vs_fast.png``, and zero-disk
     streaming ``g1_lambdarender_showcase.mp4``), validates the MP4 via ``ffprobe`` /
     decoded frame checks, and writes ``benchmark_lambdarender_s5000.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from render_lambdarender import (
    PersistentLambdaRenderPool,
    RenderJobConfig,
    SEG_ID_3DGS,
    SH_C0,
    TrajectoryBundle,
    colorize_depth_turbo,
    colorize_geom_id_seg,
    find_ffmpeg,
    write_3dgs_ply,
)


# ---------------------------------------------------------------------------
# Multi-GPU VRAM monitor (reads only the selected physical GPUs)
# ---------------------------------------------------------------------------

def _query_gpu_vram_map() -> dict[int, int]:
    try:
        out = subprocess.check_output(["mthreads-gmi"], text=True, stderr=subprocess.DEVNULL, timeout=5)
    except Exception:
        return {}
    pattern = re.compile(r"^\s*(\d+)\s+MTT\b.*?\|\s*\d+%\s+(\d+)MiB\(", re.MULTILINE)
    return {int(m.group(1)): int(m.group(2)) for m in pattern.finditer(out)}


class _MultiGpuVramMonitor:
    def __init__(self, gpus: Sequence[int], interval_s: float = 0.20):
        self.gpus = [int(g) for g in gpus]
        self.interval_s = interval_s
        snap = _query_gpu_vram_map()
        self.baseline = {g: snap.get(g, 0) for g in self.gpus}
        self.peak = dict(self.baseline)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            snap = _query_gpu_vram_map()
            for g in self.gpus:
                v = snap.get(g)
                if v is not None and v > self.peak[g]:
                    self.peak[g] = v
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "_MultiGpuVramMonitor":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def report(self) -> dict[str, Any]:
        deltas = {str(g): max(0, self.peak[g] - self.baseline[g]) for g in self.gpus}
        peaks = {str(g): self.peak[g] for g in self.gpus}
        return {
            "per_gpu_peak_mib": peaks,
            "per_gpu_delta_mib": deltas,
            "max_gpu_delta_mib": max(deltas.values()) if deltas else 0,
            "total_delta_mib": sum(deltas.values()),
        }


# ---------------------------------------------------------------------------
# Alignment, MP4 decode verification, and visual panel composition helpers
# ---------------------------------------------------------------------------

def _ray_depth_to_z_depth(ray_depth: np.ndarray, fovy_deg: float) -> np.ndarray:
    """Convert Euclidean ray depth (MusaBatchCamera default) to optical-axis Z-depth."""
    H, W = ray_depth.shape
    half_h = math.tan(math.radians(float(fovy_deg)) * 0.5)
    half_w = half_h * (float(W) / float(H))
    u = (np.arange(W, dtype=np.float32) + 0.5) / float(W)
    v = (np.arange(H, dtype=np.float32) + 0.5) / float(H)
    cx = (2.0 * u - 1.0) * half_w
    cy = (1.0 - 2.0 * v) * half_h
    cos_theta = 1.0 / np.sqrt(1.0 + cx[None, :] ** 2 + cy[:, None] ** 2)
    return ray_depth.astype(np.float32) * cos_theta


def _evaluate_alignment(
    bundle: TrajectoryBundle,
    frame_idx: int,
    lr_depth: np.ndarray,
    lr_seg: np.ndarray,
) -> dict[str, Any]:
    fc_dir = bundle.bundle_dir / (bundle.manifest.get("fast_camera_dir") or "fast_camera")
    d_path = fc_dir / f"depth_{frame_idx:04d}.npy"
    s_path = fc_dir / f"seg_{frame_idx:04d}.npy"
    if not d_path.is_file() or not s_path.is_file():
        raise FileNotFoundError(f"Missing MusaBatchCamera reference arrays for frame {frame_idx} in {fc_dir}")

    fc_depth_ray = np.load(d_path)
    fc_seg = np.load(s_path).astype(np.int32)
    fc_depth_z = _ray_depth_to_z_depth(fc_depth_ray, float(bundle.cam_fovy[frame_idx]))

    total_px = int(fc_seg.size)
    exact_all_px = int(np.sum(lr_seg == fc_seg))
    exact_all_pct = 100.0 * exact_all_px / max(total_px, 1)

    fg_mask = fc_seg > 0
    fg_total = int(np.sum(fg_mask))
    fg_exact = int(np.sum(lr_seg[fg_mask] == fc_seg[fg_mask])) if fg_total > 0 else 0
    fg_exact_pct = 100.0 * fg_exact / max(fg_total, 1)

    ref_hit = np.isfinite(fc_depth_z) & (fc_depth_z > 0.0) & (fc_depth_z < 34.5)
    valid = (
        np.isfinite(lr_depth)
        & (lr_depth > 0.0)
        & ref_hit
        & (lr_seg == fc_seg)
    )
    valid_px = int(np.sum(valid))
    ref_hit_px = int(np.sum(ref_hit))
    valid_depth_coverage_pct = 100.0 * valid_px / max(ref_hit_px, 1)

    valid_fg = valid & fg_mask
    valid_fg_px = int(np.sum(valid_fg))
    ref_fg_hit_px = int(np.sum(ref_hit & fg_mask))
    fg_depth_coverage_pct = 100.0 * valid_fg_px / max(ref_fg_hit_px, 1)

    if valid_px > 0:
        zdiff = np.abs(lr_depth[valid] - fc_depth_z[valid])
        depth_mae_m = round(float(zdiff.mean()), 6)
        depth_p99_err_m = round(float(np.percentile(zdiff, 99.0)), 6)
    else:
        depth_mae_m = float("inf")
        depth_p99_err_m = float("inf")

    if valid_fg_px > 0:
        zdiff_fg = np.abs(lr_depth[valid_fg] - fc_depth_z[valid_fg])
        fg_depth_mae_m = round(float(zdiff_fg.mean()), 6)
    else:
        fg_depth_mae_m = float("inf")

    return {
        "frame": int(frame_idx),
        "total_px": total_px,
        "exact_geom_id_match_px": exact_all_px,
        "exact_geom_id_match_pct": round(exact_all_pct, 5),
        "foreground_robot_px": fg_total,
        "foreground_robot_exact_match_pct": round(fg_exact_pct, 5),
        "unique_geom_ids_lambdarender": int(len(np.unique(lr_seg))),
        "unique_geom_ids_fast_camera": int(len(np.unique(fc_seg))),
        "ref_hit_px": ref_hit_px,
        "valid_depth_px": valid_px,
        "valid_depth_coverage_pct": round(valid_depth_coverage_pct, 5),
        "foreground_valid_depth_px": valid_fg_px,
        "foreground_depth_coverage_pct": round(fg_depth_coverage_pct, 5),
        "depth_mae_m": depth_mae_m,
        "depth_p99_err_m": depth_p99_err_m,
        "foreground_depth_mae_m": fg_depth_mae_m,
    }


def _verify_mp4_video(mp4_path: Path, expected_frames: int, expected_w: int, expected_h: int) -> dict[str, Any]:
    """Verify H.264 yuv420p stream metadata and decode frames to check std & motion."""
    ffmpeg = find_ffmpeg()
    ffprobe = shutil.which("ffprobe")
    stream_meta: dict[str, Any] = {}

    if ffprobe:
        probe_cmd = [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_frames,r_frame_rate",
            "-of", "json",
            str(mp4_path),
        ]
        probe = json.loads(subprocess.check_output(probe_cmd, text=True))
        if probe.get("streams"):
            stream_meta = probe["streams"][0]
    else:
        # Fallback: parse ffmpeg -i stderr for codec, pix_fmt, resolution.
        proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(mp4_path)], capture_output=True, text=True)
        m = re.search(r"Video:\s*(\w+).*?,\s*(yuv\w+).*?,\s*(\d+)x(\d+)", proc.stderr)
        if m:
            stream_meta = {
                "codec_name": m.group(1),
                "pix_fmt": m.group(2),
                "width": int(m.group(3)),
                "height": int(m.group(4)),
            }

    # Decode raw rgb24 frames back via ffmpeg stdout pipe (zero temp files!).
    dec_cmd = [
        ffmpeg,
        "-v", "error",
        "-i", str(mp4_path),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1",
    ]
    raw = subprocess.check_output(dec_cmd)
    frame_bytes = expected_w * expected_h * 3
    if len(raw) % frame_bytes != 0:
        raise AssertionError(f"Decoded byte count {len(raw)} not divisible by frame size {frame_bytes}")
    n_decoded = len(raw) // frame_bytes
    if n_decoded != expected_frames:
        raise AssertionError(f"MP4 frame count mismatch: got {n_decoded}, expected {expected_frames}")

    frames = np.frombuffer(raw, dtype=np.uint8).reshape(n_decoded, expected_h, expected_w, 3).astype(np.float32)
    if not np.all(np.isfinite(frames)):
        raise AssertionError("Non-finite pixels decoded from MP4")

    stds = [float(frames[i].std()) for i in range(n_decoded)]
    means = [float(frames[i].mean()) for i in range(n_decoded)]
    diffs = [float(np.mean(np.abs(frames[i + 1] - frames[i]))) for i in range(n_decoded - 1)]

    min_std = min(stds)
    mean_diff = float(np.mean(diffs)) if diffs else 0.0
    if min_std <= 10.0:
        raise AssertionError(f"MP4 contains low-contrast/blank frame (min_pixel_std={min_std:.2f})")
    if n_decoded > 1 and mean_diff <= 0.5:
        raise AssertionError(f"MP4 has insufficient motion (mean_interframe_l1={mean_diff:.3f})")

    pix_fmt = str(stream_meta.get("pix_fmt", ""))
    if pix_fmt and not pix_fmt.startswith("yuv420p"):
        raise AssertionError(f"Expected yuv420p MP4, got {pix_fmt}")

    size_bytes = mp4_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    if size_mb >= 3.0:
        raise AssertionError(f"Showcase MP4 exceeds 3 MB budget: {size_mb:.3f} MB")

    return {
        "file": mp4_path.name,
        "codec": stream_meta.get("codec_name", "h264"),
        "pix_fmt": pix_fmt or "yuv420p",
        "width": expected_w,
        "height": expected_h,
        "frames": n_decoded,
        "size_bytes": size_bytes,
        "size_mb": round(size_mb, 3),
        "min_pixel_std": round(min_std, 2),
        "mean_pixel_luma": round(float(np.mean(means)), 2),
        "mean_interframe_l1": round(mean_diff, 3),
        "max_interframe_l1": round(float(max(diffs)) if diffs else 0.0, 3),
    }


def _load_font(size: int = 16):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(cand).exists():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def _label_tile(
    img: Image.Image,
    title: str,
    subtitle: str = "",
    target_size: tuple[int, int] | None = None,
) -> Image.Image:
    im = img.convert("RGB")
    if target_size is not None and im.size != target_size:
        im = im.resize(target_size, Image.Resampling.LANCZOS)
    w, h = im.size
    bar_h = 34
    canvas = Image.new("RGB", (w, h + bar_h), (18, 22, 30))
    canvas.paste(im, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    font_main = _load_font(15)
    font_sub = _load_font(12)
    draw.text((12, 8), title, fill=(238, 243, 250), font=font_main)
    if subtitle:
        bbox = draw.textbbox((0, 0), subtitle, font=font_sub)
        sw = bbox[2] - bbox[0]
        draw.text((w - sw - 12, 10), subtitle, fill=(142, 196, 240), font=font_sub)
    return canvas


def _make_grid_panel(tiles: list[Image.Image], cols: int, pad: int = 10) -> Image.Image:
    rows = math.ceil(len(tiles) / cols)
    tw, th = tiles[0].size
    W = cols * tw + (cols + 1) * pad
    H = rows * th + (rows + 1) * pad
    out = Image.new("RGB", (W, H), (11, 14, 20))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        out.paste(tile, (pad + c * (tw + pad), pad + r * (th + pad)))
    return out


def generate_robotics_lab_3dgs_ply(
    out_ply: Path,
    cam_pos: np.ndarray,
    cam_lookat: np.ndarray,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate a realistic multi-thousand-Gaussian robotics lab 3DGS ``.ply`` scene.

    Anchored cleanly to the hero camera frame so it contains:
      - Background curved robotics-lab backdrop wall + architectural accent LED
        strip + side calibration workbench & telemetry rack (behind the robot).
      - Foreground industrial safety calibration bollard (positioned between the
        camera and the robot's lower-right silhouette) to prove true ray-order
        bidirectional depth occlusion: robot occludes background 3DGS AND
        foreground 3DGS occludes the robot!
    """
    rng = np.random.default_rng(seed)
    c_pos = np.asarray(cam_pos, dtype=np.float64)
    c_look = np.asarray(cam_lookat, dtype=np.float64)

    fwd = c_look - c_pos
    fwd_xy = np.array([fwd[0], fwd[1], 0.0], dtype=np.float64)
    fwd_norm = np.linalg.norm(fwd_xy)
    if fwd_norm < 1e-6:
        fwd_xy = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    else:
        fwd_xy /= fwd_norm
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right_xy = np.cross(fwd_xy, up)
    right_xy /= max(np.linalg.norm(right_xy), 1e-8)

    center_xy = np.array([c_look[0], c_look[1], 0.0], dtype=np.float64)

    pos_list: list[np.ndarray] = []
    scale_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    opa_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []

    def _add_block(
        pts_world: np.ndarray,
        scales: np.ndarray,
        rgbs: np.ndarray,
        opas: np.ndarray,
    ) -> None:
        n = pts_world.shape[0]
        pos_list.append(pts_world.astype(np.float32))
        scale_list.append(scales.astype(np.float32))
        rot_list.append(np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1)))
        opa_list.append(opas.astype(np.float32))
        rgb_list.append(np.clip(rgbs, 0.02, 0.98).astype(np.float32))

    # 1. Curved architectural robotics lab backdrop wall (behind robot: +2.05 m along fwd_xy).
    n_wall_u, n_wall_v = 110, 48
    u_vals = np.linspace(-2.55, 2.55, n_wall_u)
    z_vals = np.linspace(0.04, 2.15, n_wall_v)
    uu, zz = np.meshgrid(u_vals, z_vals)
    uu = uu.ravel() + rng.uniform(-0.012, 0.012, uu.size)
    zz = zz.ravel() + rng.uniform(-0.012, 0.012, zz.size)
    # Gentle studio cyclorama curve wrapping slightly around sides.
    depth_bg = 2.05 - 0.14 * (uu ** 2) / 6.5
    wall_pts = center_xy + fwd_xy * depth_bg[:, None] + right_xy * uu[:, None] + up * zz[:, None]

    # Subtle architectural acoustic panels + warm/cool lighting gradient + horizontal cyan LED strip.
    panel_seam = (np.abs(((uu + 3.0) % 0.85) - 0.425) > 0.405) | (np.abs(((zz) % 0.55) - 0.275) > 0.262)
    grad_z = np.clip(zz / 2.15, 0.0, 1.0)
    wall_rgb = np.column_stack([
        0.16 + 0.10 * (1.0 - grad_z) + 0.03 * np.sin(uu * 2.5),
        0.19 + 0.11 * (1.0 - grad_z) + 0.02 * np.cos(uu * 1.8),
        0.24 + 0.13 * (1.0 - grad_z),
    ])
    wall_rgb[panel_seam] *= 0.62
    # Warm architectural wainscoting band near floor (z < 0.42m) & bright cyan lab accent strip (z ~ 1.48m).
    low_band = zz < 0.42
    wall_rgb[low_band] = np.array([0.22, 0.25, 0.30]) + rng.uniform(-0.015, 0.015, (int(np.sum(low_band)), 3))
    led_band = (zz > 1.43) & (zz < 1.52) & (np.abs(uu) < 2.1)
    wall_rgb[led_band] = np.array([0.26, 0.78, 0.96])
    wall_scales = np.tile(np.array([0.044, 0.044, 0.044], dtype=np.float32), (wall_pts.shape[0], 1))
    wall_opas = np.full((wall_pts.shape[0],), 0.96, dtype=np.float32)
    _add_block(wall_pts, wall_scales, wall_rgb, wall_opas)

    # 2. Left background robotics workbench + dual monitor / calibration crates (right_xy = -1.25 m, fwd = +1.35 m).
    def _add_box_surface(
        c_fwd: float,
        c_right: float,
        c_z: float,
        hx: float,
        hy: float,
        hz: float,
        base_color: tuple[float, float, float],
        density_step: float = 0.042,
        splat_r: float = 0.032,
        color_fn=None,
    ) -> None:
        pts_local = []
        # Front face (-fwd), top face (+z), left/right faces (+/-right).
        nu = max(3, int(round(2 * hy / density_step)))
        nv = max(3, int(round(2 * hz / density_step)))
        nw = max(3, int(round(2 * hx / density_step)))
        # Front face facing camera
        y_g, z_g = np.meshgrid(np.linspace(-hy, hy, nu), np.linspace(-hz, hz, nv))
        pts_local.append(np.column_stack([np.full(y_g.size, -hx), y_g.ravel(), z_g.ravel()]))
        # Top face
        x_g, y_g2 = np.meshgrid(np.linspace(-hx, hx, nw), np.linspace(-hy, hy, nu))
        pts_local.append(np.column_stack([x_g.ravel(), y_g2.ravel(), np.full(x_g.size, hz)]))
        # Left & right side faces
        x_g3, z_g3 = np.meshgrid(np.linspace(-hx, hx, nw), np.linspace(-hz, hz, nv))
        pts_local.append(np.column_stack([x_g3.ravel(), np.full(x_g3.size, -hy), z_g3.ravel()]))
        pts_local.append(np.column_stack([x_g3.ravel(), np.full(x_g3.size, hy), z_g3.ravel()]))
        loc = np.vstack(pts_local)
        loc += rng.uniform(-0.004, 0.004, loc.shape)
        pts_w = (
            center_xy
            + fwd_xy * (c_fwd + loc[:, 0:1])
            + right_xy * (c_right + loc[:, 1:2])
            + up * (c_z + loc[:, 2:3])
        )
        if color_fn is not None:
            cols = color_fn(loc, np.asarray(base_color, dtype=np.float32))
        else:
            cols = np.tile(np.asarray(base_color, dtype=np.float32), (loc.shape[0], 1))
            cols += rng.uniform(-0.02, 0.02, cols.shape)
        _add_block(
            pts_w,
            np.full((pts_w.shape[0], 3), splat_r, dtype=np.float32),
            cols,
            np.full((pts_w.shape[0],), 0.96, dtype=np.float32),
        )

    # Left lab workbench (warm wood butcher-block top + dark steel cabinet base + orange tool case).
    _add_box_surface(1.35, -1.18, 0.36, 0.32, 0.56, 0.36, (0.20, 0.23, 0.28), density_step=0.045, splat_r=0.034)
    _add_box_surface(1.35, -1.18, 0.75, 0.35, 0.60, 0.04, (0.62, 0.44, 0.28), density_step=0.038, splat_r=0.028)
    _add_box_surface(1.32, -1.05, 0.92, 0.16, 0.20, 0.13, (0.86, 0.38, 0.14), density_step=0.032, splat_r=0.025)
    # Right background telemetry rack (dark slate server rack with green/cyan status bars).
    def _rack_color(loc: np.ndarray, base: np.ndarray) -> np.ndarray:
        cols = np.tile(base, (loc.shape[0], 1))
        bar = (np.abs(((loc[:, 2] + 0.8) % 0.22) - 0.11) < 0.018) & (loc[:, 0] < -0.20)
        cols[bar] = np.array([0.16, 0.82, 0.68], dtype=np.float32)
        return cols

    _add_box_surface(1.42, 1.24, 0.68, 0.26, 0.34, 0.68, (0.14, 0.17, 0.22), density_step=0.044, splat_r=0.033, color_fn=_rack_color)

    # 3. Foreground industrial safety calibration bollard (IN FRONT of robot: -0.78 m along fwd_xy, +0.20 m right_xy).
    # Positioned to cleanly partially occlude the robot's right leg/lower torso while leaving 80%+ of G1 clear!
    bollard_fwd = -0.78
    bollard_right = 0.20
    bollard_height = 0.64
    bollard_radius = 0.088
    n_theta, n_z = 38, 44
    th_g, z_g = np.meshgrid(np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False), np.linspace(0.02, bollard_height, n_z))
    th_f, z_f = th_g.ravel(), z_g.ravel()
    bx = bollard_fwd + bollard_radius * np.cos(th_f)
    by = bollard_right + bollard_radius * np.sin(th_f)
    b_pts = center_xy + fwd_xy * bx[:, None] + right_xy * by[:, None] + up * z_f[:, None]

    # High-visibility safety amber/orange & crisp white reflective hazard stripes + dark base collar.
    stripe_idx = ((z_f / 0.105).astype(np.int32)) % 2
    b_cols = np.where(
        (z_f < 0.10)[:, None],
        np.array([0.12, 0.13, 0.16], dtype=np.float32),
        np.where(
            stripe_idx[:, None] == 0,
            np.array([0.94, 0.46, 0.09], dtype=np.float32),
            np.array([0.92, 0.94, 0.96], dtype=np.float32),
        ),
    )
    # Add bollard top cap disk so elevated views also see a clean solid top.
    r_cap, th_cap = np.meshgrid(np.linspace(0.0, bollard_radius, 7), np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False))
    cap_pts = (
        center_xy
        + fwd_xy * (bollard_fwd + (r_cap * np.cos(th_cap)).ravel())[:, None]
        + right_xy * (bollard_right + (r_cap * np.sin(th_cap)).ravel())[:, None]
        + up * np.full((r_cap.size, 1), bollard_height + 0.005)
    )
    cap_cols = np.tile(np.array([0.18, 0.20, 0.24], dtype=np.float32), (cap_pts.shape[0], 1))
    fg_pts = np.vstack([b_pts, cap_pts])
    fg_cols = np.vstack([b_cols, cap_cols])
    _add_block(
        fg_pts,
        np.full((fg_pts.shape[0], 3), 0.019, dtype=np.float32),
        fg_cols,
        np.full((fg_pts.shape[0],), 0.985, dtype=np.float32),
    )

    all_pos = np.vstack(pos_list)
    all_scales = np.vstack(scale_list)
    all_rots = np.vstack(rot_list)
    all_opas = np.concatenate(opa_list)
    all_rgb = np.vstack(rgb_list)
    # Convert sRGB [0, 1] -> SH DC coefficient (clamp(SH_C0 * sh_dc + 0.5, 0, 1) == rgb).
    all_sh_dc = ((all_rgb - 0.5) / SH_C0).astype(np.float32)

    written = write_3dgs_ply(out_ply, all_pos, all_scales, all_rots, all_opas, all_sh_dc)
    return {
        "ply_path": str(written),
        "num_gaussians": int(all_pos.shape[0]),
        "num_foreground_occluder_gaussians": int(fg_pts.shape[0]),
        "size_bytes": int(written.stat().st_size),
    }


def _compute_temporal_smoothness(rgb_seq: list[np.ndarray]) -> dict[str, Any]:
    """Compute pixel std, adjacent interframe L1, and midpoint chunk-boundary ratio."""
    arrs = [f.astype(np.float32) for f in rgb_seq]
    stds = [float(a.std()) for a in arrs]
    diffs = [float(np.mean(np.abs(arrs[i + 1] - arrs[i]))) for i in range(len(arrs) - 1)]
    mid_idx = (len(arrs) // 2) - 1
    mid_diff = diffs[mid_idx] if 0 <= mid_idx < len(diffs) else 0.0
    mean_diff = float(np.mean(diffs)) if diffs else 0.0
    return {
        "min_pixel_std": round(min(stds), 2),
        "mean_pixel_std": round(float(np.mean(stds)), 2),
        "mean_interframe_l1": round(mean_diff, 3),
        "max_interframe_l1": round(float(max(diffs)) if diffs else 0.0, 3),
        "chunk_boundary_idx": int(mid_idx),
        "chunk_boundary_l1": round(mid_diff, 3),
        "chunk_boundary_to_mean_ratio": round(mid_diff / max(mean_diff, 1e-6), 3),
    }


# ---------------------------------------------------------------------------
# Main verification & benchmark runner
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/s5000-lambdarender-verify"),
        help="Scratch directory for intermediate outputs (default: /tmp/s5000-lambdarender-verify)",
    )
    ap.add_argument(
        "--samples-dir",
        type=Path,
        default=None,
        help="Output directory for verified sample PNGs/MP4 (default: <work-dir>/samples)",
    )
    ap.add_argument(
        "--benchmark-json",
        type=Path,
        default=None,
        help="Output path for benchmark_lambdarender_s5000.json (default: <work-dir>/benchmark_lambdarender_s5000.json)",
    )
    ap.add_argument("--bundle-dir", type=Path, default=None, help="Existing export_trajectory.py bundle directory")
    ap.add_argument("--export-python", type=str, default=sys.executable, help="Python executable for export_trajectory.py if --bundle-dir is omitted")
    ap.add_argument("--task", default="Mjlab-Velocity-Flat-Unitree-G1")
    ap.add_argument("--gpus", default="0,1", help="Two physical S5000 GPUs for 1-GPU vs 2-GPU benchmark (e.g. '0,1')")
    ap.add_argument("--num-frames", type=int, default=48)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--hero-width", type=int, default=960)
    ap.add_argument("--hero-height", type=int, default=540)
    ap.add_argument("--hero-spp", type=int, default=64)
    ap.add_argument("--temporal-warmup", type=int, default=3, help="Leading warmup frames per non-first GPU for ReLAX/TAA")
    ap.add_argument("--verify-ektro-export", action="store_true", help="Also verify export_trajectory.py --backend ektro end-to-end")
    args = ap.parse_args(argv)

    if args.samples_dir is None:
        args.samples_dir = args.work_dir / "samples"
    if args.benchmark_json is None:
        args.benchmark_json = args.work_dir / "benchmark_lambdarender_s5000.json"

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if len(gpus) < 2:
        raise ValueError("--gpus must list at least 2 GPU IDs for 1-GPU vs 2-GPU scaling verification (e.g. '5,6')")
    gpu_single = [gpus[0]]
    gpu_dual = gpus[:2]

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.samples_dir.mkdir(parents=True, exist_ok=True)
    args.benchmark_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. Resolve or export Unitree G1 trajectory bundle.
    if args.bundle_dir is not None and (args.bundle_dir / "trajectory.json").is_file():
        bundle_dir = args.bundle_dir.resolve()
        print(f"\n=== [1/10] Using existing trajectory bundle: {bundle_dir} ===", flush=True)
    else:
        bundle_dir = (args.work_dir / "g1_bundle").resolve()
        print(f"\n=== [1/10] Exporting real mjlab GPU rollout on GPU {gpu_single[0]} ===", flush=True)
        exp_env = os.environ.copy()
        exp_env["MUSA_VISIBLE_DEVICES"] = str(gpu_single[0])
        exp_env["MUJOCO_GL"] = "disable"
        exp_env["MJLAB_USE_MUSA"] = "1"
        subprocess.run(
            [
                args.export_python,
                str(THIS_DIR / "export_trajectory.py"),
                "--task", args.task,
                "--out-dir", str(bundle_dir),
                "--policy", "gait",
                "--num-frames", str(args.num_frames),
                "--width", str(args.width),
                "--height", str(args.height),
                "--render-fast-camera",
            ],
            env=exp_env,
            check=True,
        )

    traj_json = bundle_dir / "trajectory.json"
    bundle = TrajectoryBundle(traj_json)
    all_frames = list(range(bundle.num_frames))
    hero_frame = min(bundle.num_frames - 1, max(0, bundle.num_frames // 3))

    # 2. Raw (denoise=none) 1-GPU vs 2-GPU Persistent Pool + Zero-Disk Streaming MP4 Benchmark.
    print(f"\n=== [2/10] Raw Path Tracing Benchmark ({args.width}x{args.height} @ {args.spp} spp, 1-GPU vs 2-GPU) ===", flush=True)
    raw_cfg = RenderJobConfig(
        width=args.width,
        height=args.height,
        spp=args.spp,
        denoise="none",
        output_depth=True,
        output_seg=True,
    )

    time.sleep(0.35)
    with _MultiGpuVramMonitor(gpu_single) as vmon_raw1:
        with PersistentLambdaRenderPool(traj_json, gpus=gpu_single, config=raw_cfg) as pool:
            raw_1gpu = pool.render_frames(
                all_frames,
                out_mp4=args.work_dir / "bench_raw_1gpu.mp4",
            )
    raw_1gpu["vram"] = vmon_raw1.report()
    print(
        f"  Raw 1-GPU (GPU {gpu_single[0]}): init={raw_1gpu['pool_init_wall_s']:.2f}s | "
        f"steady={raw_1gpu['steady_fps']:.3f} fps ({raw_1gpu['render_wall_s']:.2f}s for {bundle.num_frames} fr) | "
        f"VRAM +{raw_1gpu['vram']['max_gpu_delta_mib']} MiB | mp4_pipe={raw_1gpu['mp4']['pipe_encode_overhead_s']:.3f}s",
        flush=True,
    )

    time.sleep(0.35)
    with _MultiGpuVramMonitor(gpu_dual) as vmon_raw2:
        with PersistentLambdaRenderPool(traj_json, gpus=gpu_dual, config=raw_cfg) as pool:
            raw_2gpu = pool.render_frames(
                all_frames,
                out_mp4=args.work_dir / "bench_raw_2gpu.mp4",
            )
    raw_2gpu["vram"] = vmon_raw2.report()
    raw_speedup = raw_2gpu["steady_fps"] / max(raw_1gpu["steady_fps"], 1e-6)
    raw_eff_pct = 100.0 * raw_speedup / len(gpu_dual)
    print(
        f"  Raw 2-GPU (GPUs {gpu_dual}): init={raw_2gpu['pool_init_wall_s']:.2f}s | "
        f"steady={raw_2gpu['steady_fps']:.3f} fps ({raw_2gpu['render_wall_s']:.2f}s for {bundle.num_frames} fr) | "
        f"speedup={raw_speedup:.2f}x ({raw_eff_pct:.1f}% eff) | VRAM +{raw_2gpu['vram']['per_gpu_delta_mib']} MiB",
        flush=True,
    )

    # 3. OIDN Denoised 1-GPU vs 2-GPU Persistent Pool + Amortization + Alignment + R2S2R Randomization!
    print(f"\n=== [3/10] OIDN Denoised Persistent Pool Benchmark ({args.width}x{args.height} @ {args.spp} spp, 1-GPU vs 2-GPU) ===", flush=True)
    oidn_cfg = RenderJobConfig(
        width=args.width,
        height=args.height,
        spp=args.spp,
        denoise="oidn",
        output_depth=True,
        output_seg=True,
    )

    time.sleep(0.35)
    with _MultiGpuVramMonitor(gpu_single) as vmon_oidn1:
        with PersistentLambdaRenderPool(traj_json, gpus=gpu_single, config=oidn_cfg) as pool:
            oidn_1gpu = pool.render_frames(
                all_frames,
                out_mp4=args.work_dir / "bench_oidn_1gpu.mp4",
            )
    oidn_1gpu["vram"] = vmon_oidn1.report()
    print(
        f"  OIDN 1-GPU (GPU {gpu_single[0]}): init={oidn_1gpu['pool_init_wall_s']:.2f}s | "
        f"steady={oidn_1gpu['steady_fps']:.3f} fps ({oidn_1gpu['render_wall_s']:.2f}s for {bundle.num_frames} fr) | "
        f"VRAM +{oidn_1gpu['vram']['max_gpu_delta_mib']} MiB",
        flush=True,
    )

    showcase_mp4 = args.samples_dir / "g1_lambdarender_showcase.mp4"
    time.sleep(0.35)
    with _MultiGpuVramMonitor(gpu_dual) as vmon_oidn2:
        with PersistentLambdaRenderPool(traj_json, gpus=gpu_dual, config=oidn_cfg) as pool:
            # Pass 1: Full 48-frame zero-disk streaming H.264 showcase MP4 + passes NPZ!
            oidn_2gpu_pass1 = pool.render_frames(
                all_frames,
                out_mp4=showcase_mp4,
                out_npz=args.work_dir / "g1_passes_all.npz",
                return_arrays=True,
                return_depth=True,
                return_seg=True,
            )

            # Pass 2 (ZERO re-init!): Back-to-back amortized trajectory render on the SAME warm 2-GPU OIDN pool!
            oidn_2gpu_amortized = pool.render_frames(
                all_frames,
                out_mp4=args.work_dir / "bench_oidn_2gpu_pass2.mp4",
            )

            # 4. Pixel-Alignment Verification vs MusaBatchCamera on frames 0 and 24.
            print("\n=== [4/10] Pixel Alignment Verification vs MusaBatchCamera ===", flush=True)
            align_results: list[dict[str, Any]] = []
            for check_fr in (0, bundle.num_frames // 2):
                res = _evaluate_alignment(
                    bundle,
                    check_fr,
                    oidn_2gpu_pass1["depth"][check_fr],
                    oidn_2gpu_pass1["seg_geom_id"][check_fr],
                )
                align_results.append(res)
                print(
                    f"  Frame {check_fr:2d}: seg_all={res['exact_geom_id_match_pct']:.4f}% | "
                    f"seg_robot={res['foreground_robot_exact_match_pct']:.4f}% | "
                    f"depth_mae={res['depth_mae_m'] * 1000.0:.4f} mm (p99={res['depth_p99_err_m'] * 1000.0:.4f} mm)",
                    flush=True,
                )
                if res["exact_geom_id_match_pct"] < 99.0:
                    raise AssertionError(f"geom_id alignment below 99%: {res}")
                if res["foreground_robot_exact_match_pct"] < 99.9:
                    raise AssertionError(f"Foreground robot geom_id alignment below 99.9%: {res}")
                if res["valid_depth_px"] <= 0 or res["valid_depth_coverage_pct"] < 95.0:
                    raise AssertionError(f"Valid depth coverage below 95%: {res}")
                if res["foreground_valid_depth_px"] <= 0 or res["foreground_depth_coverage_pct"] < 95.0:
                    raise AssertionError(f"Foreground valid depth coverage below 95%: {res}")
                if not math.isfinite(res["depth_mae_m"]) or res["depth_mae_m"] > 0.005:
                    raise AssertionError(f"Metric depth MAE exceeds 5 mm: {res}")
                if not math.isfinite(res["foreground_depth_mae_m"]) or res["foreground_depth_mae_m"] > 0.005:
                    raise AssertionError(f"Foreground metric depth MAE exceeds 5 mm: {res}")

            # 5. R2S2R Visual Domain Randomization Check (reusing SAME warm 2-GPU OIDN pool!).
            print("\n=== [5/10] R2S2R Lighting & Material Domain Randomization Check ===", flush=True)
            base_rgb = oidn_2gpu_pass1["rgb"][hero_frame].astype(np.float32)
            base_seg = oidn_2gpu_pass1["seg_geom_id"][hero_frame]
            base_depth = oidn_2gpu_pass1["depth"][hero_frame]

            rand_variants: list[dict[str, Any]] = []
            rand_rgbs: list[np.ndarray] = []
            variant_specs = [
                ("rand_seed_101", RenderJobConfig(width=args.width, height=args.height, spp=args.spp, denoise="oidn", randomize_lighting=True, randomize_materials=True, rand_seed=101)),
                ("rand_seed_202", RenderJobConfig(width=args.width, height=args.height, spp=args.spp, denoise="oidn", randomize_lighting=True, randomize_materials=True, rand_seed=202)),
                ("azimuth_135_ev04", RenderJobConfig(width=args.width, height=args.height, spp=args.spp, denoise="oidn", env_azimuth=135.0, exposure=0.4, lighting_preset="warm_lab")),
            ]
            for vname, vcfg in variant_specs:
                t_rec0 = time.perf_counter()
                pool.reconfigure_lighting(vcfg)
                rec_ms = (time.perf_counter() - t_rec0) * 1000.0
                vres = pool.render_frames([hero_frame], return_arrays=True, return_depth=True, return_seg=True)
                vrgb = vres["rgb"][hero_frame].astype(np.float32)
                vdepth = vres["depth"][hero_frame]
                vseg = vres["seg_geom_id"][hero_frame]
                if not np.all(np.isfinite(vrgb)) or not np.all(np.isfinite(vdepth)):
                    raise AssertionError(f"Non-finite output in R2S2R variant {vname}")
                vstd = float(vrgb.std())
                mean_l1_vs_base = float(np.mean(np.abs(vrgb - base_rgb)))
                seg_invariance_pct = float(np.mean(vseg == base_seg) * 100.0)
                depth_invariance_max_m = float(np.max(np.abs(vdepth - base_depth)))
                if vstd <= 10.0:
                    raise AssertionError(f"Blank R2S2R variant {vname} (std={vstd:.2f})")
                if mean_l1_vs_base <= 3.0:
                    raise AssertionError(f"R2S2R variant {vname} not visually distinct (mean_l1={mean_l1_vs_base:.3f})")
                if seg_invariance_pct < 100.0:
                    raise AssertionError(f"R2S2R variant {vname} altered geom_id seg ({seg_invariance_pct:.4f}%)")
                if not math.isfinite(depth_invariance_max_m) or depth_invariance_max_m > 1e-4:
                    raise AssertionError(
                        f"R2S2R variant {vname} altered metric depth (max_diff={depth_invariance_max_m:.6f} m)"
                    )
                rand_rgbs.append(vrgb)
                vinfo = {
                    "variant": vname,
                    "reconfigure_ms": round(rec_ms, 2),
                    "pixel_std": round(vstd, 2),
                    "mean_l1_vs_baseline": round(mean_l1_vs_base, 3),
                    "seg_invariance_pct": round(seg_invariance_pct, 5),
                    "depth_max_diff_m": round(depth_invariance_max_m, 7),
                }
                rand_variants.append(vinfo)
                print(
                    f"  {vname:18s}: reconfig={rec_ms:.1f}ms | std={vstd:.2f} | "
                    f"mean_l1={mean_l1_vs_base:.2f} | seg_inv={seg_invariance_pct:.2f}%",
                    flush=True,
                )

            inter_variant_l1 = float(np.mean(np.abs(rand_rgbs[0] - rand_rgbs[1])))
            if inter_variant_l1 <= 3.0:
                raise AssertionError(f"Randomized variants too similar (mean_l1={inter_variant_l1:.3f})")

    oidn_2gpu_pass1["vram"] = vmon_oidn2.report()
    oidn_speedup = oidn_2gpu_pass1["steady_fps"] / max(oidn_1gpu["steady_fps"], 1e-6)
    oidn_eff_pct = 100.0 * oidn_speedup / len(gpu_dual)
    print(
        f"  OIDN 2-GPU (GPUs {gpu_dual}): init={oidn_2gpu_pass1['pool_init_wall_s']:.2f}s | "
        f"pass1={oidn_2gpu_pass1['steady_fps']:.3f} fps | pass2_amortized={oidn_2gpu_amortized['steady_fps']:.3f} fps | "
        f"speedup={oidn_speedup:.2f}x ({oidn_eff_pct:.1f}% eff) | VRAM +{oidn_2gpu_pass1['vram']['per_gpu_delta_mib']} MiB",
        flush=True,
    )

    # 6. High-Resolution Hero Beauty & Pass Visuals (960x540 @ 64 spp OIDN) + MP4 Verification.
    print(f"\n=== [6/10] Rendering Hero PBR Sample ({args.hero_width}x{args.hero_height} @ {args.hero_spp} spp OIDN) & Validating MP4 ===", flush=True)
    hero_cfg = RenderJobConfig(
        width=args.hero_width,
        height=args.hero_height,
        spp=args.hero_spp,
        denoise="oidn",
        output_depth=True,
        output_seg=True,
    )
    with PersistentLambdaRenderPool(traj_json, gpus=gpu_single, config=hero_cfg) as hero_pool:
        hero_res = hero_pool.render_frames(
            [hero_frame],
            return_arrays=True,
            return_depth=True,
            return_seg=True,
        )

    hero_rgb = hero_res["rgb"][hero_frame]
    hero_depth = hero_res["depth"][hero_frame]
    hero_seg = hero_res["seg_geom_id"][hero_frame]

    beauty_dst = args.samples_dir / "g1_lambdarender_beauty.png"
    Image.fromarray(hero_rgb).save(beauty_dst)

    depth_vis = Image.fromarray(colorize_depth_turbo(hero_depth, near_m=0.8, far_m=6.0))
    seg_vis = Image.fromarray(colorize_geom_id_seg(hero_seg))
    beauty_img = Image.fromarray(hero_rgb)

    tile_sz = (480, 270)
    align_f24 = align_results[-1]
    passes_tiles = [
        _label_tile(
            beauty_img,
            "LambdaRender-Ektro PBR Beauty",
            f"{args.hero_width}x{args.hero_height} @ {args.hero_spp} spp + OIDN",
            tile_sz,
        ),
        _label_tile(
            depth_vis,
            "Metric Z-Depth Pass (Float32)",
            f"MAE {align_f24['depth_mae_m'] * 1000.0:.3f} mm vs MusaBatchCamera",
            tile_sz,
        ),
        _label_tile(
            seg_vis,
            "Exact MuJoCo geom_id Seg",
            f"{align_f24['foreground_robot_exact_match_pct']:.2f}% robot / {align_f24['exact_geom_id_match_pct']:.2f}% all",
            tile_sz,
        ),
    ]
    passes_dst = args.samples_dir / "g1_lambdarender_passes.png"
    _make_grid_panel(passes_tiles, cols=3, pad=10).save(passes_dst)

    fast_rgb_path = bundle_dir / "fast_camera" / f"rgb_{hero_frame:04d}.png"
    fast_img = Image.open(fast_rgb_path)
    vs_fast_tiles = [
        _label_tile(
            fast_img,
            "MusaBatchCamera (Fast RL Render)",
            "Zero-EGL Warp MUSA Raycast (same pose)",
            (640, 360),
        ),
        _label_tile(
            beauty_img,
            "LambdaRender-Ektro (Native S5000 PBR)",
            f"2x S5000: {oidn_2gpu_amortized['steady_fps']:.1f} fps OIDN | Zero Blender",
            (640, 360),
        ),
    ]
    vs_fast_dst = args.samples_dir / "g1_lambdarender_vs_fast.png"
    _make_grid_panel(vs_fast_tiles, cols=2, pad=12).save(vs_fast_dst)

    mp4_val = _verify_mp4_video(showcase_mp4, bundle.num_frames, args.width, args.height)
    print("  Showcase MP4 validated:", json.dumps(mp4_val), flush=True)

    # 7. GPU ReLAX & ReLAX+TAA Spatiotemporal Denoising Benchmark (1-GPU vs 2-GPU Contiguous Chunks).
    print(
        f"\n=== [7/10] GPU ReLAX & ReLAX+TAA Benchmark ({args.width}x{args.height}, contiguous chunks, warmup={args.temporal_warmup}) ===",
        flush=True,
    )
    relax_benchmarks: dict[str, Any] = {}
    relax_4spp_2gpu_res: dict[str, Any] | None = None
    relax_taa_4spp_2gpu_res: dict[str, Any] | None = None
    relax_taa_mp4 = args.samples_dir / "g1_relax_taa_showcase.mp4"

    for label, d_mode, d_spp in (
        ("relax_4spp", "relax", 4),
        ("relax_taa_4spp", "relax+taa", 4),
        ("relax_taa_2spp", "relax+taa", 2),
    ):
        tcfg = RenderJobConfig(
            width=args.width,
            height=args.height,
            spp=d_spp,
            denoise=d_mode,
            temporal_warmup=args.temporal_warmup,
            output_depth=True,
            output_seg=True,
        )
        time.sleep(0.35)
        with _MultiGpuVramMonitor(gpu_single) as vmon_t1:
            with PersistentLambdaRenderPool(traj_json, gpus=gpu_single, config=tcfg) as pool_t1:
                res_1g = pool_t1.render_frames(
                    all_frames,
                    out_mp4=args.work_dir / f"bench_{label}_1gpu.mp4",
                    return_arrays=(label in ("relax_4spp", "relax_taa_4spp")),
                )
        res_1g["vram"] = vmon_t1.report()

        mp4_2g_path = relax_taa_mp4 if label == "relax_taa_4spp" else (args.work_dir / f"bench_{label}_2gpu.mp4")
        time.sleep(0.35)
        with _MultiGpuVramMonitor(gpu_dual) as vmon_t2:
            with PersistentLambdaRenderPool(traj_json, gpus=gpu_dual, config=tcfg) as pool_t2:
                res_2g = pool_t2.render_frames(
                    all_frames,
                    out_mp4=mp4_2g_path,
                    return_arrays=True,
                    return_depth=(label == "relax_taa_4spp"),
                    return_seg=(label == "relax_taa_4spp"),
                )
                # Back-to-back amortized warm pass on 2-GPU pool (zero re-init!).
                res_2g_warm = pool_t2.render_frames(
                    all_frames,
                    out_mp4=args.work_dir / f"bench_{label}_2gpu_pass2.mp4",
                )
        res_2g["vram"] = vmon_t2.report()

        rgb_seq_2g = [res_2g["rgb"][f] for f in all_frames]
        smooth_2g = _compute_temporal_smoothness(rgb_seq_2g)
        for idx_f, arr in enumerate(rgb_seq_2g):
            if not np.all(np.isfinite(arr)) or float(arr.std()) <= 10.0:
                raise AssertionError(f"{label} 2-GPU frame {idx_f} invalid/low-contrast (std={arr.std():.2f})")

        # Verify contiguous temporal dispatch with exact expected chunk warmup frames.
        if res_2g["dispatch_mode"] != "contiguous_temporal":
            raise AssertionError(f"Expected contiguous_temporal dispatch for {label}, got {res_2g['dispatch_mode']}")
        active_w = min(len(gpu_dual), len(all_frames))
        c_base, c_rem = divmod(len(all_frames), active_w)
        expected_warmup = 0
        c_off = 0
        for wid in range(active_w):
            c_sz = c_base + (1 if wid < c_rem else 0)
            if c_off > 0 and args.temporal_warmup > 0:
                expected_warmup += min(args.temporal_warmup, c_off)
            c_off += c_sz
        if res_2g["temporal_warmup_frames"] != expected_warmup:
            raise AssertionError(
                f"Expected {expected_warmup} warmup frames on {active_w} active GPUs for {label}, "
                f"got {res_2g['temporal_warmup_frames']}"
            )

        sp_2g = res_2g["steady_fps"] / max(res_1g["steady_fps"], 1e-6)
        eff_2g = 100.0 * sp_2g / len(gpu_dual)
        vs_oidn_2g = res_2g_warm["steady_fps"] / max(oidn_2gpu_amortized["steady_fps"], 1e-6)
        vs_oidn_1g = res_1g["steady_fps"] / max(oidn_1gpu["steady_fps"], 1e-6)

        if label == "relax_4spp":
            relax_4spp_2gpu_res = res_2g
            seam_fr = bundle.num_frames // 2
            seam_diff_1g_vs_2g = float(
                np.mean(np.abs(res_1g["rgb"][seam_fr].astype(np.float32) - res_2g["rgb"][seam_fr].astype(np.float32)))
            )
            smooth_2g["boundary_frame_1gpu_vs_2gpu_l1"] = round(seam_diff_1g_vs_2g, 3)

        if label == "relax_taa_4spp":
            relax_taa_4spp_2gpu_res = res_2g
            # Check seam consistency vs 1-GPU sequential render at chunk boundary frame 24!
            seam_fr = bundle.num_frames // 2
            seam_diff_1g_vs_2g = float(
                np.mean(np.abs(res_1g["rgb"][seam_fr].astype(np.float32) - res_2g["rgb"][seam_fr].astype(np.float32)))
            )
            smooth_2g["boundary_frame_1gpu_vs_2gpu_l1"] = round(seam_diff_1g_vs_2g, 3)

        relax_benchmarks[label] = {
            "1gpu": res_1g,
            "2gpu_pass1": res_2g,
            "2gpu_pass2_amortized": res_2g_warm,
            "2gpu_speedup_vs_1gpu": round(sp_2g, 3),
            "2gpu_scaling_efficiency_pct": round(eff_2g, 2),
            "speedup_vs_oidn_16spp_1gpu": round(vs_oidn_1g, 2),
            "speedup_vs_oidn_16spp_2gpu": round(vs_oidn_2g, 2),
            "temporal_smoothness": smooth_2g,
        }
        print(
            f"  {label:15s}: 1-GPU={res_1g['steady_fps']:6.2f} fps | 2-GPU={res_2g['steady_fps']:6.2f} fps "
            f"(warm {res_2g_warm['steady_fps']:6.2f} fps, {vs_oidn_2g:.2f}x vs 16spp OIDN) | "
            f"interframe_l1={smooth_2g['mean_interframe_l1']:.2f} (seam_ratio={smooth_2g['chunk_boundary_to_mean_ratio']:.2f})",
            flush=True,
        )

    assert relax_4spp_2gpu_res is not None
    assert relax_taa_4spp_2gpu_res is not None
    relax_mp4_val = _verify_mp4_video(relax_taa_mp4, bundle.num_frames, args.width, args.height)
    print("  ReLAX+TAA 4 spp Showcase MP4 validated:", json.dumps(relax_mp4_val), flush=True)

    # Save 3-panel comparison: 16 spp CPU OIDN vs 4 spp GPU ReLAX (sharp) vs 4 spp GPU ReLAX+TAA (ultra-smooth).
    oidn_hero_640 = Image.fromarray(oidn_2gpu_pass1["rgb"][hero_frame])
    relax_only_hero_640 = Image.fromarray(relax_4spp_2gpu_res["rgb"][hero_frame])
    relax_hero_640 = Image.fromarray(relax_taa_4spp_2gpu_res["rgb"][hero_frame])
    oidn_vs_relax_l1 = float(
        np.mean(
            np.abs(
                oidn_2gpu_pass1["rgb"][hero_frame].astype(np.float32)
                - relax_taa_4spp_2gpu_res["rgb"][hero_frame].astype(np.float32)
            )
        )
    )
    relax_vs_oidn_tiles = [
        _label_tile(
            oidn_hero_640,
            "16 spp + CPU OIDN (Baseline)",
            f"2x S5000: {oidn_2gpu_amortized['steady_fps']:.1f} fps",
            (480, 270),
        ),
        _label_tile(
            relax_only_hero_640,
            "4 spp + GPU ReLAX (Zero Ghost)",
            f"2x S5000: {relax_benchmarks['relax_4spp']['2gpu_pass2_amortized']['steady_fps']:.1f} fps ({relax_benchmarks['relax_4spp']['speedup_vs_oidn_16spp_2gpu']:.2f}x)",
            (480, 270),
        ),
        _label_tile(
            relax_hero_640,
            "4 spp + GPU ReLAX+TAA (Smooth)",
            f"2x S5000: {relax_benchmarks['relax_taa_4spp']['2gpu_pass2_amortized']['steady_fps']:.1f} fps ({relax_benchmarks['relax_taa_4spp']['speedup_vs_oidn_16spp_2gpu']:.2f}x)",
            (480, 270),
        ),
    ]
    relax_vs_oidn_dst = args.samples_dir / "g1_relax_taa_vs_oidn.png"
    _make_grid_panel(relax_vs_oidn_tiles, cols=3, pad=10).save(relax_vs_oidn_dst)

    # 8. Multi-View Per-Step BVH Reuse Benchmark (K=3 cameras: main + elevated + front_close).
    print(
        f"\n=== [8/10] Multi-View Per-Step BVH Reuse Benchmark (K=3 views, {bundle.num_frames} frames on 2 GPUs) ===",
        flush=True,
    )
    mv_presets = ("main", "elevated", "front_close")
    mv_cfg = RenderJobConfig(
        width=args.width,
        height=args.height,
        spp=4,
        denoise="relax",
        temporal_warmup=args.temporal_warmup,
        num_views=3,
        view_presets=mv_presets,
        output_depth=True,
        output_seg=True,
    )
    time.sleep(0.35)
    with _MultiGpuVramMonitor(gpu_dual) as vmon_mv:
        with PersistentLambdaRenderPool(traj_json, gpus=gpu_dual, config=mv_cfg) as pool_mv:
            mv_pass1 = pool_mv.render_frames(
                all_frames,
                return_arrays=True,
                return_depth=True,
                return_seg=True,
            )
            mv_pass2 = pool_mv.render_frames(all_frames)
    mv_pass1["vram"] = vmon_mv.report()

    # Apples-to-apples baseline: measure 3 separate single-view passes (no MP4) across
    # the exact same 3 camera presets (main, elevated, front_close) on the same 2 GPUs.
    sep_wall_s = 0.0
    sep_per_view_s: dict[str, float] = {}
    for preset in mv_presets:
        sep_cfg = RenderJobConfig(
            width=args.width,
            height=args.height,
            spp=4,
            denoise="relax",
            temporal_warmup=args.temporal_warmup,
            num_views=1,
            view_presets=(preset,),
            output_depth=True,
            output_seg=True,
        )
        with PersistentLambdaRenderPool(traj_json, gpus=gpu_dual, config=sep_cfg) as pool_sep:
            _ = pool_sep.render_frames(all_frames)
            sep_warm = pool_sep.render_frames(all_frames)
        sep_per_view_s[preset] = sep_warm["render_wall_s"]
        sep_wall_s += sep_warm["render_wall_s"]
    three_separate_passes_wall_s = sep_wall_s
    mv_reuse_speedup = three_separate_passes_wall_s / max(mv_pass2["render_wall_s"], 1e-6)
    print(
        f"  3-View BVH Reuse (2-GPU warm): {mv_pass2['render_wall_s']:.2f}s for {mv_pass2['total_views_rendered']} views "
        f"({mv_pass2['effective_view_fps']:.2f} views/s | bvh_upd={mv_pass2['mean_bvh_update_ms']:.2f}ms vs "
        f"views_render={mv_pass2['mean_views_render_ms']:.2f}ms) | "
        f"vs measured 3x separate ({three_separate_passes_wall_s:.2f}s, {sep_per_view_s}) = {mv_reuse_speedup:.2f}x",
        flush=True,
    )

    # Validate all 3 views are distinct, non-blank, and finite on hero_frame.
    mv_hero_rgbs = [mv_pass1["rgb_views"][v][hero_frame] for v in range(3)]
    for vi, vrgb in enumerate(mv_hero_rgbs):
        if not np.all(np.isfinite(vrgb)) or float(vrgb.std()) <= 10.0:
            raise AssertionError(f"Multi-view camera {vi} blank/invalid on hero_frame (std={vrgb.std():.2f})")
    mv_01_l1 = float(np.mean(np.abs(mv_hero_rgbs[0].astype(np.float32) - mv_hero_rgbs[1].astype(np.float32))))
    mv_02_l1 = float(np.mean(np.abs(mv_hero_rgbs[0].astype(np.float32) - mv_hero_rgbs[2].astype(np.float32))))
    if mv_01_l1 <= 5.0 or mv_02_l1 <= 5.0:
        raise AssertionError(f"Multi-view cameras not visually distinct (l1_01={mv_01_l1:.2f}, l1_02={mv_02_l1:.2f})")

    mv_tiles = [
        _label_tile(Image.fromarray(mv_hero_rgbs[0]), "View 0: Main 3/4 Orbit", "1x BVH refit / step", (480, 270)),
        _label_tile(Image.fromarray(mv_hero_rgbs[1]), "View 1: Elevated Overview", f"2-GPU: {mv_pass2['effective_view_fps']:.1f} views/s", (480, 270)),
        _label_tile(Image.fromarray(mv_hero_rgbs[2]), "View 2: Front Close-Up", f"3 views / {mv_pass2['render_wall_s']:.2f}s (48 steps)", (480, 270)),
    ]
    mv_dst = args.samples_dir / "g1_multiview_3cam.png"
    _make_grid_panel(mv_tiles, cols=3, pad=10).save(mv_dst)

    # 9. Native 3DGS Scene Composition + Bidirectional Ray-Order Depth Occlusion Verification.
    print(
        f"\n=== [9/10] Native 3DGS Scene Composition & Bidirectional Occlusion Check (frame {hero_frame}) ===",
        flush=True,
    )
    lab_ply = args.work_dir / "robotics_lab_scene.ply"
    gs_gen_meta = generate_robotics_lab_3dgs_ply(
        lab_ply,
        bundle.cam_pos[hero_frame],
        bundle.cam_lookat[hero_frame],
    )
    print(
        f"  Generated 3DGS lab PLY: {gs_gen_meta['num_gaussians']} splats "
        f"({gs_gen_meta['num_foreground_occluder_gaussians']} fg occluder, {gs_gen_meta['size_bytes'] / 1024.0:.1f} KiB)",
        flush=True,
    )

    gs_oidn_cfg = RenderJobConfig(
        width=args.width,
        height=args.height,
        spp=args.spp,
        denoise="oidn",
        bg_3dgs=str(lab_ply),
        output_depth=True,
        output_seg=True,
    )
    time.sleep(0.35)
    with _MultiGpuVramMonitor(gpu_single) as vmon_gs:
        with PersistentLambdaRenderPool(traj_json, gpus=gpu_single, config=gs_oidn_cfg) as pool_gs:
            gs_hero_res = pool_gs.render_frames(
                [hero_frame],
                return_arrays=True,
                return_depth=True,
                return_seg=True,
            )
    gs_hero_res["vram"] = vmon_gs.report()

    # Also verify 3DGS + GPU ReLAX+TAA temporal rendering across 16 frames on 2 GPUs!
    gs_relax_cfg = RenderJobConfig(
        width=args.width,
        height=args.height,
        spp=4,
        denoise="relax+taa",
        temporal_warmup=args.temporal_warmup,
        bg_3dgs=str(lab_ply),
        output_depth=True,
        output_seg=True,
    )
    gs_seq_frames = list(range(max(0, hero_frame - 8), min(bundle.num_frames, hero_frame + 8)))
    with PersistentLambdaRenderPool(traj_json, gpus=gpu_dual, config=gs_relax_cfg) as pool_gs_rt:
        gs_relax_res = pool_gs_rt.render_frames(gs_seq_frames, return_arrays=True)

    gs_rgb = gs_hero_res["rgb"][hero_frame]
    gs_depth = gs_hero_res["depth"][hero_frame]
    gs_seg = gs_hero_res["seg_geom_id"][hero_frame]
    base_hero_depth = oidn_2gpu_pass1["depth"][hero_frame]
    base_hero_seg = oidn_2gpu_pass1["seg_geom_id"][hero_frame]

    if not np.all(np.isfinite(gs_rgb)) or float(gs_rgb.std()) <= 12.0:
        raise AssertionError(f"3DGS composite frame invalid/blank (std={gs_rgb.std():.2f})")

    robot_base_mask = base_hero_seg > 0
    robot_visible_in_comp = robot_base_mask & (gs_seg == base_hero_seg)
    fg_3dgs_occluding_robot = robot_base_mask & (gs_seg == SEG_ID_3DGS)
    bg_3dgs_visible = (~robot_base_mask) & (gs_seg == SEG_ID_3DGS)

    robot_base_px = int(np.sum(robot_base_mask))
    robot_vis_px = int(np.sum(robot_visible_in_comp))
    fg_occl_px = int(np.sum(fg_3dgs_occluding_robot))
    bg_3dgs_px = int(np.sum(bg_3dgs_visible))

    robot_unoccluded_pct = 100.0 * robot_vis_px / max(robot_base_px, 1)
    fg_occl_closer_pct = (
        100.0 * float(np.mean(gs_depth[fg_3dgs_occluding_robot] < base_hero_depth[fg_3dgs_occluding_robot]))
        if fg_occl_px > 0
        else 0.0
    )
    robot_depth_mae_m = (
        float(np.mean(np.abs(gs_depth[robot_visible_in_comp] - base_hero_depth[robot_visible_in_comp])))
        if robot_vis_px > 0
        else float("inf")
    )
    median_robot_depth_m = float(np.median(base_hero_depth[robot_base_mask])) if robot_base_px > 0 else 0.0
    bg_behind_robot_px = int(np.sum(bg_3dgs_visible & (gs_depth > median_robot_depth_m)))

    print(
        f"  3DGS Composite: render={gs_hero_res['mean_worker_frame_ms']:.1f}ms | "
        f"robot_unoccluded={robot_vis_px}/{robot_base_px} ({robot_unoccluded_pct:.1f}%, depth_mae={robot_depth_mae_m*1000:.3f}mm) | "
        f"fg_3dgs_occluding_robot={fg_occl_px} px ({fg_occl_closer_pct:.2f}% strictly closer) | "
        f"bg_3dgs={bg_3dgs_px} px ({bg_behind_robot_px} behind robot) | "
        f"3DGS+ReLAX+TAA 2-GPU={gs_relax_res['steady_fps']:.2f} fps",
        flush=True,
    )

    if robot_unoccluded_pct < 50.0:
        raise AssertionError(f"Too much of robot occluded by 3DGS ({robot_unoccluded_pct:.1f}%)")
    if fg_occl_px < 150:
        raise AssertionError(f"Foreground 3DGS did not noticeably occlude robot ({fg_occl_px} px)")
    if fg_occl_closer_pct < 99.0:
        raise AssertionError(f"Foreground 3DGS occluder depth not strictly closer than robot ({fg_occl_closer_pct:.2f}%)")
    if bg_behind_robot_px < 10000:
        raise AssertionError(f"Insufficient background 3DGS pixels behind robot ({bg_behind_robot_px} px)")
    if robot_depth_mae_m > 0.002:
        raise AssertionError(f"Unoccluded robot depth drifted in 3DGS composite (MAE={robot_depth_mae_m:.5f} m)")

    gs_comp_tiles = [
        _label_tile(
            Image.fromarray(gs_rgb),
            "Unitree G1 + Native 3DGS Lab Composite",
            f"{gs_gen_meta['num_gaussians']:,} splats | True Ray-Order Occlusion",
            (480, 270),
        ),
        _label_tile(
            Image.fromarray(colorize_depth_turbo(gs_depth, near_m=0.8, far_m=5.5)),
            "Unified Mesh + 3DGS Metric Z-Depth",
            f"FG bollard < Robot < BG wall ({fg_occl_closer_pct:.1f}% exact)",
            (480, 270),
        ),
        _label_tile(
            Image.fromarray(colorize_geom_id_seg(gs_seg)),
            "Unified MuJoCo geom_id + 3DGS Seg",
            f"Teal=3DGS (-2) | {fg_occl_px} fg-occl px",
            (480, 270),
        ),
    ]
    gs_comp_dst = args.samples_dir / "g1_3dgs_composite.png"
    _make_grid_panel(gs_comp_tiles, cols=3, pad=10).save(gs_comp_dst)

    # 10. Targeted P1 Regression & Optional Ektro Export Checks.
    print("\n=== [10/10] P1 Regression Checks (Range Validation + Duplicate Slot Order) ===", flush=True)
    p1_checks: dict[str, Any] = {}
    with PersistentLambdaRenderPool(
        traj_json,
        gpus=gpu_dual,
        config=RenderJobConfig(width=320, height=180, spp=2, denoise="relax+taa", temporal_warmup=1),
    ) as reg_pool:
        try:
            reg_pool.render_frames([0, bundle.num_frames])
            raise AssertionError("Out-of-range frame index did not raise ValueError")
        except ValueError:
            p1_checks["out_of_range_rejected"] = True

        dup_npz = args.work_dir / "p1_dup_slots.npz"
        dup_mp4 = args.work_dir / "p1_dup_slots.mp4"
        reg_pool.render_frames([0, 4, 0], out_mp4=dup_mp4, out_npz=dup_npz)
        dup_data = np.load(dup_npz)
        assert dup_data["frame_indices"].tolist() == [0, 4, 0], "Duplicate frame_indices order mismatch"
        assert dup_data["depth"].shape[0] == 3, "Duplicate slot depth shape mismatch"
        assert float(np.max(np.abs(dup_data["depth"][0] - dup_data["depth"][2]))) < 1e-5, "Duplicate slot 0 vs 2 depth mismatch"
        assert float(np.mean(np.abs(dup_data["depth"][0] - dup_data["depth"][1]))) > 1e-3, "Frame 0 vs 4 unexpectedly identical"
        p1_checks["duplicate_slot_ordering_ok"] = True

    if args.verify_ektro_export:
        ektro_bundle_dir = (args.work_dir / "g1_bundle_ektro").resolve()
        exp_env = os.environ.copy()
        exp_env["MUSA_VISIBLE_DEVICES"] = str(gpu_single[0])
        exp_env["MUJOCO_GL"] = "disable"
        exp_env["MJLAB_USE_MUSA"] = "1"
        t_ek0 = time.perf_counter()
        subprocess.run(
            [
                args.export_python,
                str(THIS_DIR / "export_trajectory.py"),
                "--backend", "ektro",
                "--task", args.task,
                "--out-dir", str(ektro_bundle_dir),
                "--policy", "gait",
                "--num-frames", "12",
                "--width", str(args.width),
                "--height", str(args.height),
                "--render-fast-camera",
            ],
            env=exp_env,
            check=True,
        )
        ektro_export_s = round(time.perf_counter() - t_ek0, 3)
        ek_manifest = json.loads((ektro_bundle_dir / "trajectory.json").read_text(encoding="utf-8"))
        assert ek_manifest["physics_backend"] == "ektro"
        assert ek_manifest["num_frames"] == 12
        # Render 12 frames from the MuJoCo-Ektro bundle on LambdaRender-Ektro!
        with PersistentLambdaRenderPool(
            ektro_bundle_dir / "trajectory.json",
            gpus=gpu_dual,
            config=RenderJobConfig(width=args.width, height=args.height, spp=4, denoise="relax+taa", temporal_warmup=2),
        ) as ek_pool:
            ek_r = ek_pool.render_frames(list(range(12)), return_arrays=True, return_depth=True, return_seg=True)
        ek_align = _evaluate_alignment(
            TrajectoryBundle(ektro_bundle_dir / "trajectory.json"),
            0,
            ek_r["depth"][0],
            ek_r["seg_geom_id"][0],
        )
        assert ek_align["foreground_robot_exact_match_pct"] >= 99.9
        p1_checks["ektro_end_to_end"] = {
            "export_wall_s": ektro_export_s,
            "render_steady_fps": ek_r["steady_fps"],
            "frame0_robot_seg_match_pct": ek_align["foreground_robot_exact_match_pct"],
            "frame0_depth_mae_m": ek_align["depth_mae_m"],
        }
        print("  MuJoCo-Ektro -> LambdaRender-Ektro E2E verified:", json.dumps(p1_checks["ektro_end_to_end"]), flush=True)
    print("  P1 regression checks PASSED:", json.dumps(p1_checks), flush=True)

    # Load cycles_musa reference metrics if present for apples-to-apples comparison.
    cycles_ref = None
    cycles_metrics_path = THIS_DIR / "samples" / "replicator_metrics.json"
    if cycles_metrics_path.is_file():
        cm = json.loads(cycles_metrics_path.read_text(encoding="utf-8"))
        cycles_ref = {
            "cycles_musa_1gpu_n1_steady_fps": cm["throughput_benchmarks"]["gpu_single_n1"]["steady_fps"],
            "cycles_musa_1gpu_n4_steady_fps": cm["throughput_benchmarks"]["gpu_multiprocess_n4"]["aggregate_steady_fps"],
            "lambdarender_1gpu_oidn_vs_cycles_n1_speedup": round(
                oidn_1gpu["steady_fps"] / cm["throughput_benchmarks"]["gpu_single_n1"]["steady_fps"], 2
            ),
            "lambdarender_2gpu_oidn_vs_cycles_n1_speedup": round(
                oidn_2gpu_amortized["steady_fps"] / cm["throughput_benchmarks"]["gpu_single_n1"]["steady_fps"], 2
            ),
            "lambdarender_2gpu_oidn_vs_cycles_n4_speedup": round(
                oidn_2gpu_amortized["steady_fps"] / cm["throughput_benchmarks"]["gpu_multiprocess_n4"]["aggregate_steady_fps"], 2
            ),
        }

    def _strip_paths(rec: dict[str, Any]) -> dict[str, Any]:
        out = {
            "num_gpus": rec["num_gpus"],
            "num_frames": rec["num_frames"],
            "width": rec["width"],
            "height": rec["height"],
            "spp": rec["spp"],
            "denoise": rec["denoise"],
            "pool_init_wall_s": rec["pool_init_wall_s"],
            "render_wall_s": rec["render_wall_s"],
            "steady_fps": rec["steady_fps"],
            "mean_worker_frame_ms": rec["mean_worker_frame_ms"],
            "p50_worker_frame_ms": rec["p50_worker_frame_ms"],
        }
        if rec.get("dispatch_mode"):
            out["dispatch_mode"] = rec["dispatch_mode"]
        if rec.get("temporal_warmup_frames"):
            out["temporal_warmup_frames"] = rec["temporal_warmup_frames"]
        if rec.get("num_views", 1) > 1:
            out["num_views"] = rec["num_views"]
            out["total_views_rendered"] = rec["total_views_rendered"]
            out["effective_view_fps"] = rec["effective_view_fps"]
            out["mean_bvh_update_ms"] = rec["mean_bvh_update_ms"]
            out["mean_views_render_ms"] = rec["mean_views_render_ms"]
        if rec.get("mp4"):
            out["mp4_pipe_encode_overhead_s"] = rec["mp4"]["pipe_encode_overhead_s"]
            out["mp4_size_mb"] = rec["mp4"]["size_mb"]
        if rec.get("vram"):
            out["peak_vram_delta_mib_per_gpu"] = list(rec["vram"]["per_gpu_delta_mib"].values())
            out["max_gpu_vram_delta_mib"] = rec["vram"]["max_gpu_delta_mib"]
        return out

    relax_report: dict[str, Any] = {}
    for label, entry in relax_benchmarks.items():
        relax_report[label] = {
            "1gpu": _strip_paths(entry["1gpu"]),
            "2gpu_pass1": _strip_paths(entry["2gpu_pass1"]),
            "2gpu_pass2_amortized": _strip_paths(entry["2gpu_pass2_amortized"]),
            "2gpu_speedup_vs_1gpu": entry["2gpu_speedup_vs_1gpu"],
            "2gpu_scaling_efficiency_pct": entry["2gpu_scaling_efficiency_pct"],
            "speedup_vs_oidn_16spp_1gpu": entry["speedup_vs_oidn_16spp_1gpu"],
            "speedup_vs_oidn_16spp_2gpu": entry["speedup_vs_oidn_16spp_2gpu"],
            "temporal_smoothness": entry["temporal_smoothness"],
        }

    report = {
        "pipeline": "s5000-sim-lab + LambdaRender-Ektro (Native Multi-GPU Persistent R2S2R PBR + GPU ReLAX/TAA + Multi-View + 3DGS on MTT S5000)",
        "hardware": "2x Moore Threads MTT S5000 (mp_31, 80 GiB each, MUSA 5.2.0)",
        "runtime": "mt-lambdarender-ektro 1.0.0 + ektro-lang 1.0.0 + OIDN 2.5.0 (zero Blender, zero Docker, zero temp PNGs)",
        "task": args.task,
        "trajectory": {
            "num_frames": bundle.num_frames,
            "fps": bundle.fps,
            "num_geoms": int(bundle.manifest["num_geoms"]),
            "num_meshes": int(bundle.manifest["num_meshes"]),
            "policy_mode": bundle.manifest["policy_mode"],
            "hero_frame": hero_frame,
        },
        "benchmarks_640x360_16spp": {
            "raw_1gpu": _strip_paths(raw_1gpu),
            "raw_2gpu": _strip_paths(raw_2gpu),
            "raw_2gpu_scaling": {
                "speedup_vs_1gpu": round(raw_speedup, 3),
                "scaling_efficiency_pct": round(raw_eff_pct, 2),
            },
            "oidn_1gpu": _strip_paths(oidn_1gpu),
            "oidn_2gpu_pass1": _strip_paths(oidn_2gpu_pass1),
            "oidn_2gpu_pass2_amortized": _strip_paths(oidn_2gpu_amortized),
            "oidn_2gpu_scaling": {
                "pass1_speedup_vs_1gpu": round(oidn_speedup, 3),
                "pass1_scaling_efficiency_pct": round(oidn_eff_pct, 2),
                "pass2_amortized_speedup_vs_1gpu": round(
                    oidn_2gpu_amortized["steady_fps"] / max(oidn_1gpu["steady_fps"], 1e-6), 3
                ),
                "pass2_amortized_scaling_efficiency_pct": round(
                    100.0 * (oidn_2gpu_amortized["steady_fps"] / max(oidn_1gpu["steady_fps"], 1e-6)) / len(gpu_dual),
                    2,
                ),
                "pass2_reinit_s": 0.0,
            },
            "hero_960x540_64spp_oidn": {
                "render_ms": hero_res["mean_worker_frame_ms"],
                "pool_init_wall_s": hero_res["pool_init_wall_s"],
            },
        },
        "benchmarks_640x360_gpu_relax_taa": relax_report,
        "relax_taa_4spp_vs_oidn_16spp_hero_l1": round(oidn_vs_relax_l1, 3),
        "multiview_bvh_reuse_3cam": {
            "view_presets": list(mv_presets),
            "pass1_2gpu": _strip_paths(mv_pass1),
            "pass2_warm_2gpu": _strip_paths(mv_pass2),
            "baseline_3x_separate_single_view_wall_s": round(three_separate_passes_wall_s, 4),
            "speedup_vs_3x_separate_passes": round(mv_reuse_speedup, 3),
            "bvh_refits_saved": int(bundle.num_frames * 2),
            "inter_view_mean_l1_0_vs_1": round(mv_01_l1, 3),
            "inter_view_mean_l1_0_vs_2": round(mv_02_l1, 3),
        },
        "native_3dgs_composite": {
            "num_gaussians": gs_gen_meta["num_gaussians"],
            "num_foreground_occluder_gaussians": gs_gen_meta["num_foreground_occluder_gaussians"],
            "oidn_16spp_frame_ms": gs_hero_res["mean_worker_frame_ms"],
            "oidn_16spp_vram_delta_mib": gs_hero_res["vram"]["max_gpu_delta_mib"],
            "relax_taa_4spp_2gpu_steady_fps": gs_relax_res["steady_fps"],
            "robot_base_px": robot_base_px,
            "robot_unoccluded_px": robot_vis_px,
            "robot_unoccluded_pct": round(robot_unoccluded_pct, 2),
            "robot_unoccluded_depth_mae_m": round(robot_depth_mae_m, 6),
            "fg_3dgs_occluding_robot_px": fg_occl_px,
            "fg_3dgs_strictly_closer_pct": round(fg_occl_closer_pct, 3),
            "bg_3dgs_visible_px": bg_3dgs_px,
            "bg_3dgs_behind_robot_px": bg_behind_robot_px,
        },
        "comparison_vs_cycles_musa": cycles_ref,
        "pixel_alignment_vs_musa_batch_camera": align_results,
        "r2s2r_domain_randomization": {
            "variants": rand_variants,
            "inter_variant_mean_l1": round(inter_variant_l1, 3),
        },
        "showcase_mp4_validation": mp4_val,
        "relax_taa_mp4_validation": relax_mp4_val,
        "p1_regression_checks": p1_checks,
        "samples": {
            "beauty_png": beauty_dst.name,
            "passes_png": passes_dst.name,
            "vs_fast_png": vs_fast_dst.name,
            "showcase_mp4": showcase_mp4.name,
            "relax_taa_vs_oidn_png": relax_vs_oidn_dst.name,
            "relax_taa_showcase_mp4": relax_taa_mp4.name,
            "multiview_3cam_png": mv_dst.name,
            "3dgs_composite_png": gs_comp_dst.name,
        },
    }

    args.benchmark_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[verify_lambdarender_s5000] ALL CHECKS PASSED -> {args.benchmark_json}", flush=True)


if __name__ == "__main__":
    main()
