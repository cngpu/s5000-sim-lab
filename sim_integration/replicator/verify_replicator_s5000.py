#!/usr/bin/env python3
"""End-to-end S5000 Replicator verification, parity, multi-process benchmark & showcase generator.

Runs:
  1. Real ``mjlab`` / ``mujoco_warp`` GPU rollout export (default: Unitree G1 35 meshes)
     plus pixel-aligned ``MusaBatchCamera`` fast RL view capture.
  2. 1-frame GPU vs CPU Cycles numerical & visual parity check (``CYCLES_MUSA_SHIM_SYNC=1``):
     raw RGB PSNR/MAE, OIDN-denoised RGB PSNR/MAE, 32-bit ``IndexOB`` exact pixel match %,
     and metric Depth MAE.
  3. Photorealistic PBR rendering benchmarks on 1x MTT S5000 GPU:
     - Single-process (``N=1``) steady FPS & peak VRAM delta
     - Multi-process sharded rendering (``N=2`` and ``N=4`` workers on 1 GPU) measuring
       aggregate steady overlap FPS, aggregate E2E FPS, and peak VRAM delta via ``mthreads-gmi``
     - High-sample hero frame (``960x540``, ``64 spp``) for publication-grade beauty & pass visuals.
  4. H.264 (``yuv420p``) showcase MP4 assembly, side-by-side comparison PNGs
     (``MusaBatchCamera`` fast RL vs ``cycles_musa`` PBR + Depth + ``IndexOB``), automated
     sanity assertions (non-blank, temporal motion, finite values, parity), and clean
     ``replicator_metrics.json`` (zero hardcoded private IPs or host paths).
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
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


THIS_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# GPU VRAM sampler (reads only the selected MUSA_VISIBLE_DEVICES GPU)
# ---------------------------------------------------------------------------

def _query_gpu_vram_mib(gpu_id: int) -> int | None:
    try:
        out = subprocess.check_output(["mthreads-gmi"], text=True, stderr=subprocess.DEVNULL, timeout=5)
    except Exception:
        return None
    # Match rows like: "4    MTT S5000            |00000000:aa:00.0    |0%    1234MiB(81920MiB)"
    pattern = re.compile(rf"^\s*{gpu_id}\s+MTT\b.*?\|\s*\d+%\s+(\d+)MiB\(", re.MULTILINE)
    m = pattern.search(out)
    return int(m.group(1)) if m else None


class _VramMonitor:
    def __init__(self, gpu_id: int, interval_s: float = 0.25):
        self.gpu_id = gpu_id
        self.interval_s = interval_s
        self.baseline_mib = _query_gpu_vram_mib(gpu_id) or 0
        self.peak_mib = self.baseline_mib
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            val = _query_gpu_vram_mib(self.gpu_id)
            if val is not None and val > self.peak_mib:
                self.peak_mib = val
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "_VramMonitor":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    @property
    def peak_delta_mib(self) -> int:
        return max(0, self.peak_mib - self.baseline_mib)


# ---------------------------------------------------------------------------
# Subprocess helpers for Blender Cycles MUSA
# ---------------------------------------------------------------------------

def _blender_cmd(
    cycles_musa_dir: Path,
    blender_bin: Path,
    blender_deps: str,
    gpu_id: int,
    device: str,
    shim_sync: bool,
    script_args: list[str],
) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    env["BLENDER_BIN"] = str(blender_bin)
    env["MUSA_VISIBLE_DEVICES"] = str(gpu_id)
    env["MTHREADS_VISIBLE_DEVICES"] = str(gpu_id)
    if blender_deps:
        env["CYCLES_MUSA_BLENDER_DEPS"] = blender_deps
    if shim_sync:
        env["CYCLES_MUSA_SHIM_SYNC"] = "1"
    else:
        env.pop("CYCLES_MUSA_SHIM_SYNC", None)

    if device == "GPU":
        runner = cycles_musa_dir / "scripts" / "run_blender_musa.sh"
        cmd = [
            "bash",
            str(runner),
            "-b",
            "--python",
            str(THIS_DIR / "render_cycles_musa.py"),
            "--",
            *script_args,
        ]
    else:
        if blender_deps:
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{blender_deps}:{prev_ld}" if prev_ld else blender_deps
        cmd = [
            str(blender_bin),
            "-b",
            "--python",
            str(THIS_DIR / "render_cycles_musa.py"),
            "--",
            *script_args,
        ]
    return cmd, env


def _run_blender_single(
    cycles_musa_dir: Path,
    blender_bin: Path,
    blender_deps: str,
    gpu_id: int,
    device: str,
    shim_sync: bool,
    script_args: list[str],
) -> dict[str, Any]:
    cmd, env = _blender_cmd(cycles_musa_dir, blender_bin, blender_deps, gpu_id, device, shim_sync, script_args)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender {device} render failed (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("TIMING_SUMMARY "):
            return json.loads(line[len("TIMING_SUMMARY ") :])
    raise RuntimeError(f"TIMING_SUMMARY not found in Blender output:\n{proc.stdout[-1500:]}")


def _run_blender_multiprocess(
    cycles_musa_dir: Path,
    blender_bin: Path,
    blender_deps: str,
    gpu_id: int,
    trajectory_json: Path,
    out_dir: Path,
    total_frames: int,
    num_workers: int,
    threads_per_worker: int,
    width: int,
    height: int,
    samples: int,
    denoise: int,
    indexob: int,
    depth: int,
    save_pass_vis: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Interleave or contiguous shard across workers.
    base = total_frames // num_workers
    rem = total_frames % num_workers
    ranges: list[tuple[int, int]] = []
    cur = 0
    for w in range(num_workers):
        cnt = base + (1 if w < rem else 0)
        ranges.append((cur, cur + cnt))
        cur += cnt

    procs: list[tuple[int, subprocess.Popen, Path]] = []
    t_wall0 = time.monotonic()
    with _VramMonitor(gpu_id) as vmon:
        for w, (f0, f1) in enumerate(ranges):
            if f0 >= f1:
                continue
            tjson = out_dir / f"timings_w{w}.json"
            sargs = [
                "--trajectory", str(trajectory_json),
                "--out-dir", str(out_dir),
                "--device", "GPU",
                "--threads", str(threads_per_worker),
                "--width", str(width),
                "--height", str(height),
                "--samples", str(samples),
                "--seed", "0",
                "--denoise", str(denoise),
                "--indexob", str(indexob),
                "--depth", str(depth),
                "--save-pass-vis", str(save_pass_vis),
                "--frame-start", str(f0),
                "--frame-end", str(f1),
                "--timings-json", str(tjson),
            ]
            cmd, env = _blender_cmd(cycles_musa_dir, blender_bin, blender_deps, gpu_id, "GPU", False, sargs)
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            procs.append((w, p, tjson))

        worker_summaries: list[dict[str, Any]] = []
        try:
            for w, p, tjson in procs:
                stdout, stderr = p.communicate()
                if p.returncode != 0:
                    raise RuntimeError(
                        f"Worker {w} failed (rc={p.returncode}):\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
                    )
                worker_summaries.append(json.loads(tjson.read_text(encoding="utf-8")))
        finally:
            for _, p, _ in procs:
                if p.poll() is None:
                    p.terminate()
            for _, p, _ in procs:
                if p.poll() is None:
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
    wall_s = time.monotonic() - t_wall0

    # Compute aggregate E2E FPS and steady-window overlap FPS.
    agg_e2e_fps = total_frames / max(wall_s, 1e-6)
    steady_frames = sum(max(len(s["frames"]) - 1, 1) for s in worker_summaries)
    t_st0 = max(s["steady_start_ts"] for s in worker_summaries if s.get("steady_start_ts") is not None)
    t_st1 = min(s["steady_end_ts"] for s in worker_summaries if s.get("steady_end_ts") is not None)
    if t_st1 > t_st0 and len(worker_summaries) > 1:
        # Sum individual worker steady throughput during concurrent overlap window.
        agg_steady_fps = sum(s["steady_fps"] for s in worker_summaries)
        overlap_wall_s = max(s["steady_end_ts"] for s in worker_summaries) - min(
            s["steady_start_ts"] for s in worker_summaries
        )
        agg_steady_wall_fps = steady_frames / max(overlap_wall_s, 1e-6)
    else:
        agg_steady_fps = sum(s["steady_fps"] for s in worker_summaries)
        agg_steady_wall_fps = agg_steady_fps

    return {
        "workers": num_workers,
        "threads_per_worker": threads_per_worker,
        "total_frames": total_frames,
        "wall_s": round(wall_s, 3),
        "aggregate_e2e_fps": round(agg_e2e_fps, 3),
        "aggregate_steady_fps": round(agg_steady_wall_fps, 3),
        "sum_worker_steady_fps": round(agg_steady_fps, 3),
        "peak_vram_mib": vmon.peak_mib,
        "peak_vram_delta_mib": vmon.peak_delta_mib,
        "worker_steady_mean_ms": [s["steady_mean_ms"] for s in worker_summaries],
    }


# ---------------------------------------------------------------------------
# Parity metric evaluation (uses Blender to read 32-bit EXRs accurately)
# ---------------------------------------------------------------------------

def _compute_parity_via_blender(
    blender_bin: Path,
    blender_deps: str,
    cpu_raw: Path,
    gpu_raw: Path,
    cpu_den: Path,
    gpu_den: Path,
    cpu_idx: Path,
    gpu_idx: Path,
    cpu_depth: Path,
    gpu_depth: Path,
) -> dict[str, Any]:
    py_snippet = r"""
import json, math, sys
import bpy, numpy as np

def load_img(p, ch_out):
    im = bpy.data.images.load(p, check_existing=False)
    w, h = im.size
    c = im.channels
    buf = np.empty(w * h * c, dtype=np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    return buf.reshape(h, w, c)[:, :, :ch_out]

def rgb_metrics(a, b):
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    diff = np.abs(a - b)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.99 if mse == 0.0 else 10.0 * math.log10(1.0 / mse)
    return {"psnr_db": round(psnr, 3), "mae": round(float(diff.mean()), 6), "max_diff": round(float(diff.max()), 6)}

args = sys.argv[sys.argv.index("--") + 1:]
cr, gr, cd, gd, ci, gi, cz, gz = args[:8]
out = {
    "raw_rgb": rgb_metrics(load_img(cr, 3), load_img(gr, 3)),
    "denoised_rgb": rgb_metrics(load_img(cd, 3), load_img(gd, 3)),
}
ci_a = np.rint(load_img(ci, 1)[:, :, 0]).astype(np.int32)
gi_a = np.rint(load_img(gi, 1)[:, :, 0]).astype(np.int32)
exact = int(np.sum(ci_a == gi_a))
total = int(ci_a.size)
out["indexob"] = {
    "exact_match_px": exact,
    "total_px": total,
    "exact_match_pct": round(100.0 * exact / total, 6),
    "unique_ids_gpu": int(len(np.unique(gi_a))),
}
cz_a = load_img(cz, 1)[:, :, 0]
gz_a = load_img(gz, 1)[:, :, 0]
valid = np.isfinite(cz_a) & np.isfinite(gz_a) & (cz_a < 50.0) & (gz_a < 50.0)
if np.any(valid):
    zdiff = np.abs(cz_a[valid] - gz_a[valid])
    out["depth"] = {
        "valid_px": int(np.sum(valid)),
        "mae_m": round(float(zdiff.mean()), 6),
        "p99_err_m": round(float(np.percentile(zdiff, 99.0)), 6),
    }
print("PARITY_JSON " + json.dumps(out), flush=True)
"""
    env = os.environ.copy()
    if blender_deps:
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{blender_deps}:{prev}" if prev else blender_deps
    cmd = [
        str(blender_bin),
        "-b",
        "--python-expr",
        py_snippet,
        "--",
        str(cpu_raw),
        str(gpu_raw),
        str(cpu_den),
        str(gpu_den),
        str(cpu_idx),
        str(gpu_idx),
        str(cpu_depth),
        str(gpu_depth),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Parity comparison failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("PARITY_JSON "):
            return json.loads(line[len("PARITY_JSON ") :])
    raise RuntimeError(f"PARITY_JSON not found:\n{proc.stdout[-1500:]}")


# ---------------------------------------------------------------------------
# Visual panel & H.264 MP4 assembly helpers
# ---------------------------------------------------------------------------

def _load_font(size: int = 16):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(cand).exists():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def _label_tile(img: Image.Image, title: str, subtitle: str = "", target_size: tuple[int, int] | None = None) -> Image.Image:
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


def _find_ffmpeg() -> str:
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("Neither system ffmpeg nor imageio_ffmpeg found") from exc


def _encode_h264_mp4(frame_paths: list[Path], out_mp4: Path, fps: float = 24.0) -> dict[str, Any]:
    ffmpeg = _find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Use concat list for exact frame ordering.
    list_file = out_mp4.with_suffix(".frames.txt")
    dur = 1.0 / max(fps, 1.0)
    lines = []
    for p in frame_paths:
        lines.append(f"file '{p.resolve()}'\n")
        lines.append(f"duration {dur:.6f}\n")
    lines.append(f"file '{frame_paths[-1].resolve()}'\n")
    list_file.write_text("".join(lines), encoding="utf-8")
    try:
        cmd = [
            ffmpeg,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            "-vsync", "vfr",
            "-r", str(int(round(fps))),
            "-frames:v", str(len(frame_paths)),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "20",
            "-preset", "medium",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{proc.stderr[-1500:]}")
    finally:
        if list_file.exists():
            list_file.unlink()
    return {
        "file": out_mp4.name,
        "frames": len(frame_paths),
        "fps": fps,
        "size_bytes": out_mp4.stat().st_size,
        "size_mb": round(out_mp4.stat().st_size / (1024.0 * 1024.0), 3),
    }


def _validate_rendered_sequence(frame_paths: list[Path]) -> dict[str, Any]:
    stds = []
    means = []
    diffs = []
    prev = None
    for p in frame_paths:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise AssertionError(f"Non-finite pixels in {p}")
        stds.append(float(arr.std()))
        means.append(float(arr.mean()))
        if prev is not None:
            diffs.append(float(np.mean(np.abs(arr - prev))))
        prev = arr
    min_std = min(stds)
    mean_diff = float(np.mean(diffs)) if diffs else 0.0
    if min_std < 8.0:
        raise AssertionError(f"Blank or near-constant frame detected (min_std={min_std:.2f})")
    if len(frame_paths) > 1 and mean_diff < 0.35:
        raise AssertionError(f"Insufficient inter-frame motion detected (mean_l1_diff={mean_diff:.3f})")
    return {
        "num_frames": len(frame_paths),
        "min_pixel_std": round(min_std, 2),
        "mean_pixel_luma": round(float(np.mean(means)), 2),
        "mean_interframe_l1": round(mean_diff, 3),
        "max_interframe_l1": round(float(max(diffs)) if diffs else 0.0, 3),
    }


# ---------------------------------------------------------------------------
# Main end-to-end verification pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True, help="Scratch directory for intermediate bundles/renders")
    ap.add_argument("--samples-dir", type=Path, required=True, help="Output directory for verified samples & metrics JSON")
    ap.add_argument("--cycles-musa-dir", type=Path, required=True, help="Path to built cycles_musa repo")
    ap.add_argument("--blender-bin", type=Path, required=True, help="Path to official Blender binary")
    ap.add_argument("--blender-deps", default="", help="Optional CYCLES_MUSA_BLENDER_DEPS lib path")
    ap.add_argument("--task", default="Mjlab-Velocity-Flat-Unitree-G1")
    ap.add_argument("--gpu", type=int, default=4, help="Physical MTT S5000 GPU index")
    ap.add_argument("--num-frames", type=int, default=48)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--samples", type=int, default=16, help="Samples per pixel for showcase video & throughput bench")
    ap.add_argument("--hero-width", type=int, default=960)
    ap.add_argument("--hero-height", type=int, default=540)
    ap.add_argument("--hero-samples", type=int, default=64)
    ap.add_argument("--parity-samples", type=int, default=16)
    ap.add_argument("--cpu-threads", type=int, default=16)
    ap.add_argument("--single-gpu-threads", type=int, default=8)
    ap.add_argument("--mp-threads", type=int, default=6)
    ap.add_argument("--prefix", default="g1", help="Sample filename prefix (e.g. g1 or go1)")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export real mjlab GPU rollout + MusaBatchCamera fast RL renders.
    print("\n=== [1/5] Exporting Real mjlab GPU Rollout + MusaBatchCamera Reference ===", flush=True)
    bundle_dir = args.work_dir / f"{args.prefix}_bundle"
    exp_env = os.environ.copy()
    exp_env["MUSA_VISIBLE_DEVICES"] = str(args.gpu)
    exp_env["MUJOCO_GL"] = "disable"
    exp_env["MJLAB_USE_MUSA"] = "1"
    exp_cmd = [
        sys.executable,
        str(THIS_DIR / "export_trajectory.py"),
        "--task", args.task,
        "--out-dir", str(bundle_dir),
        "--policy", "gait",
        "--num-frames", str(args.num_frames),
        "--width", str(args.width),
        "--height", str(args.height),
        "--render-fast-camera",
    ]
    subprocess.run(exp_cmd, env=exp_env, check=True)
    traj_json = bundle_dir / "trajectory.json"
    traj_meta = json.loads(traj_json.read_text(encoding="utf-8"))

    # Pick hero frame right in the lively middle of the trajectory.
    hero_frame = min(args.num_frames - 1, max(0, args.num_frames // 3))

    # 2. 1-Frame GPU vs CPU Cycles Numerical & Visual Parity Check (SHIM_SYNC=1).
    print(f"\n=== [2/5] 1-Frame GPU vs CPU Cycles Parity Check (frame={hero_frame}, {args.parity_samples} spp, SHIM_SYNC=1) ===", flush=True)
    parity_dir = args.work_dir / "parity"
    parity_runs = {}
    for dev, den in (("CPU", 0), ("GPU", 0), ("CPU", 1), ("GPU", 1)):
        tag = f"{dev.lower()}_{'den' if den else 'raw'}"
        odir = parity_dir / tag
        sargs = [
            "--trajectory", str(traj_json),
            "--out-dir", str(odir),
            "--device", dev,
            "--threads", str(args.cpu_threads if dev == "CPU" else args.single_gpu_threads),
            "--width", str(args.width),
            "--height", str(args.height),
            "--samples", str(args.parity_samples),
            "--seed", "0",
            "--denoise", str(den),
            "--indexob", "1" if den == 1 else "0",
            "--depth", "1" if den == 1 else "0",
            "--save-pass-vis", "0",
            "--frames", str(hero_frame),
        ]
        parity_runs[tag] = _run_blender_single(
            args.cycles_musa_dir,
            args.blender_bin,
            args.blender_deps,
            args.gpu,
            dev,
            shim_sync=(dev == "GPU"),
            script_args=sargs,
        )
        print(f"  parity {tag:8s}: {parity_runs[tag]['warmup_ms']:.1f} ms", flush=True)

    parity_metrics = _compute_parity_via_blender(
        args.blender_bin,
        args.blender_deps,
        parity_dir / "cpu_raw" / "rgb" / f"frame_{hero_frame:04d}.png",
        parity_dir / "gpu_raw" / "rgb" / f"frame_{hero_frame:04d}.png",
        parity_dir / "cpu_den" / "rgb" / f"frame_{hero_frame:04d}.png",
        parity_dir / "gpu_den" / "rgb" / f"frame_{hero_frame:04d}.png",
        parity_dir / "cpu_den" / "indexob" / f"index_{hero_frame:04d}.exr",
        parity_dir / "gpu_den" / "indexob" / f"index_{hero_frame:04d}.exr",
        parity_dir / "cpu_den" / "depth" / f"depth_{hero_frame:04d}.exr",
        parity_dir / "gpu_den" / "depth" / f"depth_{hero_frame:04d}.exr",
    )
    print("  Parity result:", json.dumps(parity_metrics), flush=True)
    if parity_metrics["denoised_rgb"]["psnr_db"] < 38.0:
        raise AssertionError(f"Denoised PSNR too low: {parity_metrics}")
    if parity_metrics["indexob"]["exact_match_pct"] < 99.9:
        raise AssertionError(f"IndexOB exact match too low: {parity_metrics}")

    # 3. Throughput Benchmarks: CPU 16T steady vs GPU N=1 vs GPU N=2 vs GPU N=4 (full showcase render!).
    print(f"\n=== [3/5] Throughput & Multi-Process Scaling Benchmarks ({args.width}x{args.height}, {args.samples} spp, OIDN+IndexOB+Depth) ===", flush=True)
    bench_frames = min(12, args.num_frames)
    # 3a. CPU 16T reference (6 steady frames)
    cpu_bench_frames = min(6, args.num_frames)
    cpu_bench = _run_blender_single(
        args.cycles_musa_dir,
        args.blender_bin,
        args.blender_deps,
        args.gpu,
        "CPU",
        shim_sync=False,
        script_args=[
            "--trajectory", str(traj_json),
            "--out-dir", str(args.work_dir / "bench_cpu16"),
            "--device", "CPU",
            "--threads", str(args.cpu_threads),
            "--width", str(args.width),
            "--height", str(args.height),
            "--samples", str(args.samples),
            "--seed", "0",
            "--denoise", "1",
            "--indexob", "1",
            "--depth", "1",
            "--save-pass-vis", "0",
            "--frame-start", "0",
            "--frame-end", str(cpu_bench_frames),
        ],
    )
    print(f"  CPU ({args.cpu_threads}T)        : {cpu_bench['steady_fps']:.3f} fps ({cpu_bench['steady_mean_ms']:.1f} ms/frame)", flush=True)

    # 3b. Single-process GPU (N=1)
    with _VramMonitor(args.gpu) as vmon_n1:
        gpu_n1 = _run_blender_single(
            args.cycles_musa_dir,
            args.blender_bin,
            args.blender_deps,
            args.gpu,
            "GPU",
            shim_sync=False,
            script_args=[
                "--trajectory", str(traj_json),
                "--out-dir", str(args.work_dir / "bench_gpu_n1"),
                "--device", "GPU",
                "--threads", str(args.single_gpu_threads),
                "--width", str(args.width),
                "--height", str(args.height),
                "--samples", str(args.samples),
                "--seed", "0",
                "--denoise", "1",
                "--indexob", "1",
                "--depth", "1",
                "--save-pass-vis", "0",
                "--frame-start", "0",
                "--frame-end", str(bench_frames),
            ],
        )
    gpu_n1["peak_vram_mib"] = vmon_n1.peak_mib
    gpu_n1["peak_vram_delta_mib"] = vmon_n1.peak_delta_mib
    print(
        f"  GPU N=1 ({args.single_gpu_threads}T)     : {gpu_n1['steady_fps']:.3f} fps ({gpu_n1['steady_mean_ms']:.1f} ms/frame) | VRAM +{gpu_n1['peak_vram_delta_mib']} MiB",
        flush=True,
    )

    # 3c. Multi-process GPU N=2
    gpu_n2 = _run_blender_multiprocess(
        args.cycles_musa_dir,
        args.blender_bin,
        args.blender_deps,
        args.gpu,
        traj_json,
        args.work_dir / "bench_gpu_n2",
        total_frames=min(24, args.num_frames),
        num_workers=2,
        threads_per_worker=args.mp_threads,
        width=args.width,
        height=args.height,
        samples=args.samples,
        denoise=1,
        indexob=1,
        depth=1,
        save_pass_vis=0,
    )
    print(
        f"  GPU N=2 (2x{args.mp_threads}T)   : steady={gpu_n2['aggregate_steady_fps']:.3f} fps, E2E={gpu_n2['aggregate_e2e_fps']:.3f} fps | VRAM +{gpu_n2['peak_vram_delta_mib']} MiB",
        flush=True,
    )

    # 3d. Multi-process GPU N=4 rendering ALL showcase frames (apples-to-apples with N=1/N=2)!
    showcase_render_dir = args.work_dir / "showcase_gpu_n4"
    gpu_n4 = _run_blender_multiprocess(
        args.cycles_musa_dir,
        args.blender_bin,
        args.blender_deps,
        args.gpu,
        traj_json,
        showcase_render_dir,
        total_frames=args.num_frames,
        num_workers=4,
        threads_per_worker=args.mp_threads,
        width=args.width,
        height=args.height,
        samples=args.samples,
        denoise=1,
        indexob=1,
        depth=1,
        save_pass_vis=0,
    )
    print(
        f"  GPU N=4 (4x{args.mp_threads}T)   : steady={gpu_n4['aggregate_steady_fps']:.3f} fps, E2E={gpu_n4['aggregate_e2e_fps']:.3f} fps | VRAM +{gpu_n4['peak_vram_delta_mib']} MiB",
        flush=True,
    )

    # 4. High-Resolution Hero Beauty & Pass Render (960x540 @ 64 spp).
    print(f"\n=== [4/5] Rendering Hero PBR Frame ({args.hero_width}x{args.hero_height}, {args.hero_samples} spp) ===", flush=True)
    hero_dir = args.work_dir / "hero_render"
    hero_summary = _run_blender_single(
        args.cycles_musa_dir,
        args.blender_bin,
        args.blender_deps,
        args.gpu,
        "GPU",
        shim_sync=False,
        script_args=[
            "--trajectory", str(traj_json),
            "--out-dir", str(hero_dir),
            "--device", "GPU",
            "--threads", str(args.single_gpu_threads),
            "--width", str(args.hero_width),
            "--height", str(args.hero_height),
            "--samples", str(args.hero_samples),
            "--seed", "0",
            "--denoise", "1",
            "--indexob", "1",
            "--depth", "1",
            "--save-pass-vis", "1",
            "--frames", str(hero_frame),
        ],
    )
    print(f"  Hero frame rendered in {hero_summary['warmup_ms']:.1f} ms", flush=True)

    # 5. Assemble showcase MP4, comparison PNGs, validate, and emit clean metrics JSON.
    print("\n=== [5/5] Assembling Verified Samples & Validating Outputs ===", flush=True)
    seq_frames = [showcase_render_dir / "rgb" / f"frame_{i:04d}.png" for i in range(args.num_frames)]
    for p in seq_frames:
        if not p.exists():
            raise FileNotFoundError(f"Missing rendered frame: {p}")
    seq_val = _validate_rendered_sequence(seq_frames)

    # Save hero beauty PNG.
    hero_rgb_src = hero_dir / "rgb" / f"frame_{hero_frame:04d}.png"
    hero_depth_src = hero_dir / "depth_vis" / f"frame_{hero_frame:04d}.png"
    hero_idx_src = hero_dir / "indexob_vis" / f"frame_{hero_frame:04d}.png"
    hero_beauty_dst = args.samples_dir / f"{args.prefix}_pbr_beauty.png"
    shutil.copy2(hero_rgb_src, hero_beauty_dst)

    # Save 3-panel synthetic data passes strip (Beauty | Metric Depth | 32-bit IndexOB).
    tile_sz = (480, 270)
    passes_tiles = [
        _label_tile(Image.open(hero_rgb_src), "Cycles MUSA PBR Beauty", f"{args.hero_width}x{args.hero_height} @ {args.hero_samples} spp + OIDN", tile_sz),
        _label_tile(Image.open(hero_depth_src), "Metric Depth Pass (32-bit EXR)", "Exact Ray-Hit Z (1.0-5.5 m)", tile_sz),
        _label_tile(Image.open(hero_idx_src), "32-bit IndexOB Instance Seg", f"{parity_metrics['indexob']['exact_match_pct']:.4f}% exact vs CPU", tile_sz),
    ]
    passes_img = _make_grid_panel(passes_tiles, cols=3, pad=10)
    passes_dst = args.samples_dir / f"{args.prefix}_pbr_passes.png"
    passes_img.save(passes_dst)

    # Save 4-panel comparison: MusaBatchCamera Fast RL vs Cycles MUSA PBR + Depth + IndexOB.
    fast_rgb_src = bundle_dir / "fast_camera" / f"rgb_{hero_frame:04d}.png"
    cmp_tiles = [
        _label_tile(Image.open(fast_rgb_src), "MusaBatchCamera (Fast RL View)", "Zero-EGL Warp MUSA Raycast", tile_sz),
        _label_tile(Image.open(hero_rgb_src), "Cycles MUSA (Photorealistic PBR)", f"S5000 GPU Wavefront ({args.hero_samples} spp)", tile_sz),
        _label_tile(Image.open(hero_depth_src), "Cycles MUSA Depth Pass", "32-bit Metric Z (OpenEXR)", tile_sz),
        _label_tile(Image.open(hero_idx_src), "Cycles MUSA IndexOB Seg", f"{traj_meta['num_meshes']} Meshes Exact IDs", tile_sz),
    ]
    cmp_img = _make_grid_panel(cmp_tiles, cols=2, pad=10)
    cmp_dst = args.samples_dir / f"{args.prefix}_pbr_vs_fast_compare.png"
    cmp_img.save(cmp_dst)

    # Assemble H.264 showcase video.
    mp4_dst = args.samples_dir / f"{args.prefix}_pbr_showcase.mp4"
    mp4_meta = _encode_h264_mp4(seq_frames, mp4_dst, fps=float(traj_meta["fps"]))
    if mp4_meta["size_mb"] > 4.0:
        raise AssertionError(f"Showcase MP4 exceeds 4 MB budget: {mp4_meta}")

    # Emit clean, portable metrics JSON (zero private IPs or absolute local paths).
    metrics = {
        "pipeline": "s5000-sim-lab + cycles_musa (Open-Source Isaac Replicator on MTT S5000)",
        "hardware": "1x Moore Threads MTT S5000 (mp_31, 80 GiB, MUSA 5.2.0)",
        "blender_version": "4.5.3 LTS (unmodified official binary + cycles_musa shim)",
        "task": args.task,
        "trajectory": {
            "num_frames": traj_meta["num_frames"],
            "fps": traj_meta["fps"],
            "num_geoms": traj_meta["num_geoms"],
            "num_meshes": traj_meta["num_meshes"],
            "policy_mode": traj_meta["policy_mode"],
            "rollout_stats": traj_meta["rollout_stats"],
        },
        "render_config": {
            "showcase_resolution": f"{args.width}x{args.height}",
            "showcase_samples": args.samples,
            "hero_resolution": f"{args.hero_width}x{args.hero_height}",
            "hero_samples": args.hero_samples,
            "passes": ["OIDN RGB Beauty", "32-bit IndexOB EXR", "32-bit Metric Depth EXR"],
        },
        "gpu_vs_cpu_parity": {
            "frame": hero_frame,
            "samples": args.parity_samples,
            "shim_sync": True,
            **parity_metrics,
        },
        "throughput_benchmarks": {
            "cpu_ref": {
                "threads": args.cpu_threads,
                "steady_fps": cpu_bench["steady_fps"],
                "steady_mean_ms": cpu_bench["steady_mean_ms"],
            },
            "gpu_single_n1": {
                "workers": 1,
                "threads": args.single_gpu_threads,
                "steady_fps": gpu_n1["steady_fps"],
                "steady_mean_ms": gpu_n1["steady_mean_ms"],
                "speedup_vs_cpu": round(gpu_n1["steady_fps"] / max(cpu_bench["steady_fps"], 1e-6), 2),
                "peak_vram_delta_mib": gpu_n1["peak_vram_delta_mib"],
            },
            "gpu_multiprocess_n2": {
                "workers": 2,
                "threads_per_worker": args.mp_threads,
                "aggregate_steady_fps": gpu_n2["aggregate_steady_fps"],
                "aggregate_e2e_fps": gpu_n2["aggregate_e2e_fps"],
                "speedup_vs_cpu": round(gpu_n2["aggregate_steady_fps"] / max(cpu_bench["steady_fps"], 1e-6), 2),
                "peak_vram_delta_mib": gpu_n2["peak_vram_delta_mib"],
            },
            "gpu_multiprocess_n4": {
                "workers": 4,
                "threads_per_worker": args.mp_threads,
                "aggregate_steady_fps": gpu_n4["aggregate_steady_fps"],
                "aggregate_e2e_fps": gpu_n4["aggregate_e2e_fps"],
                "speedup_vs_cpu": round(gpu_n4["aggregate_steady_fps"] / max(cpu_bench["steady_fps"], 1e-6), 2),
                "peak_vram_delta_mib": gpu_n4["peak_vram_delta_mib"],
                "vram_pct_of_80gib": round(100.0 * gpu_n4["peak_vram_delta_mib"] / 81920.0, 2),
            },
            "hero_frame_gpu_ms": hero_summary["warmup_ms"],
        },
        "validation": seq_val,
        "samples": {
            "beauty_png": hero_beauty_dst.name,
            "passes_png": passes_dst.name,
            "compare_png": cmp_dst.name,
            "showcase_mp4": mp4_meta,
        },
    }

    metrics_path = args.samples_dir / "replicator_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== VERIFICATION SUMMARY ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    print("\nALL S5000 CYCLES MUSA REPLICATOR VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
