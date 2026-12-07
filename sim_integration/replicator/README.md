# Open-Source Replicator Bridge (`s5000-sim-lab` + `cycles_musa`)

End-to-end **photorealistic PBR synthetic data & cinematic showcase pipeline** for Moore Threads **MTT S5000 (`mp_31`, 80 GiB, MUSA 5.2.0)** — combining fast GPU physics rollouts (`mjlab` / `mujoco_warp`) with unmodified official **Blender 4.5.3 LTS / 5.1.x Cycles GPU Wavefront path tracing** via [`Hsch22/cycles_musa`](https://github.com/Hsch22/cycles_musa), with **zero Omniverse, zero OptiX, and zero EGL**.

![Unitree G1 MusaBatchCamera Fast RL vs Cycles MUSA Photorealistic PBR, Depth, and 32-bit IndexOB](samples/g1_pbr_vs_fast_compare.png)

![Unitree G1 Photorealistic PBR Beauty, Metric Depth Pass, and 32-bit IndexOB Segmentation](samples/g1_pbr_passes.png)

---

## Architecture

1. **[`export_trajectory.py`](export_trajectory.py)** — Runs a real GPU physics rollout (`mjlab` / `mujoco_warp`) on MTT S5000 (supporting `Mjlab-Velocity-Flat-Unitree-G1` 35-mesh humanoid, `Mjlab-Velocity-Flat-Unitree-Go1` quadruped, or any registered `mjlab` task with either an `rsl_rl` checkpoint or built-in gait controller) and writes a self-contained trajectory bundle:
   - `meshes/mesh_XXX.npz` (or `--mesh-format obj`): exact MuJoCo triangle meshes
   - `transforms.npz`: per-frame `geom_xpos`, `geom_xmat`, and heading-anchored smooth orbital tracking camera (`cam_pos`, `cam_lookat`, `cam_fovy`)
   - `trajectory.json`: full geom/body/material metadata + exact `pass_index = geom_id + 1` so Blender requires **zero `mjlab`, `warp`, or `torch` dependencies**
   - Optional `--render-fast-camera`: captures pixel-aligned `MusaBatchCamera` fast RL views on the same GPU frames
2. **[`render_cycles_musa.py`](render_cycles_musa.py)** — Standalone headless Blender script (`blender -b --python render_cycles_musa.py -- ...`) that imports `trajectory.json`, builds meshes + analytic primitives (`plane`, `box`, `sphere`, `capsule`, `cylinder`, `ellipsoid`), assigns studio PBR materials (anodized brushed titanium, matte forged carbon, rubber soles, architectural lab floor) using `cycles_musa` `optimized`-profile-compatible SVM shaders, sets up a camera-aligned 3-point softbox rig, and renders via MTT S5000 Cycles GPU:
   - **OIDN-denoised RGB Beauty PNG** (`rgb/frame_XXXX.png`)
   - **32-bit exact `IndexOB` instance segmentation EXR** (`indexob/index_XXXX.exr`) + colorized PNG
   - **32-bit metric Depth (Z) EXR** (`depth/depth_XXXX.exr`) + Turbo colormap PNG
   - Frame-range sharding (`--frame-start`, `--frame-end`, `--frames`) for **single-GPU multi-process `N=2/4` rendering**
3. **[`verify_replicator_s5000.py`](verify_replicator_s5000.py)** — Automated end-to-end verifier & benchmark suite: exports a real rollout, runs 1-frame **GPU vs CPU Cycles parity** (`CYCLES_MUSA_SHIM_SYNC=1`), benchmarks CPU vs GPU `N=1 / N=2 / N=4` throughput & VRAM, renders a `960×540 @ 64 spp` hero beauty frame, assembles an H.264 (`yuv420p`) showcase video, and validates non-blank frames and temporal motion.

---

## Verified Results on MTT S5000 (`Mjlab-Velocity-Flat-Unitree-G1`, 35 Meshes)

Measured on **1× Moore Threads MTT S5000 (`mp_31`, 80 GiB, MUSA 5.2.0)** with unmodified official **Blender 4.5.3 LTS** + `cycles_musa` (`kernel_mp_31.mubin`, `8.2 MB`, `optimized` profile). Full metrics are archived in [`samples/replicator_metrics.json`](samples/replicator_metrics.json).

### 1. GPU vs CPU Cycles Numerical & Visual Parity (`640×360`, `16 spp`, `CYCLES_MUSA_SHIM_SYNC=1`)

| Metric | Result (MTT S5000 GPU vs CPU Reference) |
|---|---:|
| **Raw RGB PSNR / MAE** | **`77.782 dB`** / `0.000002` |
| **OIDN-Denoised RGB PSNR / MAE** | **`76.403 dB`** / `0.000005` |
| **32-bit `IndexOB` Exact Match** | **`99.9996%`** (`230,399 / 230,400 px`, all 36 geom IDs) |
| **32-bit Metric Depth MAE / P99** | **`1.0 μm`** (`0.000001 m`) / `10.0 μm` |

### 2. Single-Process & Multi-Process Throughput (`640×360`, `16 spp`, OIDN + 32-bit `IndexOB` + Depth)

| Configuration | Steady Throughput (fps) | E2E Throughput (fps) | Speedup vs 16T CPU | Peak VRAM Delta |
|---|---:|---:|---:|---:|
| CPU Cycles (`16 threads`) | `1.725` *(579.8 ms/fr)* | — | `1.00×` | — |
| **MTT S5000 GPU `N=1` (`8T`)** | **`2.387`** *(419.0 ms/fr)* | — | **`1.38×`** | `+1,196 MiB` (`1.46%`) |
| **MTT S5000 GPU `N=2` (`2×4T`)** | **`2.326`** | `1.931` | `1.35×` | `+2,392 MiB` (`2.92%`) |
| **MTT S5000 GPU `N=4` (`4×4T`)** | **`2.645`** | **`2.388`** | **`1.53×`** | **`+4,778 MiB` (`5.83%`)** |

- High-resolution hero PBR frame (`960×540`, `64 spp`, OIDN + `IndexOB` + Depth): **`2.03 s`** on 1× S5000 GPU.
- Verified multi-robot support: both `Mjlab-Velocity-Flat-Unitree-G1` (35 meshes) and `Mjlab-Velocity-Flat-Unitree-Go1` (quadruped, 13 mesh geoms, `2.09 fps` single-process at `640×360 @ 16 spp`) export and render cleanly.

---

## Quick Start & Reproducible Commands

### 1. Build `cycles_musa` & Stage Official Headless Blender 4.5.3 LTS

```bash
export WORK_DIR=/tmp/s5000-replicator
mkdir -p "${WORK_DIR}" && cd "${WORK_DIR}"

# Download official Blender 4.5.3 LTS (unmodified binary)
curl -L -o blender-4.5.3-linux-x64.tar.xz \
  https://download.blender.org/release/Blender4.5/blender-4.5.3-linux-x64.tar.xz
tar -xf blender-4.5.3-linux-x64.tar.xz

# Clone & build cycles_musa (kernel_mp_31.mubin + libcuda.so.1 shim)
git clone --depth 1 https://github.com/Hsch22/cycles_musa.git
cd cycles_musa
make -C shim
CYCLES_SOURCE="${WORK_DIR}/blender-4.5.3-linux-x64/4.5/scripts/addons_core/cycles/source" \
  bash scripts/build_kernel.sh ./kernel_mp_31.mubin
```

> On minimal headless containers without X11/GL shared libraries installed, download the `.deb` libs into a temporary directory without mutating system packages and pass `CYCLES_MUSA_BLENDER_DEPS=/path/to/deps/usr/lib/x86_64-linux-gnu`.

### 2. Export a Trajectory Bundle from `s5000-sim-lab`

```bash
MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable MJLAB_USE_MUSA=1 \
  python sim_integration/replicator/export_trajectory.py \
  --task Mjlab-Velocity-Flat-Unitree-G1 \
  --out-dir "${WORK_DIR}/g1_bundle" \
  --policy gait \
  --num-frames 48 \
  --width 640 --height 360 \
  --render-fast-camera
```

To use a trained RSL-RL PPO checkpoint instead of the built-in gait controller:

```bash
MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable MJLAB_USE_MUSA=1 \
  python sim_integration/replicator/export_trajectory.py \
  --task Mjlab-Velocity-Flat-Unitree-G1 \
  --policy checkpoint --checkpoint /path/to/model_500.pt \
  --out-dir "${WORK_DIR}/g1_policy_bundle" \
  --num-frames 60
```

### 3. Render Photorealistic PBR + `IndexOB` + Depth on S5000 GPU

Single-process render:

```bash
BLENDER_BIN="${WORK_DIR}/blender-4.5.3-linux-x64/blender" \
MUSA_VISIBLE_DEVICES=0 \
bash "${WORK_DIR}/cycles_musa/scripts/run_blender_musa.sh" -b \
  --python sim_integration/replicator/render_cycles_musa.py -- \
  --trajectory "${WORK_DIR}/g1_bundle/trajectory.json" \
  --out-dir "${WORK_DIR}/g1_renders" \
  --device GPU --threads 8 --width 640 --height 360 --samples 16 \
  --denoise 1 --indexob 1 --depth 1 --save-pass-vis 1
```

Single-GPU multi-process `N=4` sharded render (uses `< 6%` VRAM on 80 GiB S5000):

```bash
for w in 0 1 2 3; do
  START=$((w * 12))
  END=$(((w + 1) * 12))
  BLENDER_BIN="${WORK_DIR}/blender-4.5.3-linux-x64/blender" \
  MUSA_VISIBLE_DEVICES=0 \
  bash "${WORK_DIR}/cycles_musa/scripts/run_blender_musa.sh" -b \
    --python sim_integration/replicator/render_cycles_musa.py -- \
    --trajectory "${WORK_DIR}/g1_bundle/trajectory.json" \
    --out-dir "${WORK_DIR}/g1_renders_n4" \
    --device GPU --threads 4 --width 640 --height 360 --samples 16 \
    --frame-start "${START}" --frame-end "${END}" &
done
wait
```

### 4. Run Full End-to-End Verification & Benchmark Suite

```bash
MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable MJLAB_USE_MUSA=1 \
  python sim_integration/replicator/verify_replicator_s5000.py \
  --work-dir "${WORK_DIR}/verify_g1" \
  --samples-dir sim_integration/replicator/samples \
  --cycles-musa-dir "${WORK_DIR}/cycles_musa" \
  --blender-bin "${WORK_DIR}/blender-4.5.3-linux-x64/blender" \
  --task Mjlab-Velocity-Flat-Unitree-G1 \
  --gpu 0
```

---

## Included Samples (`samples/`)

- [`samples/g1_pbr_beauty.png`](samples/g1_pbr_beauty.png) — `960×540 @ 64 spp` OIDN-denoised photorealistic PBR hero frame of Unitree G1 (35 meshes)
- [`samples/g1_pbr_passes.png`](samples/g1_pbr_passes.png) — 3-panel synthetic data strip (`Cycles MUSA PBR Beauty` | `32-bit Metric Depth` | `32-bit IndexOB Instance Seg`)
- [`samples/g1_pbr_vs_fast_compare.png`](samples/g1_pbr_vs_fast_compare.png) — 4-panel pixel-aligned comparison (`MusaBatchCamera Fast RL` vs `Cycles MUSA PBR` + `Depth` + `IndexOB`)
- [`samples/g1_pbr_showcase.mp4`](samples/g1_pbr_showcase.mp4) — 48-frame (`24 fps`, `640×360`, H.264 `yuv420p`, `0.21 MB`) animated Unitree G1 PBR studio showcase
- [`samples/replicator_metrics.json`](samples/replicator_metrics.json) — Machine-readable parity, throughput, VRAM, and validation report
