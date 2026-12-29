# Photorealistic PBR Replicator Bridge (`s5000-sim-lab`)

End-to-end **photorealistic PBR synthetic data (R2S2R), multi-view camera, native 3DGS composition & cinematic showcase pipeline** for Moore Threads **MTT S5000 (`mp_31`, 80 GiB, MUSA 5.2.0)** — turning fast `mjlab` (`mujoco_warp` or `MuJoCo-Ektro`) GPU physics rollouts (`export_trajectory.py`) into pixel-aligned photorealistic RGB, metric Z-Depth, exact MuJoCo `geom_id` Segmentation, and H.264 MP4 videos with **zero Omniverse, zero OptiX, and zero EGL**.

Two verified rendering backends consume the **exact same** `export_trajectory.py` bundle:

| Backend & Mode | Dependencies | `640×360` Steady Throughput (Depth + Seg) | Highlights |
|---|---|---:|---|
| **`LambdaRender-Ektro` — GPU ReLAX / ReLAX+TAA (`2–4 spp`) *(Fastest R2S2R Video Path)*** | `uv pip install mt-lambdasim` (**zero Blender, zero Docker**) | **`10.5–11.6 fps`** (1× S5000) / **`18.1–18.9 fps`** (2× S5000) / **`26.2 views/s`** (`3-cam` BVH reuse) | 100% GPU 6-pass ReLAX spatiotemporal denoiser + optional TAA, contiguous per-GPU temporal chunk scheduling with warmup frames, single-BVH multi-camera reuse (`1.45×` vs separate passes), native ray-order 3DGS composition |
| **`LambdaRender-Ektro` — CPU OIDN (`16 spp`) *(High-Detail Reference Path)*** | `uv pip install mt-lambdasim` (**zero Blender, zero Docker**) | **`5.96 fps`** (1× S5000) / **`11.24 fps`** (2× S5000, `94.3%` eff) | Multi-GPU persistent OIDN pool, zero-disk `ffmpeg` stdin MP4 streaming, live R2S2R domain randomization (`~240 ms` reconfig), `99.99–100.0%` foreground `geom_id` & `1.0 μm` depth match vs `MusaBatchCamera` |
| **`cycles_musa` *(Blender Fallback)*** | Official Blender 4.5.3 LTS + `cycles_musa` shim | **`2.39 fps`** (`N=1`) / **`2.65 fps`** (`N=4` on 1× S5000) | Unmodified Blender Cycles SVM shader graph, 32-bit OpenEXR `IndexOB` & Depth, `76.4 dB` GPU-vs-CPU parity |

![Unitree G1 16 spp CPU OIDN vs 4 spp GPU ReLAX vs 4 spp GPU ReLAX+TAA](samples/g1_relax_taa_vs_oidn.png)

![Unitree G1 3-Camera Multi-View Rendering with Single Per-Step BVH Refit](samples/g1_multiview_3cam.png)

![Unitree G1 Native 3DGS Robotics Lab Composite with True Bidirectional Ray-Order Depth Occlusion](samples/g1_3dgs_composite.png)

![Unitree G1 MusaBatchCamera Fast RL vs LambdaRender-Ektro Native S5000 PBR](samples/g1_lambdarender_vs_fast.png)

![Unitree G1 LambdaRender-Ektro PBR Beauty, Metric Z-Depth, and Exact MuJoCo geom_id Segmentation](samples/g1_lambdarender_passes.png)

---

## Architecture

1. **[`export_trajectory.py`](export_trajectory.py)** — Runs a real GPU physics rollout (`mjlab` via default `--backend warp` or optional `--backend ektro` using `sim_integration.ektro.install_mjlab_ektro_backend()`) on MTT S5000 (supporting `Mjlab-Velocity-Flat-Unitree-G1` 35-mesh humanoid, `Mjlab-Velocity-Flat-Unitree-Go1` quadruped, or any registered `mjlab` task with either an `rsl_rl` checkpoint or built-in gait controller) and writes a self-contained trajectory bundle:
   - `meshes/mesh_XXX.npz` (or `--mesh-format obj`): exact MuJoCo triangle meshes
   - `transforms.npz`: per-frame `geom_xpos`, `geom_xmat`, and heading-anchored smooth orbital tracking camera (`cam_pos`, `cam_lookat`, `cam_fovy`)
   - `trajectory.json`: full geom/body/material metadata + exact `geom_id` / `pass_index = geom_id + 1` so renderers require **zero `mjlab`, `warp`, or `torch` dependencies**
   - Optional `--render-fast-camera`: captures pixel-aligned `MusaBatchCamera` fast RL views on the same GPU frames (works with both `--backend warp` and `--backend ektro`)
2. **[`render_lambdarender.py`](render_lambdarender.py)** *(Recommended Native Fast Path)* — Native MTT S5000 `LambdaRender-Ektro 1.0.0` multi-GPU persistent R2S2R renderer:
   - **Multi-GPU Persistent Worker Pool** (`--gpus 0,1`): spawns 1 isolated worker per GPU (`MUSA_VISIBLE_DEVICES=<gpu_id>`), compiles Ektro kernels, uploads scene meshes/primitives/3DGS, and initializes denoiser state **ONCE**, then streams frame batches across GPUs with fast in-place BVH refit and zero re-initialization between trajectories
   - **GPU ReLAX 6-Pass Spatiotemporal Denoising + TAA** (`--denoise relax` / `--denoise relax+taa`): dispatches **contiguous per-GPU temporal chunks** (e.g. GPU 0 renders `[0..23]`, GPU 1 renders `[24..47]` with `--temporal-warmup 3` leading frames `[21, 22, 23]` rendered-and-discarded) so temporal motion vectors stay coherent across GPUs with low chunk-boundary delta (`L1 = 3.01` vs sequential 1-GPU at 3 warmup frames, converging to `<0.02` with full history warmup)
   - **Multi-Camera Per-Step BVH Reuse** (`--num-views K`, `--view-presets main,elevated,front_close`): updates transforms and calls `renderer.update_scene(scene)` **ONCE** per simulation step, then loops `renderer.set_camera_index(v)` + `renderer.render()` across all `K` synchronized cameras with zero redundant BVH refits
   - **Native 3DGS Scene Composition** (`--bg-3dgs <scene.ply>`, `--bg-3dgs-offset`, `--bg-3dgs-scale`, `--bg-3dgs-rot`): pure-NumPy binary/ASCII Inria 3DGS `.ply` loader wired into `lambdarenderer.RenderGaussian` with true ray-order bidirectional depth occlusion between foreground MuJoCo meshes and 3D Gaussian Splats, and distinct segmentation tagging (`SEG_ID_3DGS = -2` when `kind == 5`)
   - **Zero-Disk Streaming H.264 MP4** (`--out-mp4`): pipes ordered raw `rgb24` frames directly from worker memory into `ffmpeg` stdin (`libx264`, `yuv420p`) — **zero temporary PNGs on disk**
   - **R2S2R Visual Domain Randomization**: procedural Z-up HDRI studio/daylight/warm-lab/cool-lab dome + soft-shadow directional lighting (`--randomize-lighting`, `--env-azimuth`, `--exposure`, `--lighting-preset`) and PBR material roughness/albedo/metalness jitter (`--randomize-materials`)
3. **[`verify_lambdarender_s5000.py`](verify_lambdarender_s5000.py)** — Automated 10-stage MTT S5000 verification & benchmark suite covering raw/OIDN/ReLAX/ReLAX+TAA 1-GPU vs 2-GPU scaling, 3-view BVH reuse, native 3DGS bidirectional occlusion, `MusaBatchCamera` pixel alignment, R2S2R randomization, MP4 decode validation, P1 regression tests, and optional `--verify-ektro-export` end-to-end verification.
4. **[`render_cycles_musa.py`](render_cycles_musa.py)** & **[`verify_replicator_s5000.py`](verify_replicator_s5000.py)** *(Blender Fallback)* — Standalone headless Blender 4.5.3 LTS / 5.1.x Cycles GPU Wavefront renderer via [`Hsch22/cycles_musa`](https://github.com/Hsch22/cycles_musa) with 32-bit OpenEXR `IndexOB`/Depth export and GPU-vs-CPU parity verification.

---

## Verified Results: `LambdaRender-Ektro 1.0.0` on MTT S5000 (`Mjlab-Velocity-Flat-Unitree-G1`, 35 Meshes)

Measured on **2× Moore Threads MTT S5000 (`mp_31`, 80 GiB each, MUSA 5.2.0)** with `mt-lambdarender-ektro 1.0.0`, `ektro-lang 1.0.0`, and `OIDN 2.5.0` (48-frame Unitree G1 rollout, zero temp PNGs). Full machine-readable report: [`benchmark_lambdarender_s5000.json`](benchmark_lambdarender_s5000.json).

### 1. Denoiser & Multi-GPU Scaling (`640×360`, Depth + Exact `geom_id` Seg + Zero-Disk H.264 MP4)

| Mode & GPU Config | SPP | Dispatch Mode | Cold Init | Render Wall (48 fr) | Steady FPS | vs `16 spp` OIDN | vs `cycles_musa` (`N=1`) | MP4 Size | Mean Interframe L1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Raw (`none`), **1× S5000** | 16 | Dynamic RR | `3.31 s` | `7.28 s` | **`6.597 fps`** | `1.11×` | `2.76×` | `1.241 MiB` | — |
| Raw (`none`), **2× S5000** | 16 | Dynamic RR | `3.26 s` | `3.84 s` | **`12.513 fps`** (`1.90×`, `94.8%`) | `1.11×` | `5.24×` | `1.241 MiB` | — |
| CPU OIDN (`oidn`), **1× S5000** | 16 | Dynamic RR | `3.48 s` | `8.05 s` | **`5.959 fps`** | `1.00×` | `2.50×` | `0.343 MiB` | — |
| CPU OIDN (`oidn`), **2× S5000 (Pass 1 / Warm Pass 2)** | 16 | Dynamic RR | `3.48 s` / **`0.00 s`** | `4.48 s` / `4.27 s` | **`10.724` / `11.241 fps`** (`94.3%`) | `1.00×` | **`4.71×`** | `0.343 MiB` | `5.149` |
| **GPU ReLAX (`relax`), 1× S5000** | **4** | Contiguous | `4.28 s` | `4.58 s` | **`10.472 fps`** | **`1.76×`** | `4.39×` | `0.429 MiB` | — |
| **GPU ReLAX (`relax`), 2× S5000 (Pass 1 / Warm)** | **4** | Contiguous (+3 warmup) | `4.29 s` / **`0.00 s`** | `2.70 s` / `2.65 s` | **`17.779` / `18.102 fps`** (`1.70×`) | **`1.61×`** | **`7.58×`** | `0.431 MiB` | `5.033` |
| **GPU ReLAX+TAA (`relax+taa`), 1× S5000** | **4** | Contiguous | `4.17 s` | `4.45 s` | **`10.787 fps`** | **`1.81×`** | `4.52×` | `0.280 MiB` | — |
| **GPU ReLAX+TAA (`relax+taa`), 2× S5000 (Pass 1 / Warm)** | **4** | Contiguous (+3 warmup) | `4.21 s` / **`0.00 s`** | `2.71 s` / `2.56 s` | **`17.730` / `18.727 fps`** (`1.64×`) | **`1.67×`** | **`7.85×`** | **`0.284 MiB`** | **`4.384`** |
| **GPU ReLAX+TAA (`relax+taa`), 1× S5000** | **2** | Contiguous | `4.15 s` | `4.15 s` | **`11.568 fps`** | **`1.94×`** | `4.85×` | `0.280 MiB` | — |
| **GPU ReLAX+TAA (`relax+taa`), 2× S5000 (Pass 1 / Warm)** | **2** | Contiguous (+3 warmup) | `4.20 s` / **`0.00 s`** | `2.59 s` / `2.54 s` | **`18.543` / `18.904 fps`** (`1.60×`) | **`1.68×`** | **`7.92×`** | **`0.283 MiB`** | **`4.374`** |

> **Practical guidance (`--denoise relax` vs `--denoise relax+taa`)**:
> - **`--denoise relax`** (`4 spp`, `18.10 fps` warm 2× S5000) delivers **zero silhouette ghosting** even on fast-moving limbs against empty sky (boundary frame 24 L1 vs sequential 1-GPU = `3.01` with 3 warmup frames).
> - **`--denoise relax+taa`** (`4 spp`, `18.73 fps` warm 2× S5000) adds subpixel temporal anti-aliasing (`interframe_l1 = 4.38` vs `5.03` for ReLAX alone, `0.284 MiB` H.264 MP4) and is ideal for closed indoor / 3DGS / floor-filled views where every background pixel carries valid motion vectors; against empty open sky during fast camera orbits, a faint 1-frame silhouette trail can appear on sky-border edges.
> - **Hero PBR frame (`960×540 @ 64 spp` + OIDN + Depth + Seg)**: **`1.130 s`** on 1× S5000 (`1.80×` faster than `cycles_musa`'s `2.03 s`).

### 2. Multi-View Per-Step BVH Reuse (`K=3` Cameras: `main`, `elevated`, `front_close`, `640×360 @ 4 spp ReLAX`)

| Metric | 3× Separate Single-View Passes (2× S5000) | Single-BVH 3-View Reuse (2× S5000) | Gain |
|---|---:|---:|---:|
| **Total Views Rendered (48 steps × 3 cams)** | `144 views` | `144 views` | — |
| **Scene BVH Refits (`update_scene`)** | `144 refits` | **`48 refits`** | **`3.0×` fewer BVH refits (`96` saved)** |
| **Mean Per-Step Timing Breakdown** | `~41.2 ms` BVH × 3 + `~52.2 ms` render × 3 | **`41.22 ms` BVH (once) + `156.63 ms` (3 views)** | Zero redundant BVH updates |
| **Warm Wall Time / Effective View Throughput** | `7.955 s` (`18.10 views/s`, est. `3×` 1-view w/ MP4) | **`5.490 s` (`26.23 views/s`)** | **`~1.45×` est.** *(verifier now measures 3 separate non-MP4 view passes directly)* |

### 3. Native 3DGS Background & Occluder Composition (`10,863` Gaussians, `640×360`)

| Check | Measured Result |
|---|---|
| **Robot Occludes Background 3DGS** | **`12,461 / 13,442 px` (`92.7%`)** unoccluded robot pixels preserve exact MuJoCo `geom_id` & **`0.000 mm`** depth MAE vs mesh-only render; **`132,623 px`** of 3DGS lab wall/workbench/rack cleanly rendered behind robot |
| **Foreground 3DGS Occludes Robot (Ray-Order Occlusion)** | **`981 px`** of foreground 3DGS safety bollard (`1,840` splats) cleanly occlude the robot's leg with **`100.00%`** of occluded pixels strictly closer in metric Z-Depth (`gs_depth < robot_depth`) and tagged `SEG_ID_3DGS = -2` |
| **Throughput with 3DGS Active** | `562.1 ms/fr` (`16 spp` OIDN, 1× S5000) / **`8.49 fps`** (`4 spp` ReLAX+TAA, 2× S5000) |

### 4. Pixel Alignment, R2S2R Randomization & MuJoCo-Ektro End-to-End Verification

| Check | Measured Result |
|---|---|
| **Frame 0 / Frame 24 Exact `geom_id` Seg Match vs `MusaBatchCamera`** | **`99.9996%` / `100.0000%`** all pixels; **`99.9929%` / `100.0000%`** robot foreground |
| **Metric Z-Depth MAE / P99 (vs `MusaBatchCamera`)** | **`1.0 μm`** (`0.000001 m`) / **`10.0 μm`** (`0.000000 m` foreground MAE, `100.0%` valid depth coverage) |
| **R2S2R Live Lighting + Material Randomization** | `~241 ms` hot-reconfigure on warm 2-GPU OIDN pool (`mean_l1 = 42.8–66.9` vs baseline, `49.7` inter-variant), **`100.0%`** `geom_id` & `0.0 m` depth invariance |
| **MuJoCo-Ektro (`export_trajectory.py --backend ektro`) → LambdaRender-Ektro E2E** | 12-frame G1 rollout in `1.11 s` sim loop, rendered at **`15.04 fps`** (`4 spp` ReLAX+TAA, 2× S5000), **`99.993%`** robot seg match, **`1.0 μm`** depth MAE |

---

## Quick Start: `LambdaRender-Ektro` (Recommended Native Fast Path)

### 1. Install Native S5000 `mt-lambdasim` Environment (Zero Docker, Zero Blender)

```bash
uv venv --seed .venv-lambdarender
uv pip install --python .venv-lambdarender/bin/python \
  --extra-index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple/ \
  mt-lambdasim pillow imageio imageio-ffmpeg
```

### 2. Export a Trajectory Bundle (`--backend warp` or `--backend ektro`)

```bash
export WORK_DIR=/tmp/s5000-replicator
MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable MJLAB_USE_MUSA=1 \
  python sim_integration/replicator/export_trajectory.py \
  --backend warp \
  --task Mjlab-Velocity-Flat-Unitree-G1 \
  --out-dir "${WORK_DIR}/g1_bundle" \
  --policy gait \
  --num-frames 48 \
  --width 640 --height 360 \
  --render-fast-camera
```

To run the full Ektro stack (`MuJoCo-Ektro` physics → `LambdaRender-Ektro` rendering), pass `--backend ektro` (requires `sim_integration/ektro/setup_s5000_ektro.sh` environment):

```bash
MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable MJLAB_USE_MUSA=1 \
  python sim_integration/replicator/export_trajectory.py \
  --backend ektro \
  --task Mjlab-Velocity-Flat-Unitree-G1 \
  --out-dir "${WORK_DIR}/g1_bundle_ektro" \
  --policy gait --num-frames 48 --render-fast-camera
```

### 3. Fast GPU ReLAX / ReLAX+TAA Multi-GPU Video Render (`~18.7 fps` on 2× S5000)

```bash
.venv-lambdarender/bin/python sim_integration/replicator/render_lambdarender.py \
  --trajectory "${WORK_DIR}/g1_bundle/trajectory.json" \
  --gpus 0,1 \
  --width 640 --height 360 --spp 4 \
  --denoise relax+taa --temporal-warmup 3 \
  --out-mp4 "${WORK_DIR}/g1_relax_taa.mp4" \
  --out-npz "${WORK_DIR}/g1_depth_seg.npz"
```

Use `--denoise relax` for zero sky-border silhouette ghosting (`18.1 fps`), or `--denoise oidn --spp 16` for single-frame spatial OIDN reference quality (`11.2 fps`).

### 4. Multi-View Per-Step BVH Reuse (`26.2 views/s` across 3 Cameras)

```bash
.venv-lambdarender/bin/python sim_integration/replicator/render_lambdarender.py \
  --trajectory "${WORK_DIR}/g1_bundle/trajectory.json" \
  --gpus 0,1 \
  --spp 4 --denoise relax --temporal-warmup 3 \
  --num-views 3 --view-presets main,elevated,front_close \
  --save-keyframes-dir "${WORK_DIR}/multiview_frames" \
  --save-keyframes 0,16,32
```

### 5. Native 3DGS Scene Composition (`--bg-3dgs <scene.ply>`)

```bash
.venv-lambdarender/bin/python sim_integration/replicator/render_lambdarender.py \
  --trajectory "${WORK_DIR}/g1_bundle/trajectory.json" \
  --gpus 0,1 --spp 4 --denoise relax+taa \
  --bg-3dgs /path/to/scene.ply \
  --bg-3dgs-offset 0,0,0 --bg-3dgs-scale 1.0 --bg-3dgs-rot 0,0,0 \
  --out-mp4 "${WORK_DIR}/g1_in_3dgs.mp4" \
  --out-npz "${WORK_DIR}/g1_in_3dgs_depth_seg.npz"
```

### 6. Run Full 10-Stage S5000 Verification & Benchmark Suite

```bash
.venv-lambdarender/bin/python sim_integration/replicator/verify_lambdarender_s5000.py \
  --work-dir "${WORK_DIR}/verify_lr" \
  --samples-dir sim_integration/replicator/samples \
  --benchmark-json sim_integration/replicator/benchmark_lambdarender_s5000.json \
  --bundle-dir "${WORK_DIR}/g1_bundle" \
  --export-python /path/to/venv-sim/bin/python \
  --gpus 0,1 \
  --verify-ektro-export
```

---

## Blender Fallback: `cycles_musa` (`Blender 4.5.3 LTS`)

For workflows requiring full Blender Cycles SVM shader graphs or 32-bit OpenEXR compositor passes, [`render_cycles_musa.py`](render_cycles_musa.py) and [`verify_replicator_s5000.py`](verify_replicator_s5000.py) consume the exact same `trajectory.json` bundle.

- **GPU vs CPU Parity (`640×360`, `16 spp`, `CYCLES_MUSA_SHIM_SYNC=1`)**: Raw RGB **`77.782 dB`**, OIDN RGB **`76.403 dB`**, 32-bit `IndexOB` **`99.9996%`** exact (`230,399 / 230,400 px`), Depth MAE **`1.0 μm`**.
- **Throughput (`640×360`, `16 spp`, OIDN + `IndexOB` + Depth)**: CPU 16T `1.725 fps` | GPU `N=1` **`2.387 fps`** (`+1,196 MiB`) | GPU `N=4` **`2.645 fps`** (`+4,778 MiB`). Hero `960×540 @ 64 spp`: `2.03 s`.

---

## Included Samples (`samples/`) & Reports

### `LambdaRender-Ektro 1.0.0` Native Multi-GPU Pipeline
- [`samples/g1_relax_taa_vs_oidn.png`](samples/g1_relax_taa_vs_oidn.png) — 3-panel comparison: `16 spp CPU OIDN` (`11.2 fps`) vs `4 spp GPU ReLAX` (`18.1 fps`, zero ghost) vs `4 spp GPU ReLAX+TAA` (`18.7 fps`, ultra-smooth)
- [`samples/g1_relax_taa_showcase.mp4`](samples/g1_relax_taa_showcase.mp4) — 48-frame (`24 fps`, `640×360`, H.264 `yuv420p`, `0.284 MiB`) contiguous 2-GPU ReLAX+TAA showcase video
- [`samples/g1_multiview_3cam.png`](samples/g1_multiview_3cam.png) — 3 synchronized camera views (`Main 3/4 Orbit` | `Elevated Overview` | `Front Close-Up`) rendered with 1× BVH refit per step (`26.2 views/s`)
- [`samples/g1_3dgs_composite.png`](samples/g1_3dgs_composite.png) — Native 3DGS robotics lab composite (`10,863` splats) + unified ray-order Z-Depth + unified `MuJoCo geom_id` & `3DGS (-2)` segmentation (`100.0%` exact bidirectional occlusion)
- [`samples/g1_lambdarender_beauty.png`](samples/g1_lambdarender_beauty.png) — `960×540 @ 64 spp` OIDN-denoised native S5000 hero PBR frame (`1.13 s`)
- [`samples/g1_lambdarender_passes.png`](samples/g1_lambdarender_passes.png) — 3-panel strip (`LambdaRender-Ektro PBR Beauty` | `Metric Z-Depth` | `Exact MuJoCo geom_id Seg`)
- [`samples/g1_lambdarender_vs_fast.png`](samples/g1_lambdarender_vs_fast.png) — Side-by-side pixel-aligned `MusaBatchCamera` Fast RL vs `LambdaRender-Ektro` PBR on the exact same frame
- [`samples/g1_lambdarender_showcase.mp4`](samples/g1_lambdarender_showcase.mp4) — 48-frame (`24 fps`, `640×360`, H.264 `yuv420p`, `0.343 MiB`) OIDN showcase video
- [`benchmark_lambdarender_s5000.json`](benchmark_lambdarender_s5000.json) — Machine-readable 10-stage benchmark, ReLAX/TAA, multi-view BVH reuse, 3DGS occlusion, alignment, R2S2R randomization, and Ektro E2E report

### `cycles_musa` Blender Fallback
- [`samples/g1_pbr_beauty.png`](samples/g1_pbr_beauty.png), [`samples/g1_pbr_passes.png`](samples/g1_pbr_passes.png), [`samples/g1_pbr_vs_fast_compare.png`](samples/g1_pbr_vs_fast_compare.png), [`samples/g1_pbr_showcase.mp4`](samples/g1_pbr_showcase.mp4), [`samples/replicator_metrics.json`](samples/replicator_metrics.json)
