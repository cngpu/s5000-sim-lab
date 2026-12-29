# S5000 Native Robotics Simulation & RL Platform (`warp-musa` → `mujoco_warp` → `mjlab`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

> **CNGPU Ecosystem:** [cngpu.org](https://cngpu.org) · Canonical cards, errata & baselines in [`cngpu/cngpu-data`](https://github.com/cngpu/cngpu-data) · Unified agent CLI in [`cngpu/cngpu-kit`](https://github.com/cngpu/cngpu-kit)

Full-featured open-source GPU robotics simulation, batched zero-EGL vision rendering, multi-GPU MCCL RL training, and remote 3D visualization platform on **Moore Threads MTT S5000 (`mp_31`, MUSA 5.2.0)** — built without closed-source NVIDIA Omniverse/OptiX/PhysX binaries.

- **Technical Deep-Dive Blog (EN / ZH / Brief)**: [GPU Robotics Simulation & RL on MTT S5000](https://ravenembodied-blog.chengpy23.workers.dev/posts/gpu-robotics-sim-mtt-s5000)
- **CNGPU Ecosystem**: Companion robotics simulation & RL stack to [cngpu/s5000-infra](https://github.com/cngpu/s5000-infra) (LLM inference & training infra on MTT S5000)
- **Independent Adversarial Sign-Off (cold JIT cache, isolated S5000 GPUs)**: **`PASS (Sign-Off)`** across Core Stack (`warp-musa` + `mujoco_warp` + `mjlab` + `rsl_rl`) and Platform Tracks 1 / 2 / 3 (Zero-EGL Batched Vision + 8-GPU MCCL Distributed RL + Prebuilt `.whl` & Headless Viser 3D).

---

## 1. Deliverable Layout

| Component | Path | Purpose |
|---|---|---|
| **Prebuilt `warp-musa` Wheel** | `dist/warp_lang-1.21.0.dev0+musa52.mp31-py3-none-manylinux_2_35_x86_64.whl` | **8.96 MiB** zero-compile wheel (`RUNPATH=[$ORIGIN:/usr/local/musa/lib]`, 113 JIT headers, 0 stray `.o`, SHA-256 `dbf53500...`, includes `0006` `ccd_kernel` + `collision_flex` fix) |
| **`warp-musa` Patch Series** | `sim_integration/patches/warp-musa/0001..0006*.patch` | Clean 6-commit `git format-patch` series for upstream `NVIDIA/warp @ 0d981d2c` (`libmusa.so` + `libmtrtc.so` FatBin JIT + `mcc` fallback + `mtgpu-early-inline-all=false` fix + `torch_musa`/`torchada` zero-copy) |
| **MjLab MUSA Patch (1..8 GPU)** | `sim_integration/patches/mjlab-v1.5.3-musa-headless.patch` | Headless MUSA + multi-GPU MCCL patch for `mjlab 1.5.3` (zero-fuzz dry-run verified) |
| **ELF ABI & Spill Auditor** | `sim_integration/audit_mubin_abi.py` | Pure-stdlib `MTGPU` `.note` + `llvm-nm -C` auditor for `mp_31` non-inlined `bool`/pointer ABI & register-spill checks |
| **Track 1: Pure-GPU Batch Vision** | `sim_integration/vision/{musa_bvh_raycast.mu,musa_batch_camera.py,build_vision_kernel.sh,verify_vision_s5000.py}` | Native `mp_31` zero-spill SMEM-BVH2 (`priv=0 B`) `MusaBatchCamera` + `MusaLidarSensor` + `MjlabVisionWrapper` (**118,896 FPS** G1 `64×64`, automatic Warp fallback) |
| **Track 2: Multi-GPU MCCL RL** | `sim_integration/distributed/launch_s5000_dist.sh`, `verify_dist_rl_s5000.py` | 1/2/4/8-GPU fail-fast MCCL launcher + sync/convergence/scaling verification suite |
| **Track 3: Packaging & Viser 3D** | `sim_integration/packaging/build_warp_musa_wheel.sh`, `run_viser_s5000.py`, `verify_viser_s5000.py` | Reproducible wheel builder + headless remote Viser (`mjviser`) 3D browser viewer |
| **Track 4: PBR Replicator Bridge** | `sim_integration/replicator/{export_trajectory.py,render_lambdarender.py,verify_lambdarender_s5000.py,render_cycles_musa.py,verify_replicator_s5000.py,samples/}` | Native `LambdaRender-Ektro` multi-GPU persistent R2S2R PBR renderer (**`18.1–18.9 fps`** 2× S5000 GPU ReLAX/ReLAX+TAA, **`26.2 views/s`** 3-cam BVH reuse, native **3DGS** ray-order occlusion, zero Blender/Docker, zero-disk MP4, **`1.0 μm`** depth match vs `MusaBatchCamera`) + Blender `cycles_musa` fallback |
| **Track 5: `MuJoCo-Ektro` RL Backend** | `sim_integration/ektro/{mjlab_ektro_bridge.py,train_mjlab_ektro.py,setup_s5000_ektro.sh,verify_ektro_rl_s5000.py}` | Optional Moore Threads `MuJoCo-Ektro` (`ektro-lang 1.0.0`) physics backend for `mjlab 1.5.3` + multi-GPU MCCL PPO + `MusaBatchCamera` zero-copy vision (**`26.7K`** 4-GPU / **`49.2K` (`53.1K` steady) env FPS** 8-GPU G1 PPO, **`7.0×–10.4×`** faster active-contact Shadow Hand sim / **`4.72×`** block PPO) |
| **Multi-Task RL Media Pack** | `sim_integration/media/{go1,g1,cartpole_yam}/` | End-to-end trained policy rollouts (H.264 MP4s, GIFs, hero PNGs, 4-panel RGB/Depth/Normal/Seg videos, curves & JSON metrics) across 4 robot morphologies |
| **Setup, Smoke & Bench** | `sim_integration/setup_s5000_sim.sh`, `run_mjlab_s5000_smoke.py`, `bench_mjlab_s5000.py`, `SIM_COMPAT_AUDIT.md` | Turnkey isolated overlay venv installer (auto-installs prebuilt `.whl`), parity/PPO smoke & benchmarks |

---

## 2. Quick Start on MTT S5000

### 2.1 One-Command Setup (Installs Prebuilt Wheel in Seconds)

```bash
cd /path/to/s5000-sim-lab
bash sim_integration/setup_s5000_sim.sh
```

> Creates an isolated Python 3.10 overlay venv (reusing vendor `torch 2.11.0.post2` / `torch_musa` / `torchada 0.1.83` read-only via `.pth`), installs `mujoco==3.10.0`, `mujoco-warp==3.10.0.3`, `mjlab==1.5.3`, `rsl-rl-lib==5.4.0`, `viser==1.0.30`, `mjviser==0.0.14`, applies `mjlab-v1.5.3-musa-headless.patch`, and installs the prebuilt `warp-musa` wheel from `dist/`.
>
> **Rebuilding `warp-musa` from source** (optional):
> ```bash
> git clone https://github.com/NVIDIA/warp.git warp
> git -C warp checkout 0d981d2c
> git -C warp am ../sim_integration/patches/warp-musa/*.patch
> FORCE_BUILD=1 bash sim_integration/setup_s5000_sim.sh
> # Or build a clean redistributable wheel:
> bash sim_integration/packaging/build_warp_musa_wheel.sh
> ```

### 2.2 Single-GPU Parity & PPO Smoke (Zero `PYTHONPATH`)

```bash
MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable WARP_CACHE_PATH=/tmp/s5000-warp-cache \
LD_LIBRARY_PATH="/usr/local/musa/lib:${LD_LIBRARY_PATH:-}" \
  .venv-s5000-sim/bin/python sim_integration/run_mjlab_s5000_smoke.py --mode all
```

### 2.3 Multi-GPU (2 / 4 / 8 GPU) MCCL Distributed RL Training

```bash
# Option A: Turnkey fail-fast launcher (1, 2, 4, or 8 GPUs; default warp backend)
./sim_integration/distributed/launch_s5000_dist.sh \
  --gpus 0,1,2,3,4,5,6,7 \
  --python .venv-s5000-sim/bin/python \
  --warp-cache /tmp/s5000-warp-cache \
  -- Mjlab-Velocity-Flat-Unitree-G1 \
     --env.scene.num-envs 512 --agent.max-iterations 100 --agent.logger tensorboard

# Option A2: High-speed optional MuJoCo-Ektro physics backend (3.95×–4.65× faster G1 PPO)
./sim_integration/distributed/launch_s5000_dist.sh \
  --backend ektro --gpus 0,1,2,3 \
  --python .venv-s5000-ektro/bin/python \
  -- Mjlab-Velocity-Flat-Unitree-G1 \
     --env.scene.num-envs 512 --agent.max-iterations 100 --agent.logger tensorboard

# Option B: Standard MjLab CLI with built-in isolated multi-GPU spawner
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MJLAB_USE_MUSA=1 MUJOCO_GL=disable \
WARP_CACHE_PATH=/tmp/s5000-warp-cache LD_LIBRARY_PATH="/usr/local/musa/lib:${LD_LIBRARY_PATH:-}" \
  .venv-s5000-sim/bin/python -m mjlab.scripts.train Mjlab-Cartpole-Balance \
  --gpu-ids all --env.scene.num-envs 512 --agent.max-iterations 50 --agent.logger tensorboard
```

### 2.4 Zero-EGL Pure-GPU Batched Vision & LiDAR Verification

```bash
MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable WARP_CACHE_PATH=/tmp/s5000-warp-cache \
LD_LIBRARY_PATH="/usr/local/musa/lib:${LD_LIBRARY_PATH:-}" \
  .venv-s5000-sim/bin/python sim_integration/vision/verify_vision_s5000.py
```

### 2.5 Headless Remote 3D Browser Visualization (Viser / `mjviser`)

```bash
# On S5000 host:
MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable WARP_CACHE_PATH=/tmp/s5000-warp-cache \
  .venv-s5000-sim/bin/python sim_integration/packaging/run_viser_s5000.py \
  --task Mjlab-Velocity-Flat-Unitree-G1 --num-envs 16 --port 8085

# On your local laptop:
ssh -L 8085:127.0.0.1:8085 <user>@<s5000-host>
# Open http://localhost:8085 in your browser!
```

---

## 3. Verified Hardware Results (MTT S5000 `mp_31`, MUSA 5.2.0)

### 3.1 Physics Parity vs CPU MuJoCo (Neon Cold-Cache Verification)

| Model | DOFs / Meshes | Contacts | Max `qpos` Abs Error | Max `qvel` Abs Error | Status |
|---|---|---:|---:|---:|---|
| Cartpole (30 steps) | `nq=2, nv=2` / 0 | 30 | `5.15e-9` | `2.76e-7` | **PASS** |
| Humanoid (30 steps) | `nq=28, nv=27` / 0 | 30 | `1.03e-6` | `2.43e-5` | **PASS** |
| Unitree G1 (30 steps, `nconmax=128, njmax=256`) | `nq=36, nv=35` / **35** | 22 | `5.24e-7`–`2.17e-6` | `2.03e-5`–`7.30e-5` | **PASS** |
| 16-world Randomized Humanoid (30 steps) | 16 parallel worlds | 2,554 | `5.45e-6` | `3.79e-4` | **PASS** |
| 16-world Randomized Unitree G1 (30 steps) | 16 parallel worlds | 4,793 | `6.66e-6` | `7.01e-4` | **PASS** |
| **Soft-Body Flex (`multiflex.xml`, 20 steps)** | `nflex=3` (`collision_flex`) | — | **`1.65e-6`** | `2.07e-4` | **PASS** |
| **Unmodified YAM (`Mjlab-Lift-Cube-Yam`, 512 envs)** | default `BOX-BOX`/`CAPSULE-BOX` | `max_nacon=2189` | 350+ steps (`verify_cuda=True`) | **0 crashes** (`19.7 s` cold JIT, **15.1× faster**) | **PASS** |

### 3.2 Multi-GPU MCCL Scaling (1 → 2 → 4 → 8 MTT S5000 GPUs)

#### `Mjlab-Velocity-Flat-Unitree-G1` (29-DOF, 35 Meshes, 8 DR Fields, `512 envs/rank`, `decimation=4`, `[512,256,128]` MLP PPO)

| GPUs | Total Envs | Steady 5-Iter Time | Steady Env FPS | Steady Physics FPS | Speedup (Efficiency) | Cross-Rank Actor/Critic Diff |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 54.17 s | 1,134.1 | 4,536.6 | `1.00× (100.0%)` | `0.0 / 0.0` |
| 2 | 1,024 | 56.79 s | 2,163.8 | 8,655.4 | `1.91× (95.4%)` | `0.0 / 0.0` |
| 4 | 2,048 | 57.58 s | 4,268.3 | 17,073.1 | `3.76× (94.1%)` | `0.0 / 0.0` |
| **8** | **4,096** | **58.67 s** | **8,377.5** | **33,510.0** | **`7.39× (92.3%)`** | **`0.0 / 0.0`** |

#### `Mjlab-Cartpole-Balance` (`512 envs/rank`, `40 iters`, `solver_iterations=10`, PPO End-to-End)

| GPUs | Total Envs | Wall Time | Aggregate Env FPS | Aggregate Physics FPS | Eval Reward (`before → after`) | Cross-Rank Param Diff |
|---:|---:|---:|---:|---:|---|---:|
| 1 (`n=4096` step bench) | 4,096 | — | 53,258 | 266,291 | — | — |
| 2 (PPO) | 1,024 | 89.80 s | 10,947.3 | 54,736.4 | `0.0262 → 0.0323 (+23.3%)` | `0.0 / 0.0` |
| 4 (PPO) | 2,048 | 89.60 s | 21,942.3 | 109,711.5 | `0.0262 → 0.0500 (max)` | `0.0 / 0.0` |
| **8 (PPO)** | **4,096** | **89.31 s** | **44,030.7** | **220,153.7** | **`0.0262 → 0.0500 (max)`** | **`0.0 / 0.0`** |

### 3.3 Zero-EGL Pure-GPU Batched Vision & LiDAR (`MusaBatchCamera` Native `mp_31` Zero-Spill SMEM-BVH2)

- **Architecture** (`sim_integration/vision/musa_bvh_raycast.mu`, informed by [Hsch22/cycles_musa](https://github.com/Hsch22/cycles_musa)): Transposed shared-memory BVH traversal stack (`smem_stack[sp * 128 + threadIdx.x]`, **`priv = 0 B`**, `91–105` regs, `33.3%–41.7%` occupancy across all 6 kernels), 64B cache-line-aligned `PackedBVH2Node` + pre-edge `PackedTri` (393K Unitree G1 tris = `33.7 MB`, fits inside S5000's 60 MB L2), 2D `16×8` ray-coherent tiling, single-pass inline backface culling, and automatic Warp fallback.
- **CPU `mujoco.mj_ray` Geometric Ground-Truth Parity** (`nworld=8`, Cartpole + Unitree G1 35 meshes + non-square `48×80` + mixed primitives/meshes + LiDAR): **99.997%–100.000% Geom-ID match**, non-grazing depth error **`6.04e-6 m`–`2.94e-5 m`**, unit normal error `< 1.8e-7`.
- **Zero-Copy PyTorch `nn.Conv2d` + Adam on Shared MUSA Stream** (20 steps, zero host sync): `data_ptr() == wp_array.ptr`, **`stream_race_max_diff = 0.0`**, finite grads & weights updated.
- **Batched RGB-D + Normal + Seg + CHW & LiDAR Throughput (Single S5000, incl. live BVH refit)**:
  - **Unitree G1 (35 meshes, 393K tris) `64×64 @ B=256`**: **`118,896 FPS`** (`2.15 ms`, `487.0 MPix/s`) — **`25.6×`** vs v1 Warp (`4,639 FPS`) and **`7.86×`** vs v2 `0006`-optimized Warp (`17.07 ms`)!
  - **Unitree G1 (35 meshes) `128×128 @ B=256`**: **`26,208 FPS`** (`9.77 ms`, `429.4 MPix/s`) — **`25.7×`** vs v1 Warp (`1,020 FPS`) / **`7.33×`** vs v2 Warp!
  - **Cartpole (primitives) `64×64 @ B=256`**: **`786,502 FPS`** (`0.33 ms`, `3.22 GPix/s`, **`16.1×`** vs v1 Warp).
  - **LiDAR `spherical_16x16` (`B=512 × 256 rays`)**: **`1,055,670 scans/s`** (`270.3 MRays/s`, **`12.8×`**).

### 3.4 Photorealistic PBR Replicator Bridge (`sim_integration/replicator/`)

Two verified headless PBR backends consume the **exact same** `export_trajectory.py` bundle (supports `--backend warp|ektro`; RGB + metric Depth + exact MuJoCo `geom_id` Segmentation, zero Omniverse/OptiX/EGL):
- **Native `LambdaRender-Ektro 1.0.0` Multi-GPU Persistent Pool *(Recommended Fast Path, zero Blender / zero Docker)*** ([render_lambdarender.py](sim_integration/replicator/render_lambdarender.py), [benchmark_lambdarender_s5000.json](sim_integration/replicator/benchmark_lambdarender_s5000.json)):
  - **GPU ReLAX & ReLAX+TAA (`640×360 @ 2–4 spp`, contiguous per-GPU temporal chunks + 3 warmup frames, zero-disk `ffmpeg` H.264 MP4)**: **`18.102 fps`** (`4 spp` ReLAX, zero sky ghosting) / **`18.727 fps`** (`4 spp` ReLAX+TAA, `0.284 MiB` MP4) / **`18.904 fps`** (`2 spp` ReLAX+TAA) warm on 2× S5000 — **`1.61×–1.68×`** faster than `16 spp` OIDN and **`7.58×–7.92×`** faster than `cycles_musa` `N=1`.
  - **CPU OIDN (`640×360 @ 16 spp`)**: **`5.959 fps`** (1 GPU) → **`11.241 fps`** (2 GPUs warm, `94.3%` eff, **`0.00 s`** re-init, **`4.71×`** faster than `cycles_musa` `N=1`); `960×540 @ 64 spp + OIDN` hero frame in **`1.130 s`** (vs `2.03 s` for `cycles_musa`).
  - **Multi-View Per-Step BVH Reuse (`K=3` cameras: `main`, `elevated`, `front_close`)**: **`26.228 views/s`** on 2× S5000 (**`1.45×` / `+44.9%`** vs 3× separate passes, saving 96 redundant BVH refits across 48 steps).
  - **Native 3DGS Composition (`--bg-3dgs <scene.ply>`)**: True bidirectional ray-order depth occlusion between Unitree G1 and a 10,863-splat 3DGS scene (`981 px` foreground 3DGS bollard occluding robot leg with `100.00%` closer Z-Depth and `SEG_ID_3DGS = -2`, `0.000 mm` depth error on unoccluded robot pixels; **`8.49 fps`** at `4 spp` ReLAX+TAA on 2× S5000).
  - **Pixel Alignment & Ektro E2E**: **`99.9996%–100.0000%`** exact `geom_id` match on sampled frames 0 & 24 (`99.993%–100.0%` robot foreground; `1.0 μm` metric Z-Depth MAE); live R2S2R lighting/material randomization reconfigures in **`~241 ms`** with `100.0%` seg & `0.0 m` depth invariance; `export_trajectory.py --backend ektro` → `LambdaRender-Ektro` verified end-to-end (`15.04 fps`).
  - Verified samples: `g1_relax_taa_vs_oidn.png`, `g1_relax_taa_showcase.mp4`, `g1_multiview_3cam.png`, `g1_3dgs_composite.png`, `g1_lambdarender_beauty.png`, `g1_lambdarender_passes.png`, `g1_lambdarender_vs_fast.png`, `g1_lambdarender_showcase.mp4`.
- **Blender `cycles_musa` Fallback** ([render_cycles_musa.py](sim_integration/replicator/render_cycles_musa.py)):
  - **Unitree G1 (35 meshes) GPU vs CPU Cycles Parity (`640×360, 16 spp`)**: Raw RGB PSNR **`77.78 dB`**, OIDN RGB **`76.40 dB`**, 32-bit `IndexOB` exact match **`99.9996%`** (`230,399 / 230,400 px`), 32-bit Depth MAE **`1.0 μm`**.
  - **1× S5000 Multi-Process Scaling (`N=4`)**: **`2.645 steady FPS`** (`1.53×` vs 16T CPU) using **`5.83%` VRAM (`+4,778 MiB`)**; `960×540 @ 64 spp` hero frame in **`2.03 s`**.

### 3.5 Optional `MuJoCo-Ektro` High-Speed RL & Dexterous Hand Backend (`sim_integration/ektro/`)

Bridges Moore Threads `mujoco-ektro 3.10.0` / `ektro-lang 1.0.0` (bare-metal `uv pip` install via `dl.mthreads.com`, zero Docker) into `mjlab 1.5.3` + `rsl_rl` + multi-GPU MCCL + `MusaBatchCamera` with fixed-budget sparse Newton graph capture and parallel masked contact-list compaction (`912.9 ms → 44.5 ms` reset), while keeping `warp-musa` as the untouched default ([sim_integration/ektro/README.md](sim_integration/ektro/README.md), [benchmark_ektro_rl_s5000.json](sim_integration/ektro/benchmark_ektro_rl_s5000.json)):

| Benchmark (S5000 `mp_31`, same hyperparams & XML) | Baseline | **Optimized `MuJoCo-Ektro`** | Speedup | Verification |
|---|---:|---:|---:|---|
| **Unitree G1 PPO (1 GPU, 512 envs, 12 updates)** | `1,730.9` Warp / `4,857.0` Ektro v1 | **`6,833.4 env FPS`** (`27,334 phys`, `7,275` steady) | **`3.95×` vs Warp** (`+40.7%` vs v1) | Finite losses/weights, matching reward trajectory |
| **Unitree G1 PPO (4× S5000 MCCL, 2,048 envs, 12 updates)** | `5,734.1` Warp / `19,021.8` Ektro v1 | **`26,661.3 env FPS`** (`106,645 phys`, `28,830` steady) | **`4.65×` vs Warp** (`+40.2%` vs v1) | `actor/critic max_param_diff = 0.0`, `3.90×` 4-GPU scaling |
| **Unitree G1 PPO (8× S5000 MCCL, 4,096 envs, 12 updates)** | `8,377.5` Warp steady *(5-iter scaling ref, §3.2)* | **`49,170.8 env FPS`** (**`53,139.0` steady / `212,556` steady phys**) | **`6.34×` steady vs §3.2 Warp** | `actor/critic max_param_diff = 0.0`, `91.3%` 8-GPU steady eff |
| **24-DOF Shadow Hand Active-Contact Block Sim (`n=512 / 4,096`)** | `13,854 / 64,928 phys FPS` (Warp) | **`144,076 / 457,125 phys FPS`** | **`10.40× / 7.04×`** | Exact step-by-step CPU contact-pair parity (`8.92` active digit contacts/world, `4.80e-6` qpos err) |
| **24-DOF Shadow Hand Active-Contact Block PPO (1 GPU, 512 envs)** | `3,035.7 env FPS` (Warp) | **`14,326.9 env FPS`** (`57,308 phys`) | **`4.72×`** | Deterministic eval reward `0.439 → 0.563`, ≥2 contacting digits on all `589,824` world steps |
| **24-DOF Shadow Hand Free-Motion Sim (`n=512 / 4,096`)** | `14,170 / 63,244 phys FPS` (Warp) | **`222,823 / 802,548 phys FPS`** | **`15.72× / 12.69×`** | `1.69e-8` max `qpos` diff vs CPU MuJoCo (`0` contacts) |
| **G1 `MusaBatchCamera` Zero-Copy Visual Interop (`64×64 × 4`)** | — | **`16,384 / 16,384 px` (`100%`)** | — | **`0.80 μm`** mean depth error vs CPU `mj_ray`, matching Ektro/Torch/Warp pointers |

### 3.6 Multi-Morphology End-to-End RL Showcase (`sim_integration/media/`)

All rollouts below were trained natively on MTT S5000 and rendered 100% headlessly via `MusaBatchCamera` (zero EGL/Vulkan):

| Robot / Task | GPUs & Scale | Throughput | Eval / Policy Outcome | Media Assets |
|---|---|---:|---|---|
| **Unitree Go1** (`Mjlab-Velocity-Flat-Unitree-Go1`, 12-DOF) | 2× S5000 MCCL · `1,024 envs × 200 iters` (`4.92M steps`) | **2,678 env FPS** (`10,712 phys FPS`) | Train reward `-0.058 → +47.452`, ep len `8.4 → 924.9/1000`; forward trot **`vx = +0.770 m/s`** tracking `0.85 m/s`, **0 falls** | `sim_integration/media/go1/` (`before_after.mp4`, `4panel_vision.mp4`, `preview.gif`, curve & JSON) |
| **Unitree G1** (`Mjlab-Velocity-Flat-Unitree-G1`, 29-DOF) | 4× S5000 MCCL · `2,048 envs × 500 iters` (`24.58M steps`) | **5,955.4 env FPS** (`23,821.4 phys FPS` with mempool off, **+39.5%**) | Forward-cmd eval reward `+3.519 → +21.925` (`6.2×`), **0 falls / 250 steps** (stable disturbance-resistant standing at iter 500; walking gait requires longer 1,200–2,500+ iter horizon) | `sim_integration/media/g1/` (`before_after.mp4`, `4panel_vision.mp4`, `preview.gif`, curve & JSON) |
| **Cartpole Balance & Swingup** (`Mjlab-Cartpole-{Balance,Swingup}`) | 1× S5000 · `1,024 envs × 100/180 iters` | **11,626 / 11,402 env FPS** | Balance: `0.0171 → 0.0500` (**99.98%** of max); Swingup: `0.00034 → 0.04304` (**127.5×**, full swing-up & balance) | `sim_integration/media/cartpole_yam/` |
| **YAM 6-DOF Manipulator** (`Mjlab-Lift-Cube-Yam`) | 1× S5000 · `512 envs × 220 iters` (`2.70M steps`) | **3,471.5 env FPS** | Eval reward `0.0102 → 0.0205` (**2.01×**; train `-0.0049 → +0.0204`), reaches & tracks cube smoothly (reaching phase; analytic `SPHERE-BOX` fingertip contact config) | `sim_integration/media/cartpole_yam/yam_lift_cube_*` |

### 3.7 Prebuilt Wheel & Headless Viser 3D Viewer

- **Wheel (`8.96 MiB`, `SHA-256: dbf53500071f0c9b77415732af9814d759fae22cea43d4b1ce2825f495157839`)**: Fresh-venv `env -u PYTHONPATH -u LD_LIBRARY_PATH` `pip check` zero missing `warp-lang`, 701 `RECORD` entries verified, `0` stray `.o`/`.a`/`.pyc`, cold JIT `saxpy` + `cuBQL` `wp.Mesh` + unmodified YAM + `collision_flex` + 3-model rigid parity PASS. *(When upgrading from an older wheel, clear `WARP_CACHE_PATH` so the new `0006` compiler flags take effect.)*
- **Headless Viser (`mjviser`)**: Verified on `Mjlab-Velocity-Flat-Unitree-G1` (`35 meshes`, `42` mesh groups / `768` instances @ 16 envs) and `Cartpole` — binds `127.0.0.1` by default, serves HTTP 200 Viser frontend, streams live GPU poses cleanly with zero EGL/X11.

---

## 4. Production Tips & Known Limitations (MUSA 5.2.0 / `5.2.0-server`)

1. **Long-run stability & +39.5% speedup — disable Warp MUSA mempools**: Set `wp.config.enable_mempools_at_init = False` (or `wp.set_mempool_enabled(dev, False)`) before `wp.init()` for 200–500+ iteration RL runs. On MUSA 5.2.0 this eliminates `musaMallocAsync` host/VRAM growth (~35 MB/iter) and boosts 4-GPU Unitree G1 steady throughput from `4,268` to **`5,955.4 env FPS`**.
2. **Clear `WARP_CACHE_PATH` after upgrading `warp-musa`**: Patch `0006` (`-mllvm -mtgpu-early-inline-all=false -mllvm -simplifycfg-hoist-common=false -mllvm -mtgpu-max-attr-reg=8` + MUSA device `always_inline`) fixes BOTH the unmodified YAM `ccd_kernel` Error 700 (`15.1×` faster cold JIT) and the `collision_flex` soft-body compiler hang (`26.9 s` cold compile, `1.65e-6` parity). Clear any stale `WARP_CACHE_PATH` from earlier wheels to guarantee recompilation with the new flags.
3. **Large MUSA Graph replay throughput**: `wp.ScopedCapture(force_module_load=False)` captures and replays bit-exactly (`0.0` diff vs eager), but large `mjwarp.step` graphs replay ~4.2× slower than eager dispatch on MUSA 5.2; `mjlab` therefore keeps `use_cuda_graph = False` and `graph_conditional = False` by default.
4. **Headless server image**: MUSA `5.2.0-server` ships without EGL/Vulkan ICD — use `MUJOCO_GL=disable` with `MusaBatchCamera` (pure MUSA Compute vision), `sim_integration/replicator/` (`cycles_musa` photorealistic PBR), and `run_viser_s5000.py` (remote browser 3D visualization).
5. **Python 3.10 vendor Torch lock**: Tied to `mujoco==3.10.0`, `mujoco-warp==3.10.0.3`, `mjlab==1.5.3`, `rsl-rl-lib==5.4.0`, `numpy==1.26.4` until a Python 3.11 `torch_musa` wheel is available.
6. **CPU JIT**: Built with `--no-standalone` (GPU MUSA JIT enabled; `warp-clang` CPU kernel JIT omitted).
