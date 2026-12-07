# S5000 Native Robotics Simulation & RL Platform (`warp-musa` → `mujoco_warp` → `mjlab`)

Full-featured open-source GPU robotics simulation, batched zero-EGL vision rendering, multi-GPU MCCL RL training, and remote 3D visualization platform on **Moore Threads MTT S5000 (`mp_31`, MUSA 5.2.0)** — built without closed-source NVIDIA Omniverse/OptiX/PhysX binaries.

- **Technical Deep-Dive Blog (EN / ZH / Brief)**: [GPU Robotics Simulation & RL on MTT S5000](https://ravenembodied-blog.chengpy23.workers.dev/posts/gpu-robotics-sim-mtt-s5000)
- **CNGPU Ecosystem**: Companion robotics simulation & RL stack to [cngpu/s5000-infra](https://github.com/cngpu/s5000-infra) (LLM inference & training infra on MTT S5000)
- **Independent Adversarial Sign-Off (cold JIT cache, isolated S5000 GPUs)**: **`PASS (Sign-Off)`** across Core Stack (`warp-musa` + `mujoco_warp` + `mjlab` + `rsl_rl`) and Platform Tracks 1 / 2 / 3 (Zero-EGL Batched Vision + 8-GPU MCCL Distributed RL + Prebuilt `.whl` & Headless Viser 3D).

---

## 1. Deliverable Layout

| Component | Path | Purpose |
|---|---|---|
| **Prebuilt `warp-musa` Wheel** | `dist/warp_lang-1.21.0.dev0+musa52.mp31-py3-none-manylinux_2_35_x86_64.whl` | **8.52 MiB** zero-compile wheel (`RUNPATH=[$ORIGIN:/usr/local/musa/lib]`, 113 JIT headers, 0 stray `.o`, SHA-256 `a56ad240...`) |
| **`warp-musa` Patch Series** | `sim_integration/patches/warp-musa/0001..0005*.patch` | Clean 5-commit `git format-patch` series for upstream `NVIDIA/warp @ 0d981d2c` (`libmusa.so` + `libmtrtc.so` FatBin JIT + `mcc` fallback + `torch_musa`/`torchada` zero-copy) |
| **MjLab MUSA Patch (1..8 GPU)** | `sim_integration/patches/mjlab-v1.5.3-musa-headless.patch` | Headless MUSA + multi-GPU MCCL patch for `mjlab 1.5.3` (zero-fuzz dry-run verified) |
| **Track 1: Pure-GPU Batch Vision** | `sim_integration/vision/musa_batch_camera.py`, `verify_vision_s5000.py`, `samples/*.png` | Zero-EGL `MusaBatchCamera` + `MusaLidarSensor` + `MjlabVisionWrapper` (`depth`, `normal`, `seg_geom_id`, `rgb`, `rgbd_chw` zero-copy PyTorch tensors) |
| **Track 2: Multi-GPU MCCL RL** | `sim_integration/distributed/launch_s5000_dist.sh`, `verify_dist_rl_s5000.py` | 1/2/4/8-GPU fail-fast MCCL launcher + sync/convergence/scaling verification suite |
| **Track 3: Packaging & Viser 3D** | `sim_integration/packaging/build_warp_musa_wheel.sh`, `run_viser_s5000.py`, `verify_viser_s5000.py` | Reproducible wheel builder + headless remote Viser (`mjviser`) 3D browser viewer |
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
# Option A: Turnkey fail-fast launcher (1, 2, 4, or 8 GPUs)
./sim_integration/distributed/launch_s5000_dist.sh \
  --gpus 0,1,2,3,4,5,6,7 \
  --python .venv-s5000-sim/bin/python \
  --warp-cache /tmp/s5000-warp-cache \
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
| Humanoid (30 steps) | `nq=28, nv=27` / 0 | 30 | `1.16e-6` | `2.43e-5` | **PASS** |
| Unitree G1 (30 steps, `nconmax=128, njmax=256`) | `nq=36, nv=35` / **35** | 22 | `5.55e-7`–`4.50e-6` | `2.22e-5`–`1.37e-4` | **PASS** |
| 16-world Randomized Humanoid (30 steps) | 16 parallel worlds | 2,554 | `5.45e-6` | `3.79e-4` | **PASS** |
| 16-world Randomized Unitree G1 (30 steps) | 16 parallel worlds | 4,793 | `6.66e-6` | `7.01e-4` | **PASS** |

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

### 3.3 Zero-EGL Pure-GPU Batched Vision & LiDAR (`MusaBatchCamera` on S5000)

- **CPU `mujoco.mj_ray` Geometric Ground-Truth Parity** (`nworld=8`, Cartpole + Unitree G1 35 meshes + non-square `48×80` Neon adversarial check): **100.000% Geom-ID exact match**, non-grazing depth error **`9.56e-6 m`–`2.61e-5 m`**, unit normal error `< 1.8e-7`.
- **Zero-Copy PyTorch `nn.Conv2d` + Adam on Shared MUSA Stream** (20 steps, zero host sync): `data_ptr() == wp_array.ptr`, **`stream_race_max_diff = 0.0`**, finite grads & weights updated.
- **Batched RGB-D + Normal + Seg + CHW Throughput (Single S5000, incl. live BVH refit)**:
  - **Unitree G1 (35 meshes)**: `64×64` @ `n=256` → **4,630.5 FPS** (`19.0 MPix/s`); `128×128` @ `n=256` → **1,016.8 FPS**.
  - **Cartpole (primitives)**: `64×64` @ `n=256` → **47,990.7 FPS** (`196.6 MPix/s`).
- Rendered Unitree G1 sample PNGs saved under `sim_integration/vision/samples/` (`g1_rgb.png`, `g1_depth.png`, `g1_normal.png`, `g1_segmentation.png`, plus ego-centric `g1_ego_*.png`).

### 3.4 Multi-Morphology End-to-End RL Showcase (`sim_integration/media/`)

All rollouts below were trained natively on MTT S5000 and rendered 100% headlessly via `MusaBatchCamera` (zero EGL/Vulkan):

| Robot / Task | GPUs & Scale | Throughput | Eval / Policy Outcome | Media Assets |
|---|---|---:|---|---|
| **Unitree Go1** (`Mjlab-Velocity-Flat-Unitree-Go1`, 12-DOF) | 2× S5000 MCCL · `1,024 envs × 200 iters` (`4.92M steps`) | **2,678 env FPS** (`10,712 phys FPS`) | Train reward `-0.058 → +47.452`, ep len `8.4 → 924.9/1000`; forward trot **`vx = +0.770 m/s`** tracking `0.85 m/s`, **0 falls** | `sim_integration/media/go1/` (`before_after.mp4`, `4panel_vision.mp4`, `preview.gif`, curve & JSON) |
| **Unitree G1** (`Mjlab-Velocity-Flat-Unitree-G1`, 29-DOF) | 4× S5000 MCCL · `2,048 envs × 500 iters` (`24.58M steps`) | **5,955.4 env FPS** (`23,821.4 phys FPS` with mempool off, **+39.5%**) | Forward-cmd eval reward `+3.519 → +21.925` (`6.2×`), **0 falls / 250 steps** (stable disturbance-resistant standing at iter 500; walking gait requires longer 1,200–2,500+ iter horizon) | `sim_integration/media/g1/` (`before_after.mp4`, `4panel_vision.mp4`, `preview.gif`, curve & JSON) |
| **Cartpole Balance & Swingup** (`Mjlab-Cartpole-{Balance,Swingup}`) | 1× S5000 · `1,024 envs × 100/180 iters` | **11,626 / 11,402 env FPS** | Balance: `0.0171 → 0.0500` (**99.98%** of max); Swingup: `0.00034 → 0.04304` (**127.5×**, full swing-up & balance) | `sim_integration/media/cartpole_yam/` |
| **YAM 6-DOF Manipulator** (`Mjlab-Lift-Cube-Yam`) | 1× S5000 · `512 envs × 220 iters` (`2.70M steps`) | **3,471.5 env FPS** | Eval reward `0.0102 → 0.0205` (**2.01×**; train `-0.0049 → +0.0204`), reaches & tracks cube smoothly (reaching phase; analytic `SPHERE-BOX` fingertip contact config) | `sim_integration/media/cartpole_yam/yam_lift_cube_*` |

### 3.5 Prebuilt Wheel & Headless Viser 3D Viewer

- **Wheel (`8.52 MiB`, `SHA-256: a56ad24023ca14576cefe23d0cae96d591770da76efd74894990abe585e5f2b5`)**: Fresh-venv `env -u PYTHONPATH -u LD_LIBRARY_PATH` `pip check` zero missing `warp-lang`, cold JIT `saxpy` + `cuBQL` `wp.Mesh` + 3-model physics parity PASS.
- **Headless Viser (`mjviser`)**: Verified on `Mjlab-Velocity-Flat-Unitree-G1` (`35 meshes`, `42` mesh groups / `768` instances @ 16 envs) and `Cartpole` — binds `127.0.0.1` by default, serves HTTP 200 Viser frontend, streams live GPU poses cleanly with zero EGL/X11.

---

## 4. Production Tips & Known Limitations (MUSA 5.2.0 / `5.2.0-server`)

1. **Long-run stability & +39.5% speedup — disable Warp MUSA mempools**: Set `wp.config.enable_mempools_at_init = False` (or `wp.set_mempool_enabled(dev, False)`) before `wp.init()` for 200–500+ iteration RL runs. On MUSA 5.2.0 this eliminates `musaMallocAsync` host/VRAM growth (~35 MB/iter) and boosts 4-GPU Unitree G1 steady throughput from `4,268` to **`5,955.4 env FPS`**.
2. **Soft-body `collision_flex` compiler hang**: MUSA 5.2 `mtcc`/`libmtrtc.so` (LLVM 14 backend) hangs compiling `mujoco_warp._src.collision_flex`. Rigid-body simulation and all Cartpole / Humanoid / Unitree Go1 & G1 / YAM RL & vision workflows do not invoke `collision_flex` and are unaffected.
3. **YAM `ccd_kernel` `BOX-BOX`/`CAPSULE-BOX` intermittent Error 700**: In `Mjlab-Lift-Cube-Yam`, non-fingertip `BOX-BOX`/`CAPSULE-BOX` pairs against the cube can trigger intermittent `CUDA error 700` inside `mujoco_warp`'s `ccd_kernel` on MUSA 5.2. Retaining analytic `SPHERE-BOX` contacts on the 12 fingertip spheres plus arm-ground analytic contacts runs 220+ iterations with zero crashes.
4. **Large MUSA Graph replay throughput**: `wp.ScopedCapture(force_module_load=False)` captures and replays bit-exactly (`0.0` diff vs eager), but large `mjwarp.step` graphs replay ~4.2× slower than eager dispatch on MUSA 5.2; `mjlab` therefore keeps `use_cuda_graph = False` and `graph_conditional = False` by default.
5. **Headless server image**: MUSA `5.2.0-server` ships without EGL/Vulkan ICD — use `MUJOCO_GL=disable` with `MusaBatchCamera` (pure MUSA Compute vision) and `run_viser_s5000.py` (remote browser 3D visualization).
6. **Python 3.10 vendor Torch lock**: Tied to `mujoco==3.10.0`, `mujoco-warp==3.10.0.3`, `mjlab==1.5.3`, `rsl-rl-lib==5.4.0`, `numpy==1.26.4` until a Python 3.11 `torch_musa` wheel is available.
7. **CPU JIT**: Built with `--no-standalone` (GPU MUSA JIT enabled; `warp-clang` CPU kernel JIT omitted).
