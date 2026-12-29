# MuJoCo-Ektro on MTT S5000

This optional provider runs physics on MuJoCo-Ektro 3.10.0 and ektro-lang 1.0.0. It targets headless mjlab 1.5.3, rsl-rl-lib 5.4.0 and MUSA 5.2.0 on `mp_31`. The existing Warp provider stays the default. Importing `sim_integration.ektro` alone changes nothing.

## Install

Run from the repository root on a host with `uv`, Python 3.10, `patch`, the MUSA toolkit, the repository's mp_31 Warp wheel in `dist/` and the vendor PyTorch environment. The tested vendor stack was torch and torch_musa 2.11.0.post2 with torchada 0.1.83. Use a fresh directory for each install.

```bash
export VENV_DIR="$PWD/.venv-s5000-ektro"
export XDG_CACHE_HOME="$PWD/.cache-s5000-ektro"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp"
export PYTHONDONTWRITEBYTECODE=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export MUSA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
export MJLAB_USE_MUSA=1 MUJOCO_GL=disable
export LD_LIBRARY_PATH="/usr/local/musa/lib:${LD_LIBRARY_PATH:-}"
bash sim_integration/ektro/setup_s5000_ektro.sh
source "$VENV_DIR/bin/activate"
```

Override `VENDOR_VENV`, `PYTHON310` or `WARP_WHEEL` to select different paths. The script installs the Ektro wheels from the Moore Threads index and applies the existing headless patch to the overlay only. Its `.pth` exposes the vendor and system libraries after the overlay packages. It relies on the vendor image for dependencies such as SciPy and imageio-ffmpeg. The Gymnasium Robotics wheel provides XML and mesh assets only. TVM's optional DLPack extension is unrelated to the Ektro–Torch DLPack path.

## Use with mjlab

Call the installer once per worker before constructing environments. It replaces the `Simulation` constructor reference in `mjlab.envs.manager_based_rl_env` for that process. Direct users can instantiate the returned class with mjlab's standard simulation arguments. `mjlab.sim.Simulation` itself remains Warp. Use separate processes for A/B runs.

```python
from sim_integration.ektro import install_mjlab_ektro_backend

EktroSimulation = install_mjlab_ektro_backend()

import torch
import warp as wp
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sim.sim_data import _musa_torch_stream
from mjlab.tasks.registry import load_env_cfg
from sim_integration.vision.musa_batch_camera import MusaBatchCamera

torch.cuda.set_device(0)  # First visible MUSA GPU
wp.init()
dev = wp.get_device("cuda:0")
with wp.ScopedDevice(dev), torch.cuda.stream(_musa_torch_stream(dev)):
    cfg = load_env_cfg("Mjlab-Velocity-Flat-Unitree-G1")
    cfg.scene.num_envs = 16
    env = ManagerBasedRlEnv(cfg=cfg, device=dev.alias)
    try:
        env.reset()
        sim = env.sim
        camera = MusaBatchCamera(sim.mj_model, sim.num_envs, device=dev)
        model, poses = sim.camera_inputs()
        frame = camera.render(model, poses)
        print(sim.use_cuda_graph, sim.data.geom_xpos.shape, frame.rgbd_chw.shape)
    finally:
        env.close()
```

- `sim.data` and `sim.model` cache live PyTorch views. Mutate fields in place. The raw `sim.wp_data` and `sim.wp_model` attributes refer to Ektro objects in this subclass. Model expansion uses Ektro batch sizes and recaptures graphs. Reacquire views of expanded fields.
- Ektro caches solver, transmission and integration buffers by simulation data. The adapter first steps, resets and forwards outside capture so recapture cannot invalidate those buffers. It captures step, forward and masked reset separately. Solver graph selection is described below. Capture failure emits a warning and selects eager Ektro. Set `MJLAB_EKTRO_GRAPH=0` to force eager execution.
- Keep Torch and Warp on the same stream as above. Each physics call, including a single uninterrupted `step_n()` batch, waits for Torch input and synchronizes Ektro output because Ektro 1.0 exposes no external MUSA stream. Warp handles the G1 foot rays and camera BVH. `camera_inputs()` reuses Warp metadata and aliases Ektro arrays through DLPack and `wp.from_torch`. Keep the simulation alive. After direct physics steps call `sim.forward()` before rendering current poses. The managed environment already does this.
- Supported scope is headless rigid-body tasks with standard tensor actions, contact sensors and terrain rays. Per-world mesh variants and mjlab's built-in camera context are unsupported. Use `MusaBatchCamera` for vision. Warp-specific differential IK and other consumers requiring raw Warp physics structs are outside this adapter.

## Reproduce

Run from the repository root in the activated environment. The launcher gives each worker its own visible GPU and sets local rank 0. Global rank selects the seed and MCCL rank. Only global rank 0 prints the final JSON or writes the optional `--output` file. The first invocation can spend several minutes compiling kernels.

```bash
set -e
bench() {
    local cards="$1" backend="$2" test="$3" updates="$4"
    shift 4
    bash sim_integration/distributed/launch_s5000_dist.sh --gpus "$cards" -- \
        -m sim_integration.ektro.verify_ektro_rl_s5000 --backend "$backend" \
        --test "$test" --count 512 --iterations "$updates" "$@"
}
bench 0 ektro unit 2
bench 0 ektro parity 2
bench 0 ektro vision 2
for engine in warp ektro; do
    bench 0 "$engine" hand 6
    bench 0 "$engine" hand-state 6
    bench 0 "$engine" hand-ppo 6
    bench 0 "$engine" hand-contact 12 --output "$engine-contact.json"
    bench 0 "$engine" hand-contact-ppo 12 --output "$engine-block-ppo.json"
done
for cards in 0 0,1,2,3; do
    MJLAB_EKTRO_CONDITIONAL=1 MJLAB_EKTRO_PARALLEL_RESET=0 \
        bench "$cards" ektro g1 12 --output "before-$cards.json"
    bench "$cards" ektro g1 12 --output "after-$cards.json"
done
for task in g1 hand-ppo; do
    MJLAB_EKTRO_CONDITIONAL=1 MJLAB_EKTRO_PARALLEL_RESET=0 MJLAB_EKTRO_BATCH_STEPS=0 \
        bench 0 ektro "$task" 5 --profile --output "$task-before-profile.json"
    bench 0 ektro "$task" 5 --profile --output "$task-after-profile.json"
done
```

For an eight-card allocation, run `bench 0,1,2,3,4,5,6,7 ektro g1 12 --output g1-8.json`. The verifier sizes reductions, observation comparisons and weight gathers from `WORLD_SIZE` (verified up to 8× S5000 below).

## Timing and validation

The [measurement file](benchmark_ektro_rl_s5000.json) retains per-run rewards, losses/weight checks, device IDs, memory, profiles, tuning samples and the previous campaign. Only compare matched runs. Setup, the deterministic evaluations and post-run checks are outside the training timer. Wall time spans synchronized `runner.learn()`, including the first update and MCCL broadcast. Steady rates exclude the first update. Device memory is total minus free after timing, including other allocations. Torch peaks cover only the Torch allocator.

Each PPO update collects 24 policy transitions per environment, with 512 environments per rank and four physics steps per transition. Env FPS counts aggregate transitions, physics FPS counts aggregate world steps. All training uses seed 42 plus global rank. The harness requires finite rewards, losses and weights, changed actor weights, and for MCCL, distinct initial observations and exact final actor and critic agreement. G1 retains its standard 512/256/128 networks, foot rays, randomization, actuators and managers. The hand tasks use the 64/64 Cartpole PPO configuration with task-specific observations, rewards and all 20 actuators.

## G1 optimization

On the S5000, the sparse Newton solver spends substantial time dispatching conditional child graphs. With at most ten iterations the bridge now captures the fixed budget. Ektro masks converged worlds. The solver, tolerance, maximum iterations, collision filtering and contact capacities are unchanged. Dense and longer solves default to conditional replay. Override with `MJLAB_EKTRO_CONDITIONAL=0` or `1`.

MuJoCo-Ektro 3.10.0 uses a single GPU lane to compact the packed contact list on a masked reset. The bridge captures a parallel prefix sum, updates reverse constraint IDs with one writer per constraint, and scatters each column from a separate snapshot so overlapping rows cannot race. It passes a shallow data view with zero contact capacity to the remaining stock masked reset kernels. Data addresses and contact order stay unchanged. This path defaults on for batches of at least 512 worlds with sparse Jacobians or multiple trees. Use `MJLAB_EKTRO_PARALLEL_RESET=0` for the serial reference, or `1` to force the parallel capture attempt. Failed capture of the optimized reset falls back to the stock reset graph.

The two G1 runs for each allocation used warm kernel caches, separate processes and 12 updates each. The baseline flags above restore the original solver and reset paths.

| GPUs | Path | Wall s | Env FPS | Physics FPS | Steady Env FPS | Env FPS gain |
|---|---|---:|---:|---:|---:|---:|
| 0 | Original | 30.3596 | 4,856.99 | 19,427.94 | 5,037.81 | |
| 0 | Optimized | 21.5788 | 6,833.38 | 27,333.53 | 7,274.75 | 40.69% |
| 0–3 | Original | 31.0078 | 19,021.79 | 76,087.16 | 20,050.95 | |
| 0–3 | Optimized | 22.1228 | 26,661.33 | 106,645.34 | 28,830.44 | 40.16% |
| 0–7 | Optimized (8× MCCL, 4,096 envs) | 23.9908 | 49,170.76 | 196,683.04 | 53,138.97 | 7.20× vs 1-GPU (91.3% steady eff) |

Four cards delivered 3.90× the optimized one-card rate, and eight cards delivered 7.20× overall (7.30× / 91.3% steady scaling efficiency, 212,556 steady physics FPS across 4,096 parallel Unitree G1 humanoids; GPUs 4–7 had an unrelated ~6,723 MiB co-resident process while `torch_peak_mib` stayed identical at 77.09 MiB on all 8 ranks). All MCCL runs had maximum actor and critic parameter differences of 0 across ranks. The optimized four-card mean step reward went from −0.10593 to −0.11317, and the eight-card run went from −0.10566 to −0.10559. These short runs test throughput and synchronization. They do not establish convergence.

### Profile

GPU 0, 512 worlds, five updates per column in a warm process. Values are inclusive host wall milliseconds from a separate instrumented run. Nested rows overlap. The profiler adds no GPU fences, so the waits include queued device work. The JSON also records call counts and exclusive times. The free-hand reward arithmetic is part of the environment step. The hand task has no mjlab managers or forward pass.

| Operation | G1 before | G1 after | Free hand before | Free hand after |
|---|---:|---:|---:|---:|
| Training + barriers | 11600.31 | 8206.93 | 3530.84 | 3401.22 |
| Environment step | 10606.46 | 7212.21 | 2771.56 | 2681.72 |
| Physics step or batch | 5953.56 | 3968.33 | 2632.03 | 2544.12 |
| ↳ Torch current stream + wait | 12.85 | 12.61 | 7.71 | 3.50 |
| ↳ Ektro graph launch | 22.09 | 23.42 | 14.02 | 10.66 |
| ↳ Ektro synchronize | 5905.04 | 3918.78 | 2599.02 | 2526.55 |
| ↳ NaN guard entry + exit | 2.09 | 2.07 | 1.65 | — |
| Forward | 1474.48 | 981.11 | — | — |
| ↳ Torch current stream + wait | 4.49 | 4.22 | — | — |
| ↳ Graph launch | 5.65 | 6.58 | — | — |
| ↳ Ektro synchronize | 1462.33 | 968.23 | — | — |
| Masked reset | 912.86 | 44.47 | 74.35 | 74.52 |
| ↳ Torch current stream + wait | 5.35 | 5.39 | 7.23 | 7.15 |
| ↳ Graph launch | 3.71 | 3.93 | 1.92 | 2.70 |
| ↳ Ektro synchronize | 894.18 | 25.49 | 52.83 | 52.38 |
| Sensing | 256.33 | 254.19 | — | — |
| Apply actions | 24.97 | 24.67 | — | — |
| Actuator controls | 31.82 | 31.07 | — | — |
| Scene update | 241.03 | 232.62 | — | — |
| Observations | 198.86 | 200.56 | 10.55 | 10.28 |
| Reward manager | 581.52 | 574.59 | — | — |
| Command manager | 181.70 | 176.69 | — | — |
| Events | 263.92 | 255.33 | — | — |
| Terminations | 54.35 | 43.65 | — | — |
| Policy act | 123.51 | 123.09 | 99.67 | 99.73 |
| PPO update | 687.24 | 690.86 | 560.32 | 523.02 |

Both G1 profiles had 480 steps, 120 forward calls and 94 masked resets. Reset time fell from 912.86 to 44.47 ms. Solver graph selection reduced time in the step and forward waits. Torch waits and disabled NaN checks were a small fraction of the total. Field expansion occurs during setup and cached tensor views remain in place.

G1 runs Torch operations between substeps and between reset and forward. Each transition across runtimes retains both fences. An external stream argument is unsupported by Ektro 1.0. A producer flag cannot detect writes through cached Torch aliases. The free-motion hand alone uses `sim.step_n(4)` for four consecutive graph launches bounded by one pair of fences. With NaN monitoring enabled or without a step graph this method calls the ordinary guarded step each time. Set `MJLAB_EKTRO_BATCH_STEPS=0` in the harness to measure the original free-hand loop. The contact task reads the contact buffer after every physics step.

### Option checks

These isolated timings are medians in milliseconds. The JSON includes individual samples. G1 forward used 512 worlds after eight zero-action policy steps and 11,838 contacts, with three groups of 60 calls after warmup. Eager used three calls per group. Hand timings used three 64-step groups following eight warmup steps.

| Operation | Reference ms | Alternative ms | Decision |
|---|---:|---:|---|
| G1 forward | Conditional 11.315 | Fixed 7.575 | Fixed budget for short sparse Newton solves |
| G1 forward | Conditional 11.315 | Eager 13.980 | Retain graph replay |
| G1 broadphase | NXN 11.315 | SAP tile 30.394 | Retain NXN |
| G1 filters | Plane, sphere, OBB 11.315 | AABB replacing OBB 11.407, omitting OBB 11.545 | Keep default filters |
| G1 sensing | Eager 2.138 | Warp capture 1.808 | Left unchanged. This required compiling unrelated Warp modules for a small share of PPO wall time |
| Block step | Conditional 3.322 | Fixed 4.392 | Conditional |
| Free-hand step | Conditional 2.387 | Fixed 3.310 | Conditional |
| Four free-hand steps | Separate 9.272 | One fence pair 8.890, fused graph 8.917 | Reuse the existing step graph |
| G1 reset | Serial 3.885 | Parallel 0.374 | Parallel |
| Block reset | Serial 1.818 | Parallel 0.375 | Parallel |
| Free-hand reset, zero contacts | Serial 0.263 | Parallel 0.374 | Serial |

Reset timings used three groups of 100 repeated resets of every 97th world after warmup. The surviving lists held 11,705 G1 or 5,060 block contacts. A reset that moves contacts can be more expensive than this repeated mask. With 512 block worlds, the default `EKTRO_MUSA_WHILE_GUARD=auto` measured 3.270 and 3.298 ms per physics-only step on either side of a forced guard run at 3.307 ms. Leave the driver probe enabled. Kernel cache flags affect compilation and are unchanged.

## Shadow Hand with active block contact

The asset is Gymnasium Robotics 1.4.2 `hand/manipulate_block.xml`. Only the visual target body and its spare free joint are removed. The 24-DOF hand closes around a gravity-loaded 50 mm cube with its original free joint, friction, density and geometry. The model has 31 positions and 30 velocities. CPU MuJoCo 3.10.0, Ektro and Warp all use 2 ms implicitfast steps, pyramidal friction, 20 Newton iterations and disabled MULTICCD, NATIVECCD and island splitting. GPU buffers allow 64 contacts and 256 constraints per world.

The CPU closes the hand for 45 steps from a specified pose. Every engine then starts from the same float32 positions, velocities and closing controls with cleared solver warm starts. The 72-step replay checks all four worlds at every step. Sorted geometry pairs including duplicates matched CPU exactly, with 7–10 active contacts per world and four distinct digits throughout. The cube moved 7.52 mm. Maximum absolute errors were 4.802e−6 in qpos and 5.972e−5 in qvel for Ektro, and 5.564e−6 and 7.153e−5 for Warp. The limits are 0.001 and 0.05 respectively.

**Collision limitation.** In a separate palm-supported pose CPU detected 10 contacts and Ektro detected 7. The 3.10.0 box–box primitive handles axis-aligned boxes only. This pinch exercises capsule–box contacts without relying on a rotated palm box. The results do not establish general palm-supported contact parity.

The timed loop includes per-step contact monitoring on the shared Warp/Torch stream for both engines. A digit counts only when its collision geometry touches the cube and has an active constraint address. The monitor checks the valid `nacon` prefix and tracks the minimum number of distinct digits over every world and step. Floor and self-contacts cannot satisfy this check. Rates cover 64 steps after eight warmups on GPU 0.

| Worlds | Active digit contacts/world | Warp physics FPS | Ektro physics FPS | Speedup | Warp / Ektro MiB |
|---:|---:|---:|---:|---:|---:|
| 64 | 8.921875 | 2,207.25 | 19,676.58 | 8.91× | 933.0 / 951.4 |
| 512 | 8.921875 | 13,853.97 | 144,076.38 | 10.40× | 973.1 / 1,213.9 |
| 2,048 | 8.921875 | 42,879.29 | 359,050.61 | 8.37× | 1,103.5 / 2,081.6 |
| 4,096 | 8.921875 | 64,928.15 | 457,125.21 | 7.04× | 1,265.7 / 3,265.9 |

### Hold and reorient PPO

The policy controls all actuators with bounded residuals of `0.16 * tanh(action)` around the closing targets. It observes qpos, scaled qvel, position drift and orientation error. The fixed target is a 0.18 rad rotation about the world x axis. The reward multiplies the mean distinct digit count over four substeps, scaled by 1/4 and capped at one, by `exp(-4000 * squared_displacement_m - 100 * (1 - squared_quaternion_dot))`. All worlds start at the same pinch and reset after 16 actions (128 ms). No object pose is imposed between resets.

| GPU 0, 12 updates | Wall s | Env FPS | Physics FPS | Train reward first → last | Deterministic reward before → after | Mean finger contacts/world |
|---|---:|---:|---:|---|---|---:|
| Warp | 48.5740 | 3,035.70 | 12,142.80 | 0.43215 → 0.50957 | 0.43851 → 0.55264 | 8.8884 |
| Ektro | 10.2922 | 14,326.93 | 57,307.73 | 0.43215 → 0.52421 | 0.43851 → 0.56301 | 8.8999 |

Ektro delivered 4.72× the Warp rate. Both maintained at least two contacting digits in every world on all 1,152 training substeps per world (589,824 world steps). The minimum packed contact count was 3,291 on both. Deterministic mean angle error fell from 0.1726 to 0.1305 rad on Ektro and to 0.1333 rad on Warp. Mean position drift increased from 3.90 mm to 5.11 and 5.12 mm respectively. This tests a short reorientation from a loaded grasp. Longer holds, varied starts and full Gymnasium success criteria remain untested.

## Regression checks

- The unit test starts with 5,120 active block contacts. Resetting 0, 256, 1, 511 and 512 worlds left 5,120, 2,560, 5,110, 10 and 0 contacts. All allocated contact columns including inactive tails, constraint IDs, counts, qpos, qvel, controls and time matched the stock masked reset bit for bit. The test also checked material aliases after expansion, graph recapture and an injected capture failure followed by eager execution.
- The CPU parity test replayed four independent worlds for eight steps and verified partial resets. Maximum absolute qpos / qvel errors were 1.900e−10 / 6.388e−9 for Cartpole, 9.882e−8 / 8.602e−6 for G1, and 9.206e−10 / 7.556e−8 for the free hand. GPU and CPU floating-point trajectories agree within tolerance. Independently trained policies need not follow identical trajectories.
- The zero-copy vision test checked the four shared body and geometry pose pointers and observed changing RGB. Four G1 views at 64×64 had zero geometry-ID mismatches across 16,384 pixels. Mean and maximum depth errors over 12,438 matching hits were 0.803 and 37.255 µm.
- Free-hand simulation uses `reach.xml`, 100 measured steps after 10 warmup steps, fixed control 0.1 and no object. At 64, 512, 2,048 and 4,096 worlds the Ektro rates were 31,868, 222,823, 616,463 and 802,548 physics FPS. Warp achieved 2,381, 14,170, 42,064 and 63,244. The separate 110-step replay checked all 4,096 worlds against CPU, including grouped Ektro launches. Both engines stayed below 1.69e−8 position and 1.98e−7 velocity error. CPU peak contact count was zero.
- Free-hand PPO tracks random joint postures over 96 policy steps. The reward is `exp(-4 * mean_squared_joint_error) - 0.001 * mean_squared_action`. On GPU 0 after a two-update warmup, four fresh 12-update runs alternated separate and grouped substeps in A/B/B/A order. Mean wall time fell from 8.5926 to 8.5223 s, or 17,160.76 to 17,302.36 Env FPS (+0.83%). The effect on training is small. The first grouped run improved mean reward from 0.481 to 0.780.
- A two-update G1 smoke run completed without `--output`. At cleanup all four assigned devices reported 0 MiB used and 0% utilization.
