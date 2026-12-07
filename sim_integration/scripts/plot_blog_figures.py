#!/usr/bin/env python3
"""Generate publication-grade figures for the S5000 Robotics Simulation & RL blog.

Matches the minimalist editorial palette of Dissecting MTT S5000 (ravenembodied).
Reads real training histories directly from sim_integration/media/*/*_metrics.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Cohesive muted academic palette matching dissecting-mtt-s5000
NAVY = "#1b2838"
TEAL = "#0d8a68"
BLUE = "#3a86b7"
PLUM = "#8f457a"
AMBER = "#d97736"
SLATE = "#64748b"
GRID = "#e2e8f0"
RED_MUTED = "#c84b31"
BG_SOFT = "#f8fafc"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "axes.titlecolor": NAVY,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.22,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=10.2)


def make_fig1(out_dir: Path):
    """Multi-GPU MCCL scaling (1->2->4->8 S5000) + Mempool-Off +39.5% boost."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Unitree G1 29-DOF (35 meshes, 512 envs/rank)
    gpus = np.array([1, 2, 4, 8])
    x = np.arange(len(gpus))
    g1_fps = np.array([1134.1, 2163.8, 4268.3, 8377.5])
    ideal = g1_fps[0] * gpus
    eff = [100.0, 95.4, 94.1, 92.3]

    w = 0.42
    # Plot 1, 2, 8 GPU centered; 4 GPU split side-by-side (default vs Mempool-Off)
    bx = np.array([0.0, 1.0, 2.0 - 0.20, 3.0])
    bw = [w, w, 0.36, w]
    ax1.bar(bx, g1_fps, width=bw, color=BLUE, alpha=0.92, label="MCCL Scaling (default mempool)", zorder=3)
    ax1.bar([2.0 + 0.20], [5955.4], width=0.36, color=TEAL, alpha=0.95,
            label="Mempool-Off (enable_mempools_at_init=False)", zorder=4)
    ax1.plot(x, ideal, "--", color=SLATE, linewidth=1.35, marker="o", markersize=4.5,
             label="Ideal linear scaling", zorder=5)

    label_offsets = [320, 420, 260, 860]
    for i, (val, ef, dy) in enumerate(zip(g1_fps, eff, label_offsets)):
        ax1.text(bx[i], val + dy, f"{val:,.0f}\n({ef:.1f}%)", ha="center", va="bottom",
                 fontsize=8.9, fontweight="bold", color=NAVY)
    ax1.text(2.0 + 0.20, 5955.4 + 240, "5,955\n(+39.5%)", ha="center", va="bottom",
             fontsize=8.9, fontweight="bold", color=TEAL)

    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1 GPU\n(512 envs)", "2 GPUs\n(1,024 envs)", "4 GPUs\n(2,048 envs)", "8 GPUs\n(4,096 envs)"])
    ax1.set_ylabel("Steady Env Throughput (env FPS)", fontsize=10.8)
    ax1.set_ylim(0, 10800)
    ax1.set_title("Unitree G1 29-DOF (35 Meshes) · 1→8× S5000 MCCL", loc="left", fontsize=11.8, fontweight="bold", pad=12)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.8)

    # Right: Cartpole PPO 2->4->8 GPUs
    cg = np.array([2, 4, 8])
    cx = np.arange(len(cg))
    c_env_fps = np.array([10947.3, 21942.3, 44030.7])
    c_phys_fps = np.array([54736.4, 109711.5, 220153.7])

    ax2.bar(cx, c_env_fps / 1000.0, width=0.50, color=PLUM, alpha=0.90, label="Aggregate Env FPS (×10³)", zorder=3)
    for i, (efps, pfps) in enumerate(zip(c_env_fps, c_phys_fps)):
        ax2.text(cx[i], efps / 1000.0 + 1.3,
                 f"{efps:,.0f} env/s\n({pfps/1000:.0f}k phys/s)",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)

    ax2.annotate("Cross-rank actor/critic\nmax diff = 0.0\nEval: 0.0262 → 0.0500",
                 xy=(2, 44.0), xytext=(0.05, 36.5),
                 fontsize=8.6, color=TEAL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.38", facecolor="#f0fdf4", edgecolor=TEAL, linewidth=0.9))

    style_ax(ax2)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(["2 GPUs\n(1,024 envs)", "4 GPUs\n(2,048 envs)", "8 GPUs\n(4,096 envs)"])
    ax2.set_ylabel("Aggregate PPO Throughput (k env FPS)", fontsize=10.8)
    ax2.set_ylim(0, 54)
    ax2.set_title("Cartpole PPO · 2→8× S5000 (40 Iters)", loc="left", fontsize=11.8, fontweight="bold", pad=12)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_dir / "fig1_scaling_and_mempool.png")
    plt.close(fig)


def make_fig2(out_dir: Path):
    """Physics parity vs CPU MuJoCo (log scale) + Zero-EGL MusaBatchCamera throughput."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left: Physics parity (max abs qpos & qvel error vs CPU MuJoCo, cold JIT cache)
    models = [
        "Soft-Body Flex\n(multiflex, nflex=3)",
        "16× Unitree G1\n(4,793 contacts)",
        "16× Humanoid\n(2,554 contacts)",
        "Unitree G1\n(35 meshes)",
        "Humanoid\n(27 DOFs)",
        "Cartpole\n(2 DOFs)",
    ]
    qpos_err = [1.65e-6, 6.66e-6, 5.45e-6, 5.24e-7, 1.03e-6, 5.15e-9]
    qvel_err = [2.07e-4, 7.01e-4, 3.79e-4, 2.03e-5, 2.43e-5, 2.76e-7]

    y = np.arange(len(models))
    h = 0.34
    ax1.barh(y + h / 2, qpos_err, height=h, color=TEAL, alpha=0.92, label="Max |Δ qpos|", zorder=3)
    ax1.barh(y - h / 2, qvel_err, height=h, color=BLUE, alpha=0.88, label="Max |Δ qvel|", zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(1e-9, 8e-2)

    for i, (qp, qv) in enumerate(zip(qpos_err, qvel_err)):
        ax1.text(qp * 1.35, y[i] + h / 2, f"{qp:.2e}", va="center", ha="left", fontsize=8.3, color=TEAL, fontweight="bold")
        ax1.text(qv * 1.35, y[i] - h / 2, f"{qv:.2e}", va="center", ha="left", fontsize=8.3, color=BLUE, fontweight="bold")

    ax1.axvline(1e-5, color=SLATE, linestyle=":", linewidth=1.1, zorder=2)
    ax1.text(1e-5, 5.55, "1e-5", ha="center", va="bottom", fontsize=8.2, color=SLATE)

    style_ax(ax1, grid_axis="x")
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=9.1)
    ax1.set_xlabel("Max Absolute Error vs. CPU MuJoCo (log scale)", fontsize=10.3)
    ax1.set_title("Cold-Cache Rigid + Soft-Body Parity (MTT S5000)", loc="left", fontsize=11.4, fontweight="bold", pad=12)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.8)

    # Right: Zero-EGL MusaBatchCamera throughput (v1 Warp vs v2 Native mp_31 SMEM-BVH2, n=256)
    cam_labels = ["Cartpole\n64×64\n(Primitives)", "Unitree G1\n64×64\n(35 Meshes)", "Unitree G1\n128×128\n(35 Meshes)"]
    v1_fps = [48838.8, 4639.3, 1020.2]
    v2_fps = [786501.9, 118896.2, 26208.5]
    gains = [16.1, 25.6, 25.7]

    cx = np.arange(len(cam_labels))
    w = 0.34
    ax2.bar(cx - w / 2, v1_fps, width=w, color=SLATE, alpha=0.65, label="v1 Pure-Warp Baseline", zorder=3)
    ax2.bar(cx + w / 2, v2_fps, width=w, color=TEAL, alpha=0.95, label="v2 Native mp_31 SMEM-BVH2 (priv=0 B)", zorder=4)
    ax2.set_yscale("log")
    ax2.set_ylim(300, 1.2e7)

    for i, (f1, f2, g) in enumerate(zip(v1_fps, v2_fps, gains)):
        ax2.text(cx[i] - w / 2, f1 * 1.20, f"{f1:,.0f}", ha="center", va="bottom", fontsize=8.0, color=SLATE, fontweight="bold")
        ax2.text(cx[i] + w / 2, f2 * 1.20, f"{f2:,.0f}\n({g:.1f}×)", ha="center", va="bottom", fontsize=8.5, color=TEAL, fontweight="bold")

    ax2.annotate("Native mp_31 SMEM-BVH2:\n• 99.997%–100% mj_ray Geom-ID\n• 0 B private spill, 33–42% occ.\n• 0.0 PyTorch Conv2d stream race",
                 xy=(1.5, 220000), xytext=(0.82, 520000),
                 fontsize=8.0, color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.36", facecolor="#f8fafc", edgecolor=TEAL, linewidth=0.9))

    style_ax(ax2, grid_axis="y")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(cam_labels, fontsize=9.2)
    ax2.set_ylabel("Batched RGB-D+Normal+Seg FPS (log)", fontsize=10.3)
    ax2.set_title("Zero-EGL MusaBatchCamera (1× S5000, n=256)", loc="left", fontsize=11.4, fontweight="bold", pad=12)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.4)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_dir / "fig2_physics_and_vision_parity.png")
    plt.close(fig)


def make_fig3(media_dir: Path, out_dir: Path):
    """2x2 Multi-Morphology RL training curves directly from real JSON histories."""
    go1 = json.loads((media_dir / "go1/go1_metrics.json").read_text())
    g1 = json.loads((media_dir / "g1/g1_metrics.json").read_text())
    cp_bal = json.loads((media_dir / "cartpole_yam/cartpole_balance_metrics.json").read_text())
    cp_sw = json.loads((media_dir / "cartpole_yam/cartpole_swingup_metrics.json").read_text())
    yam = json.loads((media_dir / "cartpole_yam/yam_lift_cube_metrics.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    (ax1, ax2), (ax3, ax4) = axes

    # 1. Unitree Go1 (2-GPU MCCL)
    go1_iters = [h["iter"] + 1 for h in go1["history"]]
    go1_rew = [h["mean_reward"] for h in go1["history"]]
    go1_len = [h["mean_ep_len"] for h in go1["history"]]
    l1, = ax1.plot(go1_iters, go1_rew, color=TEAL, linewidth=2.1, label="Mean Episode Reward", zorder=4)
    ax1.fill_between(go1_iters, go1_rew, color=TEAL, alpha=0.10)
    style_ax(ax1)
    ax1.set_title("Unitree Go1 Quadruped (2× S5000 MCCL · 1,024 envs)", loc="left", fontsize=11.2, fontweight="bold", pad=10)
    ax1.set_xlabel("PPO Iteration (4.92M env steps)", fontsize=9.8)
    ax1.set_ylabel("Mean Episode Reward", color=TEAL, fontsize=9.8)
    ax1.set_ylim(-5, 56)

    ax1b = ax1.twinx()
    l2, = ax1b.plot(go1_iters, go1_len, color=BLUE, linewidth=1.6, linestyle="--", alpha=0.85, label="Episode Length (steps)")
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["left"].set_visible(False)
    ax1b.spines["right"].set_visible(False)
    ax1b.set_ylabel("Episode Length (/1000)", color=BLUE, fontsize=9.5)
    ax1b.tick_params(axis="y", length=0, colors=BLUE, labelsize=9.2)
    ax1b.set_ylim(0, 1120)
    ax1.legend([l1, l2], ["Episode Reward (-0.06→+47.45)", "Ep Length (8.4→924.9)"], frameon=False, loc="lower right", fontsize=8.5)
    ax1.text(8, 47.5, "Demo trot: vx=+0.77 m/s (0 falls)", fontsize=8.5, fontweight="bold", color=TEAL,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fdf4", edgecolor=TEAL, linewidth=0.8))

    # 2. Unitree G1 29-DOF (4-GPU MCCL)
    g1_iters = [h["iter"] + 1 for h in g1["history"]]
    g1_rew = [h["mean_reward"] for h in g1["history"]]
    g1_len = [h["mean_ep_len"] for h in g1["history"]]
    # Light 7-iter moving average for clean readability alongside raw curve
    win = 7
    g1_rew_ma = np.convolve(g1_rew, np.ones(win) / win, mode="valid")
    g1_len_ma = np.convolve(g1_len, np.ones(win) / win, mode="valid")
    ma_x = g1_iters[win - 1:]

    ax2.plot(g1_iters, g1_rew, color=AMBER, alpha=0.25, linewidth=1.0)
    r1, = ax2.plot(ma_x, g1_rew_ma, color=AMBER, linewidth=2.1, label="Episode Reward (7-iter MA)")
    style_ax(ax2)
    ax2.set_title("Unitree G1 29-DOF Humanoid (4× S5000 MCCL · 2,048 envs)", loc="left", fontsize=11.2, fontweight="bold", pad=10)
    ax2.set_xlabel("PPO Iteration (24.58M env steps · 5,955 env FPS)", fontsize=9.8)
    ax2.set_ylabel("Mean Episode Reward", color=AMBER, fontsize=9.8)
    ax2.set_ylim(-10.5, 5.8)

    ax2b = ax2.twinx()
    ax2b.plot(g1_iters, g1_len, color=PLUM, alpha=0.22, linewidth=1.0)
    r2, = ax2b.plot(ma_x, g1_len_ma, color=PLUM, linewidth=1.7, linestyle="--", label="Episode Length (7-iter MA)")
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["left"].set_visible(False)
    ax2b.spines["right"].set_visible(False)
    ax2b.set_ylabel("Training Ep Length (w/ pushes)", color=PLUM, fontsize=9.5)
    ax2b.tick_params(axis="y", length=0, colors=PLUM, labelsize=9.2)
    ax2b.set_ylim(0, 230)
    ax2.legend([r1, r2], ["Reward (-8.57→+2.78)", "Ep Length (7.1→167.3)"], frameon=False, loc="lower right", fontsize=8.5)
    ax2.text(20, 3.8, "Eval: 250/250 upright (0 falls)", fontsize=8.5, fontweight="bold", color=PLUM,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#fdf4ff", edgecolor=PLUM, linewidth=0.8))

    # 3. Cartpole Balance & Swingup (1-GPU S5000)
    b_x = np.arange(1, len(cp_bal["train_reward_per_iter"]) + 1)
    s_x = np.arange(1, len(cp_sw["train_reward_per_iter"]) + 1)
    ax3.plot(b_x, cp_bal["train_reward_per_iter"], color=TEAL, linewidth=2.1,
             label="Cartpole-Balance (eval: 0.0171→0.0500, 99.98% max)")
    ax3.plot(s_x, cp_sw["train_reward_per_iter"], color=BLUE, linewidth=2.1,
             label="Cartpole-Swingup (eval: 0.00034→0.04304, 127.5×)")
    ax3.axhline(0.050, color=SLATE, linestyle=":", linewidth=1.2, label="Theoretical per-step ceiling (0.050)")
    style_ax(ax3)
    ax3.set_title("Cartpole Balance & Swingup (1× S5000 · 1,024 envs)", loc="left", fontsize=11.2, fontweight="bold", pad=10)
    ax3.set_xlabel("PPO Iteration (~11,500 env FPS)", fontsize=9.8)
    ax3.set_ylabel("Mean Step Reward", fontsize=9.8)
    ax3.set_ylim(-0.002, 0.058)
    ax3.legend(frameon=False, loc="lower right", fontsize=8.3)

    # 4. YAM 6-DOF Manipulator (1-GPU S5000)
    y_x = [m["iter"] for m in yam["train_reward_milestones"]]
    y_r = [m["mean_step_reward"] for m in yam["train_reward_milestones"]]
    ax4.plot(y_x, y_r, color=RED_MUTED, linewidth=2.2, marker="o", markersize=5.2,
             label="Train Step Reward (-0.0049→+0.0204)")
    ax4.fill_between(y_x, y_r, -0.008, color=RED_MUTED, alpha=0.09)
    ax4.axhline(yam["eval_reward_before"], color=SLATE, linestyle="--", linewidth=1.1,
                label=f"Eval Before: {yam['eval_reward_before']:.4f}")
    ax4.axhline(yam["eval_reward_after"], color=TEAL, linestyle="--", linewidth=1.3,
                label=f"Eval After: {yam['eval_reward_after']:.4f} (2.01×)")
    style_ax(ax4)
    ax4.set_title("YAM 6-DOF Manipulator · Lift-Cube (1× S5000 · 512 envs)", loc="left", fontsize=11.2, fontweight="bold", pad=10)
    ax4.set_xlabel("PPO Iteration (2.70M env steps · 3,472 env FPS)", fontsize=9.8)
    ax4.set_ylabel("Mean Step Reward", fontsize=9.8)
    ax4.set_ylim(-0.008, 0.026)
    ax4.legend(frameon=False, loc="lower right", fontsize=8.3)

    fig.tight_layout(h_pad=2.4, w_pad=2.4)
    fig.savefig(out_dir / "fig3_rl_training_curves.png")
    plt.close(fig)


def make_fig4(out_dir: Path):
    """Clean layered architecture diagram: Open-Source S5000 Robotics Stack."""
    fig, ax = plt.subplots(figsize=(12.4, 5.2))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color=NAVY):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                      facecolor=fc, edgecolor=ec, linewidth=1.35)
        ax.add_patch(rect)
        ax.text(x + 0.18, y + h - 0.24, title, fontsize=10.0, fontweight="bold", color=title_color, va="top", ha="left")
        ax.text(x + 0.18, y + h - 0.50, body, fontsize=8.3, color="#334155", va="top", ha="left", linespacing=1.38)

    ax.text(0.1, 5.02, "Open-Source GPU Robotics Simulation & RL Architecture on 8× MTT S5000 (Zero Omniverse / PhysX / OptiX / EGL)",
            fontsize=11.6, fontweight="bold", color=NAVY, va="top")

    # Layer 4 (Top): Applications & RL Training
    box(0.15, 3.65, 3.85, 1.05,
        "MjLab 1.5.3 + RSL-RL PPO",
        "1..8 GPU MCCL (isolated MUSA_VISIBLE_DEVICES)\nCartpole · Go1 (12-DOF) · G1 (29-DOF) · YAM (6-DOF)\nActor/Critic max diff = 0.0 · 92.3% 8-GPU scaling",
        "#f0fdf4", TEAL, TEAL)
    box(4.25, 3.65, 3.85, 1.05,
        "Track 1: Zero-EGL Batched Vision",
        "MusaBatchCamera + MusaLidarSensor + VisionWrapper\nRGB-D · Normal · Seg -> zero-copy torch_musa CHW\n100.000% mj_ray parity · 4,631–47,991 FPS (n=256)",
        "#eff6ff", BLUE, BLUE)
    box(8.35, 3.65, 3.90, 1.05,
        "Track 3: Packaging & Viser 3D",
        "8.52 MiB prebuilt wheel (0 stray .o, RUNPATH)\nHeadless mjviser browser 3D viewer (127.0.0.1)\n42 mesh groups / 768 instances @ 16 envs live",
        "#faf5ff", PLUM, PLUM)

    # Layer 3: Physics & Scene Graph
    box(0.15, 2.30, 5.90, 1.05,
        "MuJoCo Warp 3.10.0.3 (GPU Rigid-Body Physics)",
        "Batched MJCF/mesh collision, contact solver & kinematics on MUSA\nCold-cache parity vs CPU MuJoCo: 5.15e-9 (Cartpole) to 6.66e-6 (16× G1)\n8-GPU aggregate: 33,510 phys FPS (G1) · 220,154 phys FPS (Cartpole)",
        "#f8fafc", NAVY, NAVY)
    box(6.30, 2.30, 5.95, 1.05,
        "MusaSceneBVH & Ray-Casting Compute Engine",
        "Fixes upstream off-origin mesh AABB truncation · per-frame live BVH refit\nPure MUSA Compute ray-cast (zero EGL / X11 / Vulkan ICD dependency)\nShared MUSA stream handoff to nn.Conv2d + Adam (0.0 race diff)",
        "#f8fafc", BLUE, NAVY)

    # Layer 2: Native Compiler / Runtime (warp-musa)
    box(0.15, 1.05, 12.10, 0.98,
        "warp-musa (Native MUSA Backend for NVIDIA/warp @ 0d981d2c · 5 Atomic Patches)",
        "libmusa.so Driver API + libmtrtc.so FatBin JIT + fork()-safe pipe2(O_CLOEXEC) mcc/clang-offload-bundler fallback\n"
        "16B float4 dynamic smem alignment · tile_can_vectorize · strict tiled launch / empty Mesh guards · torch_musa/torchada zero-copy",
        "#fff7ed", AMBER, "#9a3412")

    # Layer 1 (Bottom): Hardware
    box(0.15, 0.12, 12.10, 0.68,
        "8× Moore Threads MTT S5000 (PH100 · mp_31 · 80 GiB VRAM/GPU · 14× MTLink MT2 · MUSA 5.2.0 + MCCL 2.11.4)",
        "Zero closed-source NVIDIA binaries · mempool-off (wp.config.enable_mempools_at_init=False) eliminates long-run growth & adds +39.5% 4-GPU G1 FPS",
        "#f1f5f9", SLATE, NAVY)

    # Vertical connector arrows
    for ax_x in [2.0, 5.0, 7.2, 10.2]:
        ax.annotate("", xy=(ax_x, 3.63), xytext=(ax_x, 3.37),
                    arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2))
    for ax_x in [3.1, 9.2]:
        ax.annotate("", xy=(ax_x, 2.28), xytext=(ax_x, 2.05),
                    arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2))
    ax.annotate("", xy=(6.2, 1.03), xytext=(6.2, 0.82),
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2))

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_stack_architecture.png")
    plt.close(fig)


def main():
    repo_root = Path(__file__).resolve().parents[2]
    media_dir = repo_root / "sim_integration/media"
    out_dir = Path("/home/sheng/Documents/Codex/2026-12-02/ravenembodied/public/s5000-sim-lab")
    out_dir.mkdir(parents=True, exist_ok=True)

    make_fig1(out_dir)
    make_fig2(out_dir)
    make_fig3(media_dir, out_dir)
    make_fig4(out_dir)
    print("Generated 4 figures in", out_dir)


if __name__ == "__main__":
    main()
