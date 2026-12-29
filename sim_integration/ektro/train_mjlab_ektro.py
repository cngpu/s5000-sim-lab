"""Launch standard ``mjlab.scripts.train`` using the optional MuJoCo-Ektro backend.

Single-GPU example::

    ./sim_integration/distributed/launch_s5000_dist.sh \\
      --backend ektro --gpus 0 --python .venv-s5000-ektro/bin/python \\
      -- Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 512 --agent.max-iterations 50

Multi-GPU MCCL example (4 GPUs)::

    ./sim_integration/distributed/launch_s5000_dist.sh \\
      --backend ektro --gpus 0,1,2,3 --python .venv-s5000-ektro/bin/python \\
      -- Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 512 --agent.max-iterations 100
"""

from __future__ import annotations

import os
import runpy
import sys

os.environ["MJLAB_USE_MUSA"] = "1"
os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")


def _reject_unmanaged_multi_gpu(argv: list[str]) -> None:
    """Prevent silent fallback to Warp if mjlab's internal multi-GPU spawner were triggered."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        return
    for idx, arg in enumerate(argv):
        if arg in ("--gpu-ids", "--gpu_ids"):
            val = argv[idx + 1] if idx + 1 < len(argv) else ""
        elif arg.startswith(("--gpu-ids=", "--gpu_ids=")):
            val = arg.split("=", 1)[1]
        else:
            continue
        if val == "all" or "," in val or " " in val:
            raise SystemExit(
                "Multi-GPU Ektro training must be launched via "
                "sim_integration/distributed/launch_s5000_dist.sh --backend ektro --gpus <list> -- <args> "
                "(so every rank installs the Ektro backend)."
            )


def main() -> None:
    _reject_unmanaged_multi_gpu(sys.argv[1:])

    import torchada  # noqa: F401
    import warp as wp

    wp.config.enable_mempools_at_init = False

    from sim_integration.ektro import install_mjlab_ektro_backend

    install_mjlab_ektro_backend()
    sys.argv[0] = "mjlab.scripts.train"
    runpy.run_module("mjlab.scripts.train", run_name="__main__", alter_sys=False)


if __name__ == "__main__":
    main()
