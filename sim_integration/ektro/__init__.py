"""Optional S5000 physics selection. Importing this package changes nothing."""

from __future__ import annotations

import os
from importlib.metadata import version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .mjlab_ektro_bridge import EktroSimulation


def install_mjlab_ektro_backend() -> type[EktroSimulation]:
    """Select Ektro for subsequent ManagerBasedRlEnv instances in this process."""
    if version("mjlab") != "1.5.3":
        raise RuntimeError("The Ektro adapter requires mjlab 1.5.3")
    os.environ["MJLAB_USE_MUSA"] = "1"
    os.environ.setdefault("MUJOCO_GL", "disable")
    import mjlab

    if not getattr(mjlab, "_USE_MUSA", False):
        raise RuntimeError(
            "Apply the MUSA patch and set MJLAB_USE_MUSA=1 before importing mjlab"
        )
    from mjlab.envs import manager_based_rl_env
    from mjlab.sim import Simulation

    from .mjlab_ektro_bridge import EktroSimulation

    if manager_based_rl_env.Simulation not in (Simulation, EktroSimulation):
        raise RuntimeError("Another physics provider is already installed")
    manager_based_rl_env.Simulation = EktroSimulation
    return EktroSimulation
