"""Optional photorealistic PBR synthetic-data & showcase replicator bridge.

Combines ``s5000-sim-lab`` GPU physics rollouts (``mjlab`` / ``mujoco_warp``)
with ``cycles_musa`` (unmodified Blender Cycles GPU Wavefront path tracing on
Moore Threads MTT S5000) to generate OIDN-denoised RGB, 32-bit exact ``IndexOB``
instance segmentation, and metric Depth passes without Omniverse, OptiX, or EGL.
"""

__all__ = [
    "export_trajectory",
    "render_cycles_musa",
    "verify_replicator_s5000",
]
