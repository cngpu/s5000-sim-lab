"""Photorealistic PBR synthetic-data & showcase replicator bridge for MTT S5000.

Supports two MTT S5000 rendering backends consuming the exact same
``export_trajectory.py`` rollout bundle (``trajectory.json`` + ``transforms.npz``
+ ``meshes/``):

1. **``LambdaRender-Ektro`` (recommended native fast path)**:
   ``render_lambdarender.py`` + ``verify_lambdarender_s5000.py`` — native
   multi-GPU persistent worker pool on ``mt-lambdarender-ektro`` / ``ektro-lang``
   with OIDN amortization, R2S2R lighting/material randomization, exact MuJoCo
   ``geom_id`` segmentation, metric Z-Depth, and zero-disk streaming H.264 MP4
   encoding (zero Blender, zero Docker, zero temp PNGs).
2. **``cycles_musa`` (Blender fallback)**:
   ``render_cycles_musa.py`` + ``verify_replicator_s5000.py`` — unmodified
   official Blender 4.5.3 LTS / 5.1.x Cycles GPU Wavefront path tracing via
   ``cycles_musa`` with 32-bit OpenEXR ``IndexOB`` and Depth passes.
"""

__all__ = [
    "export_trajectory",
    "render_lambdarender",
    "verify_lambdarender_s5000",
    "render_cycles_musa",
    "verify_replicator_s5000",
]
