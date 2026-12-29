#!/usr/bin/env python3
"""Native MTT S5000 LambdaRender-Ektro multi-GPU persistent R2S2R PBR renderer.

Consumes the exact trajectory bundle emitted by ``export_trajectory.py``
(``trajectory.json`` + ``transforms.npz`` + ``meshes/*.npz|.obj`` + analytic
MuJoCo primitives) and renders photorealistic path-traced RGB, metric Z-Depth,
and exact MuJoCo ``geom_id`` segmentation natively on Moore Threads MTT S5000
GPUs via ``mt-lambdarender-ektro`` / ``ektro-lang`` — with:
  - ZERO Blender, ZERO Docker, ZERO EGL, and ZERO per-frame PNG disk roundtrips
  - Multi-GPU persistent worker pool (``--gpus 0,1``): 1 isolated worker per GPU
    that compiles kernels, builds the scene, and initializes denoiser state ONCE,
    then streams frame batches across GPUs without re-initializing between frames
    or trajectories
  - Four denoiser modes (``--denoise none|oidn|relax|relax+taa``): including
    native GPU ReLAX 6-pass spatiotemporal denoising + TAA with contiguous
    per-GPU temporal chunk scheduling and leading warmup frames (``--temporal-warmup``)
    so temporal motion vectors remain 100% coherent across GPUs with zero seam
  - Multi-camera per-step BVH reuse (``--num-views K``): calls
    ``renderer.update_scene(scene)`` ONCE per simulation frame and renders ``K``
    synchronized camera views via ``renderer.set_camera_index(i)`` with zero
    redundant BVH refits
  - Native 3DGS background/scene composition (``--bg-3dgs <scene.ply>``) with
    true ray-order bidirectional depth occlusion between foreground MuJoCo robot
    meshes and 3D Gaussian Splats
  - Zero-disk H.264 MP4 encoding: streams raw ``rgb24`` frames directly from
    worker memory into ``ffmpeg`` stdin (``libx264``, ``yuv420p``)
  - Exact MuJoCo ``geom_id`` segmentation and metric Z-Depth pixel-aligned with
    ``MusaBatchCamera``
  - R2S2R visual domain randomization hooks (procedural HDRI studio/daylight
    environments, azimuth rotation, directional key/fill lighting, exposure EV,
    and PBR material roughness/albedo jitter)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Visualization colormaps (shared with verify_lambdarender_s5000.py)
# ---------------------------------------------------------------------------

SEG_ID_3DGS = -2  # Distinct segmentation label for native 3DGS splat hits (kind == 5)


def geom_id_color_lut(max_id: int = 256) -> np.ndarray:
    """Deterministic vivid uint8 RGB LUT indexed by ``geom_id + 2`` (0=3DGS, 1=sky, 2=floor)."""
    lut = np.zeros((max(max_id + 3, 256), 3), dtype=np.uint8)
    lut[0] = (34, 108, 134)   # 3DGS splat surface (geom_id == -2)
    lut[1] = (10, 13, 20)     # background / sky (geom_id == -1)
    lut[2] = (41, 49, 62)     # ground plane (geom_id == 0)
    golden = 0.618033988749895
    for idx in range(3, lut.shape[0]):
        h = ((idx - 3) * golden + 0.13) % 1.0
        s = 0.72 + 0.22 * (((idx - 1) * 3) % 3) / 2.0
        v = 0.82 + 0.16 * (((idx - 1) * 5) % 2)
        c = v * s
        x = c * (1.0 - abs((h * 6.0) % 2.0 - 1.0))
        m = v - c
        sec = int(h * 6.0) % 6
        if sec == 0:
            r, g, b = c, x, 0.0
        elif sec == 1:
            r, g, b = x, c, 0.0
        elif sec == 2:
            r, g, b = 0.0, c, x
        elif sec == 3:
            r, g, b = 0.0, x, c
        elif sec == 4:
            r, g, b = x, 0.0, c
        else:
            r, g, b = c, 0.0, x
        lut[idx] = (
            int(round((r + m) * 255.0)),
            int(round((g + m) * 255.0)),
            int(round((b + m) * 255.0)),
        )
    return lut


def colorize_geom_id_seg(seg_geom_id: np.ndarray) -> np.ndarray:
    """Colorize an ``int32`` ``[H, W]`` MuJoCo ``geom_id`` map (``-1`` = sky, ``-2`` = 3DGS) into ``uint8`` RGB."""
    max_id = max(int(seg_geom_id.max()) if seg_geom_id.size else 0, 64)
    lut = geom_id_color_lut(max_id)
    idx = np.clip(seg_geom_id.astype(np.int32) + 2, 0, lut.shape[0] - 1)
    return lut[idx]


def colorize_depth_turbo(
    depth_m: np.ndarray,
    near_m: float = 0.8,
    far_m: float = 6.0,
) -> np.ndarray:
    """Colorize metric depth ``[H, W]`` (``<= 0`` or non-finite = miss) with Turbo colormap."""
    valid = np.isfinite(depth_m) & (depth_m > 0.0) & (depth_m < 1e4)
    t = np.zeros_like(depth_m, dtype=np.float32)
    if np.any(valid):
        span = max(float(far_m) - float(near_m), 1e-4)
        t[valid] = np.clip((depth_m[valid] - float(near_m)) / span, 0.0, 1.0)
        t[valid] = 1.0 - t[valid]  # Near objects warm/bright, far objects cool/dark.
    x = t
    r = np.clip(
        0.1357 + x * (4.6154 + x * (-42.6603 + x * (132.1311 + x * (-152.9424 + x * 59.2864)))),
        0.0,
        1.0,
    )
    g = np.clip(
        0.0914 + x * (2.1942 + x * (4.8430 + x * (-14.1850 + x * (4.2773 + x * 2.8296)))),
        0.0,
        1.0,
    )
    b = np.clip(
        0.1067 + x * (12.6419 + x * (-60.5820 + x * (110.3628 + x * (-89.9031 + x * 27.3482)))),
        0.0,
        1.0,
    )
    rgb = np.stack([r, g, b], axis=-1)
    rgb[~valid] = (0.04, 0.05, 0.08)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Pure-NumPy math & MuJoCo geometry builders
# ---------------------------------------------------------------------------

def rotmat_to_quat_xyzw(mat33: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to normalized ``(qx, qy, qz, qw)`` float32 quaternion."""
    m = np.asarray(mat33, dtype=np.float64).reshape(3, 3)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return (q / n).astype(np.float32)


def pack_rigid_transforms_vec7(xpos: np.ndarray, xmat9: np.ndarray) -> np.ndarray:
    """Pack MuJoCo ``[G, 3]`` + ``[G, 9]`` into LambdaRender ``[G, 7]`` ``(tx,ty,tz,qx,qy,qz,qw)``."""
    num_geoms = xpos.shape[0]
    out = np.empty((num_geoms, 7), dtype=np.float32)
    out[:, :3] = xpos.astype(np.float32, copy=False)
    for g in range(num_geoms):
        out[g, 3:] = rotmat_to_quat_xyzw(xmat9[g])
    return out


def _load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.uint32)


def _compute_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals for triangle meshes."""
    normals = np.zeros_like(verts, dtype=np.float32)
    if len(faces) == 0:
        return normals
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], fn)
    np.add.at(normals, faces[:, 1], fn)
    np.add.at(normals, faces[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = lens[:, 0] > 1e-10
    normals[valid] /= lens[valid]
    normals[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return normals


def _compute_split_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    crease_angle_deg: float = 38.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build crisp smooth/creased vertex normals matching EdgeSplit(38 deg) shading."""
    if len(faces) == 0:
        return verts, faces.astype(np.uint32), np.zeros_like(verts, dtype=np.float32)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    raw_fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(raw_fn, axis=1, keepdims=True)
    unit_fn = np.where(fn_len > 1e-12, raw_fn / np.maximum(fn_len, 1e-12), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    # Fast vectorized smooth normal fallback for large meshes: check face-vs-smooth dot.
    smooth = _compute_smooth_normals(verts, faces)
    cos_thresh = math.cos(math.radians(crease_angle_deg))

    # Per-corner check: if a corner's face normal deviates sharply from smooth normal, keep crisp face normal.
    c_verts = verts[faces].reshape(-1, 3).astype(np.float32)
    c_smooth = smooth[faces].reshape(-1, 3)
    c_face = np.repeat(unit_fn, 3, axis=0)
    dots = np.sum(c_smooth * c_face, axis=1, keepdims=True)
    c_norms = np.where(dots >= cos_thresh, c_smooth, c_face).astype(np.float32)
    nlen = np.linalg.norm(c_norms, axis=1, keepdims=True)
    c_norms = np.where(nlen > 1e-10, c_norms / np.maximum(nlen, 1e-10), c_face).astype(np.float32)
    c_faces = np.arange(len(c_verts), dtype=np.uint32).reshape(-1, 3)
    return c_verts, c_faces, c_norms


def _build_plane_mesh(sx: float, sy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array(
        [[-sx, -sy, 0.0], [sx, -sy, 0.0], [sx, sy, 0.0], [-sx, sy, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    normals = np.array(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    # 1 UV tile = 1.0 m x 1.0 m (2x2 = 0.5 m sub-tiles in procedural studio floor texture).
    uv = np.array([[0.0, 0.0], [sx * 2.0, 0.0], [sx * 2.0, sy * 2.0], [0.0, sy * 2.0]], dtype=np.float32)
    return verts, faces, normals, uv


def _build_box_mesh(hx: float, hy: float, hz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    face_specs = [
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)]),
        ((1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        ((-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)]),
        ((0, 1, 0), [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)]),
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    verts, normals, uvs, faces = [], [], [], []
    for n, corners in face_specs:
        base = len(verts)
        verts.extend(corners)
        normals.extend([n] * 4)
        uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
    )


def _build_ellipsoid_mesh(
    rx: float, ry: float, rz: float, segs: int = 28, rings: int = 16
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts, normals, uvs, faces = [], [], [], []
    for r in range(rings + 1):
        v = r / rings
        theta = math.pi * v
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(segs + 1):
            u = s / segs
            phi = 2.0 * math.pi * u
            cp, sp = math.cos(phi), math.sin(phi)
            px, py, pz = rx * st * cp, ry * st * sp, rz * ct
            nx, ny, nz = st * cp / max(rx, 1e-6), st * sp / max(ry, 1e-6), ct / max(rz, 1e-6)
            nl = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            verts.append((px, py, pz))
            normals.append((nx / nl, ny / nl, nz / nl))
            uvs.append((u, v))
    stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            i0 = r * stride + s
            i1 = i0 + 1
            i2 = i0 + stride
            i3 = i2 + 1
            if r > 0:
                faces.append((i0, i2, i1))
            if r < rings - 1:
                faces.append((i1, i2, i3))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
    )


def _build_capsule_mesh(
    radius: float, half_length: float, segs: int = 24, rings: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact MuJoCo capsule along local Z: cylinder [-half_length, +half_length] + hemispheres."""
    ring_specs: list[tuple[float, float, float, float]] = []  # (r_xy, z, nr_xy, nz)
    for i in range(1, rings + 1):
        theta = -0.5 * math.pi + (0.5 * math.pi * i / rings)
        ct, st = math.cos(theta), math.sin(theta)
        ring_specs.append((radius * ct, -half_length + radius * st, ct, st))
    for i in range(0, rings):
        theta = 0.5 * math.pi * i / rings
        ct, st = math.cos(theta), math.sin(theta)
        ring_specs.append((radius * ct, half_length + radius * st, ct, st))

    verts: list[tuple[float, float, float]] = [(0.0, 0.0, -half_length - radius)]
    normals: list[tuple[float, float, float]] = [(0.0, 0.0, -1.0)]
    uvs: list[tuple[float, float]] = [(0.5, 0.0)]
    faces: list[tuple[int, int, int]] = []

    for r_i, (r_xy, z, nr_xy, nz) in enumerate(ring_specs):
        v = (r_i + 1) / (len(ring_specs) + 1)
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            ca, sa = math.cos(ang), math.sin(ang)
            verts.append((r_xy * ca, r_xy * sa, z))
            normals.append((nr_xy * ca, nr_xy * sa, nz))
            uvs.append((s / segs, v))
    top_idx = len(verts)
    verts.append((0.0, 0.0, half_length + radius))
    normals.append((0.0, 0.0, 1.0))
    uvs.append((0.5, 1.0))

    for s in range(segs):
        s_next = (s + 1) % segs
        faces.append((0, 1 + s_next, 1 + s))

    for r_i in range(len(ring_specs) - 1):
        b0 = 1 + r_i * segs
        b1 = 1 + (r_i + 1) * segs
        for s in range(segs):
            s_next = (s + 1) % segs
            faces.append((b0 + s, b0 + s_next, b1 + s_next))
            faces.append((b0 + s, b1 + s_next, b1 + s))

    last_base = 1 + (len(ring_specs) - 1) * segs
    for s in range(segs):
        s_next = (s + 1) % segs
        faces.append((last_base + s, last_base + s_next, top_idx))

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
    )


def _build_cylinder_mesh(
    radius: float, half_height: float, segs: int = 28
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []

    # Side wall.
    for s in range(segs):
        ang = 2.0 * math.pi * s / segs
        ca, sa = math.cos(ang), math.sin(ang)
        verts.append((radius * ca, radius * sa, -half_height))
        normals.append((ca, sa, 0.0))
        uvs.append((s / segs, 0.0))
        verts.append((radius * ca, radius * sa, half_height))
        normals.append((ca, sa, 0.0))
        uvs.append((s / segs, 1.0))
    for s in range(segs):
        s_next = (s + 1) % segs
        b0, t0 = 2 * s, 2 * s + 1
        b1, t1 = 2 * s_next, 2 * s_next + 1
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))

    # Top cap (+Z).
    top_center = len(verts)
    verts.append((0.0, 0.0, half_height))
    normals.append((0.0, 0.0, 1.0))
    uvs.append((0.5, 0.5))
    top_ring = len(verts)
    for s in range(segs):
        ang = 2.0 * math.pi * s / segs
        ca, sa = math.cos(ang), math.sin(ang)
        verts.append((radius * ca, radius * sa, half_height))
        normals.append((0.0, 0.0, 1.0))
        uvs.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
    for s in range(segs):
        s_next = (s + 1) % segs
        faces.append((top_center, top_ring + s, top_ring + s_next))

    # Bottom cap (-Z).
    bot_center = len(verts)
    verts.append((0.0, 0.0, -half_height))
    normals.append((0.0, 0.0, -1.0))
    uvs.append((0.5, 0.5))
    bot_ring = len(verts)
    for s in range(segs):
        ang = 2.0 * math.pi * s / segs
        ca, sa = math.cos(ang), math.sin(ang)
        verts.append((radius * ca, radius * sa, -half_height))
        normals.append((0.0, 0.0, -1.0))
        uvs.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
    for s in range(segs):
        s_next = (s + 1) % segs
        faces.append((bot_center, bot_ring + s_next, bot_ring + s))

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.uint32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
    )


def _build_geom_mesh_arrays(
    ginfo: dict[str, Any],
    bundle_dir: Path,
    mesh_file_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    plane_extent: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    gtype = ginfo["geom_type"]
    size = ginfo["size"]
    if gtype == "mesh":
        rel = ginfo["mesh_file"]
        if rel not in mesh_file_cache:
            mpath = bundle_dir / rel
            if mpath.suffix.lower() == ".obj":
                raw_v, raw_f = _load_obj(mpath)
            else:
                data = np.load(mpath)
                raw_v = np.asarray(data["vertices"], dtype=np.float32)
                raw_f = np.asarray(data["faces"], dtype=np.uint32)
            verts, faces, normals = _compute_split_normals(raw_v, raw_f, crease_angle_deg=38.0)
            mesh_file_cache[rel] = (verts, faces, normals, None)
        return mesh_file_cache[rel]
    if gtype == "plane":
        sx = float(size[0]) if float(size[0]) > 0.1 else plane_extent
        sy = float(size[1]) if float(size[1]) > 0.1 else plane_extent
        return _build_plane_mesh(sx, sy)
    if gtype == "box":
        return _build_box_mesh(max(float(size[0]), 1e-4), max(float(size[1]), 1e-4), max(float(size[2]), 1e-4))
    if gtype == "sphere":
        r = max(float(size[0]), 1e-4)
        return _build_ellipsoid_mesh(r, r, r)
    if gtype == "ellipsoid":
        return _build_ellipsoid_mesh(max(float(size[0]), 1e-4), max(float(size[1]), 1e-4), max(float(size[2]), 1e-4))
    if gtype == "capsule":
        return _build_capsule_mesh(max(float(size[0]), 1e-4), max(float(size[1]), 1e-4))
    if gtype == "cylinder":
        return _build_cylinder_mesh(max(float(size[0]), 1e-4), max(float(size[1]), 1e-4))
    return _build_box_mesh(0.05, 0.05, 0.05)


# ---------------------------------------------------------------------------
# Procedural Studio PBR Textures & HDRI Environment Maps (Z-up exact)
# ---------------------------------------------------------------------------

def _create_studio_floor_textures(
    res: int = 1024,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    roughness_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Architectural robotics-lab slate floor RGB (uint8 [H,W,3]) + roughness (float32 [H,W,1]).

    Note: ``lambdarenderer`` normalizes uint8 textures linearly (``val / 255.0``),
    so values are authored directly in linear reflectance to match dark-slate
    epoxy studio flooring under ACES filmic tonemapping.
    """
    y, x = np.mgrid[0:res, 0:res].astype(np.float32) / float(res)
    base = np.full((res, res, 3), [0.025, 0.029, 0.036], dtype=np.float32)
    tx = (x * 2.0).astype(np.int32)
    ty = (y * 2.0).astype(np.int32)
    checker = ((tx + ty) & 1).astype(np.float32)
    base += (checker[:, :, None] - 0.5) * np.array([0.008, 0.009, 0.011], dtype=np.float32)

    # Fine metric calibration grid seams (major at 1.0m, minor at 0.5m).
    gx_major = np.minimum(x, 1.0 - x)
    gy_major = np.minimum(y, 1.0 - y)
    major_line = ((gx_major < 0.0065) | (gy_major < 0.0065)).astype(np.float32)

    fx_minor = np.abs(((x * 2.0) % 1.0) - 0.5)
    fy_minor = np.abs(((y * 2.0) % 1.0) - 0.5)
    minor_line = ((fx_minor > 0.494) | (fy_minor > 0.494)).astype(np.float32)

    base = base * (1.0 - 0.42 * minor_line[:, :, None]) + minor_line[:, :, None] * np.array([0.012, 0.015, 0.020], dtype=np.float32)
    base = base * (1.0 - 0.72 * major_line[:, :, None]) + major_line[:, :, None] * np.array([0.115, 0.165, 0.225], dtype=np.float32)

    # Subtle micro-grain texture (deterministic trigonometric hash).
    grain = (
        0.5 * np.sin(2.0 * math.pi * (x * 13.0 + y * 7.0))
        + 0.3 * np.cos(2.0 * math.pi * (x * 29.0 - y * 19.0))
        + 0.2 * np.sin(2.0 * math.pi * (x * 53.0 + y * 41.0))
    )
    base = np.clip(base * (1.0 + 0.04 * grain[:, :, None]) * np.asarray(tint, dtype=np.float32), 0.0, 1.0)
    rgb_u8 = np.clip(np.rint(base * 255.0), 0, 255).astype(np.uint8)

    rough = 0.38 + 0.05 * checker + 0.03 * grain + 0.14 * major_line + float(roughness_offset)
    rough = np.clip(rough, 0.14, 0.92).astype(np.float32)[:, :, None]
    return rgb_u8, rough


def _generate_studio_hdri(
    width: int = 512,
    height: int = 256,
    preset: str = "studio",
    base_gain: float = 1.0,
) -> np.ndarray:
    """Generate a Z-up HDR equirectangular DomeLight texture matching LambdaRender's UV mapping.

    In ``lambdarenderer.kernels.lights.environment_uv`` (``native_light_transport=0``):
      ``local = (d.z, -d.y, -d.x)`` -> ``d = (-L.z, -L.y, L.x)`` for lat-long unit vector ``L``.
    Painting directly in Z-up ``d = (dx, dy, dz)`` keeps horizon/zenith/softboxes upright!
    """
    rows = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    cols = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    theta = math.pi * rows[:, None]                 # [H, 1] in (0, pi)
    phi = 2.0 * math.pi * (cols[None, :] - 0.5)     # [1, W] in (-pi, pi)

    st = np.sin(theta)
    ct = np.cos(theta)
    lx = st * np.cos(phi)
    ly = np.broadcast_to(ct, (height, width))
    lz = st * np.sin(phi)

    # Exact Z-up world direction corresponding to texel (row, col).
    dx = -lz
    dy = -ly
    dz = lx

    if preset == "daylight":
        sky_t = np.clip(dz * 1.3 + 0.15, 0.0, 1.0)
        bg = (
            (1.0 - sky_t)[:, :, None] * np.array([0.42, 0.52, 0.65], dtype=np.float32)
            + sky_t[:, :, None] * np.array([0.16, 0.34, 0.68], dtype=np.float32)
        )
        ground_mask = np.clip(-dz * 3.0, 0.0, 1.0)[:, :, None]
        bg = bg * (1.0 - ground_mask) + ground_mask * np.array([0.10, 0.11, 0.13], dtype=np.float32)
        lobes = [
            ((0.55, 0.45, 0.70), 38.0, (14.0, 12.6, 10.2)),   # warm sun sky lobe
            ((-0.60, -0.55, 0.55), 8.0, (2.2, 2.8, 3.6)),     # cool sky bounce
            ((0.0, 0.0, 1.0), 3.0, (0.9, 1.1, 1.35)),         # zenith dome
        ]
    elif preset == "warm_lab":
        sky_t = np.clip((dz + 0.3) / 1.3, 0.0, 1.0)
        bg = (
            (1.0 - sky_t)[:, :, None] * np.array([0.055, 0.048, 0.045], dtype=np.float32)
            + sky_t[:, :, None] * np.array([0.12, 0.10, 0.09], dtype=np.float32)
        )
        lobes = [
            ((0.62, 0.50, 0.60), 22.0, (10.5, 8.6, 6.4)),     # warm tungsten key softbox
            ((-0.55, 0.65, 0.52), 14.0, (4.2, 5.0, 6.2)),     # cool fill softbox
            ((-0.65, -0.45, 0.60), 26.0, (9.5, 9.0, 8.2)),    # rear rim strip
            ((0.05, 0.0, 0.99), 18.0, (6.0, 5.6, 5.0)),       # overhead ceiling bay
        ]
    elif preset == "cool_lab":
        sky_t = np.clip((dz + 0.3) / 1.3, 0.0, 1.0)
        bg = (
            (1.0 - sky_t)[:, :, None] * np.array([0.032, 0.046, 0.072], dtype=np.float32)
            + sky_t[:, :, None] * np.array([0.085, 0.125, 0.185], dtype=np.float32)
        )
        lobes = [
            ((0.60, 0.52, 0.60), 24.0, (8.2, 9.6, 11.8)),     # cool daylight key softbox
            ((-0.55, 0.62, 0.56), 16.0, (4.8, 5.8, 7.6)),     # cyan fill
            ((-0.68, -0.42, 0.60), 28.0, (10.2, 11.2, 12.8)), # high-contrast rim
            ((0.0, 0.0, 1.0), 16.0, (5.5, 6.4, 7.8)),         # overhead LED strip
        ]
    else:
        # Default "studio": clean architectural dark-slate studio with elevated 4-softbox reflections.
        sky_t = np.clip((dz + 0.20) / 1.20, 0.0, 1.0)
        bg = (
            (1.0 - sky_t)[:, :, None] * np.array([0.016, 0.022, 0.032], dtype=np.float32)
            + sky_t[:, :, None] * np.array([0.042, 0.054, 0.076], dtype=np.float32)
        )
        lobes = [
            ((0.55, 0.48, 0.68), 28.0, (9.5, 8.8, 7.8)),      # elevated front-right warm key softbox
            ((0.42, -0.68, 0.60), 18.0, (3.8, 4.8, 6.4)),     # elevated front-left cool fill softbox
            ((-0.62, -0.32, 0.72), 30.0, (9.0, 9.8, 11.2)),   # high rear rim highlight strip
            ((0.05, 0.0, 0.99), 20.0, (5.5, 5.9, 6.5)),       # overhead studio strip
        ]

    hdr = bg.copy()
    for ldir, sharpness, color in lobes:
        ln = math.sqrt(ldir[0] ** 2 + ldir[1] ** 2 + ldir[2] ** 2)
        lx0, ly0, lz0 = ldir[0] / ln, ldir[1] / ln, ldir[2] / ln
        dot = np.clip(dx * lx0 + dy * ly0 + dz * lz0, 0.0, 1.0)
        # Softbox-shaped lobe (flat-top super-cosine falloff for crisp studio highlights).
        lobe = np.power(dot, sharpness)
        hdr += lobe[:, :, None] * np.asarray(color, dtype=np.float32)

    hdr *= float(base_gain)
    return np.ascontiguousarray(hdr.astype(np.float32))


# ---------------------------------------------------------------------------
# Native 3DGS PLY Loader / Writer & Multi-View Camera Helpers
# ---------------------------------------------------------------------------

SH_C0 = 0.28209479177387814
GAUSSIAN_GEOM_ID = 100000

_PLY_TYPE_MAP = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2",
    "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4",
    "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4",
    "double": "<f8", "float64": "<f8",
}

DEFAULT_VIEW_PRESETS = ("main", "elevated", "front_close", "rear_quarter")


def build_affine_xform_16(
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, ...]:
    """Build row-major 4x4 affine matrix tuple ``T @ Rz @ Ry @ Rx @ S`` for ``RenderGaussian``."""
    rx, ry, rz = (math.radians(float(a)) for a in rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    lin = (Rz @ Ry @ Rx) * float(scale)
    tx, ty, tz = (float(v) for v in offset)
    return (
        float(lin[0, 0]), float(lin[0, 1]), float(lin[0, 2]), tx,
        float(lin[1, 0]), float(lin[1, 1]), float(lin[1, 2]), ty,
        float(lin[2, 0]), float(lin[2, 1]), float(lin[2, 2]), tz,
        0.0, 0.0, 0.0, 1.0,
    )


def load_3dgs_ply(ply_path: Path) -> dict[str, Any]:
    """Load standard Inria 3DGS ``.ply`` (binary_little_endian or ascii) into LambdaRender arrays.

    Converts standard 3DGS PLY conventions directly to ``lambdarenderer.RenderGaussian``:
      - ``scale_0..2`` (log-scale) -> ``exp(scale)`` positive linear ``float32 [N, 3]``
      - ``opacity`` (logit) -> ``sigmoid(opacity)`` linear ``[0, 1]`` ``float32 [N]``
      - ``rot_0..3`` (WXYZ) -> normalized XYZW ``float32 [N, 4]`` for ``ek.quat``
      - ``f_dc_0..2`` -> ``sh_dc`` ``float32 [N, 3]``
      - optional ``f_rest_*`` (channel-major ``[N, 3*B]``) -> ``sh_rest`` ``float32 [N, B, 3]``
    """
    path = Path(ply_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"3DGS PLY file not found: {path}")

    with path.open("rb") as fh:
        fmt = None
        vertex_count = 0
        in_vertex = False
        props: list[tuple[str, str]] = []
        while True:
            raw_line = fh.readline()
            if not raw_line:
                raise ValueError(f"Malformed PLY header (missing end_header) in {path}")
            line = raw_line.decode("ascii", errors="strict").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if parts[1] == "list":
                    raise ValueError("Unsupported list property inside 3DGS PLY vertex element")
                props.append((parts[2], parts[1]))
            elif line == "end_header":
                break

        if fmt not in ("binary_little_endian", "ascii"):
            raise ValueError(f"Unsupported PLY format {fmt!r} in {path}")
        if vertex_count <= 0:
            raise ValueError(f"3DGS PLY has zero vertices: {path}")

        if fmt == "binary_little_endian":
            dtype = np.dtype([(name, _PLY_TYPE_MAP[ptype]) for name, ptype in props])
            raw_bytes = fh.read(vertex_count * dtype.itemsize)
            if len(raw_bytes) < vertex_count * dtype.itemsize:
                raise ValueError(f"Truncated binary PLY data in {path}")
            data = np.frombuffer(raw_bytes, dtype=dtype, count=vertex_count)
            fields = {name: np.asarray(data[name], dtype=np.float32) for name, _ in props}
        else:
            expected_cols = len(props)
            parsed_rows: list[list[float]] = []
            for line_no, raw_line in enumerate(fh, start=1):
                text = raw_line.decode("ascii", errors="strict").strip()
                if not text:
                    continue
                parts = text.split()
                if len(parts) != expected_cols:
                    raise ValueError(
                        f"Malformed ASCII PLY row {line_no} in {path}: "
                        f"expected {expected_cols} columns, got {len(parts)}"
                    )
                try:
                    parsed_rows.append([float(tok) for tok in parts])
                except ValueError as exc:
                    raise ValueError(f"Non-numeric ASCII PLY value on row {line_no} in {path}") from exc
                if len(parsed_rows) == vertex_count:
                    break
            if len(parsed_rows) != vertex_count:
                raise ValueError(
                    f"Truncated ASCII PLY data in {path}: header declared {vertex_count} vertices, "
                    f"found {len(parsed_rows)}"
                )
            rows = np.asarray(parsed_rows, dtype=np.float32)
            fields = {name: np.ascontiguousarray(rows[:, idx], dtype=np.float32) for idx, (name, _) in enumerate(props)}

    required = ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
    missing = [k for k in required if k not in fields]
    if missing:
        raise ValueError(f"3DGS PLY {path} missing required properties: {missing}")
    for key in required:
        if not np.all(np.isfinite(fields[key])):
            raise ValueError(f"3DGS PLY {path} contains non-finite values in property {key!r}")

    positions = np.ascontiguousarray(np.stack([fields["x"], fields["y"], fields["z"]], axis=-1), dtype=np.float32)
    scales = np.ascontiguousarray(
        np.exp(np.clip(np.stack([fields["scale_0"], fields["scale_1"], fields["scale_2"]], axis=-1), -12.0, 4.0)),
        dtype=np.float32,
    )
    opacities = np.ascontiguousarray(
        1.0 / (1.0 + np.exp(-np.clip(fields["opacity"], -20.0, 20.0))),
        dtype=np.float32,
    )
    # Standard Inria PLY stores rot_0..3 as (w, x, y, z); LambdaRender ek.quat uses (x, y, z, w).
    q_xyzw = np.stack([fields["rot_1"], fields["rot_2"], fields["rot_3"], fields["rot_0"]], axis=-1).astype(np.float32)
    q_norm = np.linalg.norm(q_xyzw, axis=1, keepdims=True)
    valid_q = q_norm[:, 0] > 1e-8
    q_xyzw[valid_q] /= q_norm[valid_q]
    q_xyzw[~valid_q] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    rotations = np.ascontiguousarray(q_xyzw, dtype=np.float32)

    sh_dc = np.ascontiguousarray(np.stack([fields["f_dc_0"], fields["f_dc_1"], fields["f_dc_2"]], axis=-1), dtype=np.float32)

    rest_keys = sorted(
        (k for k in fields if k.startswith("f_rest_")),
        key=lambda s: int(s.split("_")[-1]),
    )
    sh_rest = None
    sh_degree = 0
    if rest_keys and len(rest_keys) % 3 == 0:
        basis_cnt = len(rest_keys) // 3
        deg_map = {3: 1, 8: 2, 15: 3}
        if basis_cnt in deg_map:
            raw_rest = np.stack([fields[k] for k in rest_keys], axis=-1).astype(np.float32)  # [N, 3*B]
            sh_rest = np.ascontiguousarray(raw_rest.reshape(vertex_count, 3, basis_cnt).transpose(0, 2, 1))
            sh_degree = deg_map[basis_cnt]

    return {
        "path": str(path),
        "count": int(vertex_count),
        "sh_degree": int(sh_degree),
        "positions": positions,
        "scales": scales,
        "rotations": rotations,
        "opacities": opacities,
        "sh_dc": sh_dc,
        "sh_rest": sh_rest,
    }


def write_3dgs_ply(
    ply_path: Path,
    positions: np.ndarray,
    scales_linear: np.ndarray,
    rotations_xyzw: np.ndarray,
    opacities_linear: np.ndarray,
    sh_dc: np.ndarray,
) -> Path:
    """Write standard binary_little_endian Inria 3DGS ``.ply`` (SH degree 0)."""
    out = Path(ply_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    n = int(positions.shape[0])
    log_scales = np.log(np.clip(scales_linear, 1e-5, 50.0)).astype(np.float32)
    opa_c = np.clip(opacities_linear, 1e-5, 1.0 - 1e-5).astype(np.float64)
    opa_logit = np.log(opa_c / (1.0 - opa_c)).astype(np.float32)
    q = rotations_xyzw.astype(np.float32)
    q_norm = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(q_norm > 1e-8, q / np.maximum(q_norm, 1e-8), np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))

    prop_names = (
        "x", "y", "z",
        "f_dc_0", "f_dc_1", "f_dc_2",
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    )
    dtype = np.dtype([(name, "<f4") for name in prop_names])
    buf = np.empty(n, dtype=dtype)
    buf["x"], buf["y"], buf["z"] = positions[:, 0], positions[:, 1], positions[:, 2]
    buf["f_dc_0"], buf["f_dc_1"], buf["f_dc_2"] = sh_dc[:, 0], sh_dc[:, 1], sh_dc[:, 2]
    buf["opacity"] = opa_logit
    buf["scale_0"], buf["scale_1"], buf["scale_2"] = log_scales[:, 0], log_scales[:, 1], log_scales[:, 2]
    # Standard PLY stores (w, x, y, z) in rot_0..3.
    buf["rot_0"], buf["rot_1"], buf["rot_2"], buf["rot_3"] = q[:, 3], q[:, 0], q[:, 1], q[:, 2]

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *[f"property float {name}" for name in prop_names],
        "end_header\n",
    ]
    with out.open("wb") as fh:
        fh.write("\n".join(header_lines).encode("ascii"))
        fh.write(buf.tobytes())
    return out


def resolve_view_presets(num_views: int, view_presets: Sequence[str] = ()) -> tuple[str, ...]:
    k = max(1, int(num_views))
    if view_presets:
        names = tuple(str(v).strip() for v in view_presets if str(v).strip())
        if len(names) >= k:
            return names[:k]
        extra = [f"orbit_{i}" for i in range(len(names), k)]
        return names + tuple(extra)
    if k <= len(DEFAULT_VIEW_PRESETS):
        return DEFAULT_VIEW_PRESETS[:k]
    return DEFAULT_VIEW_PRESETS + tuple(f"orbit_{i}" for i in range(len(DEFAULT_VIEW_PRESETS), k))


def build_multiview_cameras(
    cam_pos: np.ndarray,
    cam_lookat: np.ndarray,
    cam_fovy: float,
    num_views: int = 1,
    view_presets: Sequence[str] = (),
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
    """Build ``K`` synchronized camera poses ``(pos, lookat, vfov)`` around the tracked robot.

    View 0 is always the exact trajectory camera (100% aligned with ``MusaBatchCamera``).
    Additional views orbit smoothly relative to View 0 so temporal ReLAX/TAA motion
    vectors remain coherent across every camera index.
    """
    pos0 = tuple(float(x) for x in cam_pos)
    look0 = tuple(float(x) for x in cam_lookat)
    fovy0 = float(cam_fovy)
    if int(num_views) <= 1:
        return [(pos0, look0, fovy0)]

    presets = resolve_view_presets(num_views, view_presets)
    dx = pos0[0] - look0[0]
    dy = pos0[1] - look0[1]
    dz = pos0[2] - look0[2]
    dist0 = max(math.sqrt(dx * dx + dy * dy + dz * dz), 0.35)
    az0_deg = math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 1e-6 else 0.0

    # (d_az_deg, el_deg, dist_scale, lookat_z_offset, vfov_scale)
    preset_table = {
        "elevated": (54.0, 34.0, 1.15, 0.02, 1.0),
        "front_close": (-44.0, 11.0, 0.78, 0.08, 1.0),
        "rear_quarter": (148.0, 22.0, 1.05, 0.0, 1.0),
        "side_left": (90.0, 16.0, 0.96, 0.02, 1.0),
        "side_right": (-90.0, 16.0, 0.96, 0.02, 1.0),
        "top_down": (0.0, 62.0, 1.25, 0.0, 1.0),
    }

    cams: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    for vi, pname in enumerate(presets):
        if vi == 0 and pname == "main":
            cams.append((pos0, look0, fovy0))
            continue
        if pname in preset_table:
            d_az, el_deg, d_scale, z_off, fov_scale = preset_table[pname]
        else:
            d_az = (360.0 * vi) / max(len(presets), 1)
            el_deg = 20.0
            d_scale = 1.02
            z_off = 0.0
            fov_scale = 1.0
        az = math.radians(az0_deg + d_az)
        el = math.radians(el_deg)
        dist = dist0 * d_scale
        look = (look0[0], look0[1], look0[2] + z_off)
        horiz = dist * math.cos(el)
        pos = (
            look[0] + horiz * math.cos(az),
            look[1] + horiz * math.sin(az),
            max(0.22, look[2] + dist * math.sin(el)),
        )
        cams.append((pos, look, fovy0 * fov_scale))
    return cams


# ---------------------------------------------------------------------------
# Lighting & R2S2R Domain Randomization Config
# ---------------------------------------------------------------------------

VALID_DENOISE_MODES = ("none", "oidn", "relax", "relax+taa")


@dataclass(frozen=True)
class RenderJobConfig:
    width: int = 640
    height: int = 360
    spp: int = 16
    denoise: str = "oidn"          # "none" | "oidn" | "relax" | "relax+taa"
    seed: int = 0
    max_bounce: int = 6
    max_diffuse: int = 3
    max_glossy: int = 3
    exposure: float = 0.0          # EV stops
    env_azimuth: float = 0.0       # Degrees around world +Z
    lighting_preset: str = "studio"
    randomize_lighting: bool = False
    randomize_materials: bool = False
    roughness_jitter: float = 0.14
    albedo_jitter: float = 0.15
    rand_seed: int = 42
    output_depth: bool = True
    output_seg: bool = True
    taa_max_accumulated_frames: int = 6
    temporal_warmup: int = 3
    num_views: int = 1
    view_presets: tuple[str, ...] = ()
    bg_3dgs: str | None = None
    bg_3dgs_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bg_3dgs_scale: float = 1.0
    bg_3dgs_rot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bg_3dgs_opacity_scale: float = 1.0
    bg_3dgs_radiance_scale: float = 1.0
    bg_3dgs_color_space: str = "srgb"
    bg_3dgs_cast_shadow: bool = True
    bg_3dgs_receive_shadow: bool = True

    def __post_init__(self) -> None:
        if self.denoise not in VALID_DENOISE_MODES:
            raise ValueError(f"Unsupported denoise mode {self.denoise!r}; expected one of {VALID_DENOISE_MODES}")
        if int(self.num_views) < 1:
            raise ValueError(f"num_views must be >= 1, got {self.num_views}")
        if int(self.temporal_warmup) < 0:
            raise ValueError(f"temporal_warmup must be >= 0, got {self.temporal_warmup}")
        if not 1 <= int(self.taa_max_accumulated_frames) <= 255:
            raise ValueError(f"taa_max_accumulated_frames must be in [1, 255], got {self.taa_max_accumulated_frames}")

    @property
    def is_temporal(self) -> bool:
        return self.denoise in ("relax", "relax+taa")


def _sample_lighting_params(
    cfg: RenderJobConfig,
    cam_dir_xy: tuple[float, float],
    rand_override_seed: int | None = None,
) -> dict[str, Any]:
    """Resolve deterministic studio or randomized R2S2R lighting parameters."""
    fx, fy = cam_dir_xy
    cam_az_deg = math.degrees(math.atan2(fy, fx)) if math.hypot(fx, fy) > 1e-6 else 0.0
    exp_scale = 2.0 ** float(cfg.exposure)

    if not cfg.randomize_lighting:
        az_deg = cam_az_deg + float(cfg.env_azimuth)
        return {
            "preset": cfg.lighting_preset,
            "azimuth_deg": az_deg,
            "dome_intensity": 1.0 * exp_scale,
            "key_intensity": 2.15 * exp_scale,
            "key_color": (1.0, 0.95, 0.89),
            "key_elevation_deg": 50.0,
            "key_rel_az_deg": 38.0,
            "key_angle_deg": 12.0,
            "fill_intensity": 0.72 * exp_scale,
            "fill_color": (0.76, 0.88, 1.0),
            "fill_elevation_deg": 34.0,
            "fill_rel_az_deg": -52.0,
            "fill_angle_deg": 22.0,
            "floor_tint": (1.0, 1.0, 1.0),
            "floor_roughness_offset": 0.0,
        }

    rng = np.random.default_rng(cfg.rand_seed if rand_override_seed is None else rand_override_seed)
    presets = ("studio", "daylight", "warm_lab", "cool_lab")
    preset = str(presets[int(rng.integers(0, len(presets)))])
    az_deg = float(rng.uniform(0.0, 360.0)) + float(cfg.env_azimuth)
    dome_int = float(rng.uniform(0.75, 1.45)) * exp_scale
    key_int = float(rng.uniform(1.6, 4.2)) * exp_scale
    fill_int = float(rng.uniform(0.45, 1.45)) * exp_scale
    # Warm-to-cool color tint variation.
    temp_bias = float(rng.uniform(-0.18, 0.18))
    key_col = (
        float(np.clip(1.0 + temp_bias, 0.75, 1.15)),
        float(np.clip(0.96 - 0.15 * abs(temp_bias), 0.80, 1.05)),
        float(np.clip(0.92 - temp_bias, 0.72, 1.18)),
    )
    fill_col = (
        float(np.clip(0.84 - 0.7 * temp_bias, 0.65, 1.12)),
        float(np.clip(0.90, 0.75, 1.05)),
        float(np.clip(1.0 + 0.6 * temp_bias, 0.75, 1.18)),
    )
    floor_tint = (
        float(rng.uniform(0.78, 1.22)),
        float(rng.uniform(0.78, 1.22)),
        float(rng.uniform(0.78, 1.22)),
    )
    return {
        "preset": preset,
        "azimuth_deg": az_deg,
        "dome_intensity": dome_int,
        "key_intensity": key_int,
        "key_color": key_col,
        "key_elevation_deg": float(rng.uniform(24.0, 70.0)),
        "key_rel_az_deg": float(rng.uniform(-75.0, 75.0)),
        "key_angle_deg": float(rng.uniform(4.0, 18.0)),
        "fill_intensity": fill_int,
        "fill_color": fill_col,
        "fill_elevation_deg": float(rng.uniform(18.0, 58.0)),
        "fill_rel_az_deg": float(rng.uniform(100.0, 240.0)),
        "fill_angle_deg": float(rng.uniform(14.0, 28.0)),
        "floor_tint": floor_tint,
        "floor_roughness_offset": float(rng.uniform(-0.10, 0.16)),
    }


def _direction_from_az_el(az_deg: float, el_deg: float) -> tuple[float, float, float]:
    """Unit vector pointing FROM light TOWARD scene (LambdaRender DirectionalLight.dir)."""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    ce = math.cos(el)
    # Light sits at (cos(el)*cos(az), cos(el)*sin(az), sin(el)); light travels opposite.
    return (-ce * math.cos(az), -ce * math.sin(az), -math.sin(el))


def _z_rot_quat_xyzw(az_deg: float) -> tuple[float, float, float, float]:
    half = 0.5 * math.radians(az_deg)
    return (0.0, 0.0, math.sin(half), math.cos(half))


# ---------------------------------------------------------------------------
# Trajectory bundle loader
# ---------------------------------------------------------------------------

class TrajectoryBundle:
    """Loaded ``export_trajectory.py`` bundle (manifest + numpy transforms)."""

    def __init__(self, trajectory_json: Path):
        self.trajectory_path = Path(trajectory_json).resolve()
        self.bundle_dir = self.trajectory_path.parent
        self.manifest: dict[str, Any] = json.loads(self.trajectory_path.read_text(encoding="utf-8"))
        tr = np.load(self.bundle_dir / self.manifest["transforms_file"])
        self.geom_xpos: np.ndarray = np.asarray(tr["geom_xpos"], dtype=np.float32)       # [T, G, 3]
        self.geom_xmat: np.ndarray = np.asarray(tr["geom_xmat"], dtype=np.float32)       # [T, G, 9]
        self.cam_pos: np.ndarray = np.asarray(tr["cam_pos"], dtype=np.float32)           # [T, 3]
        self.cam_lookat: np.ndarray = np.asarray(tr["cam_lookat"], dtype=np.float32)     # [T, 3]
        self.cam_fovy: np.ndarray = np.asarray(tr["cam_fovy"], dtype=np.float32)         # [T]
        self.num_frames: int = int(self.manifest["num_frames"])
        self.fps: float = float(self.manifest.get("fps", 24.0))
        self.geoms: list[dict[str, Any]] = list(self.manifest["geoms"])
        self.export_to_geom_id: np.ndarray = np.array(
            [int(g["geom_id"]) for g in self.geoms], dtype=np.int32
        )

    @property
    def mean_cam_dir_xy(self) -> tuple[float, float]:
        return (
            float((self.cam_pos[:, 0] - self.cam_lookat[:, 0]).mean()),
            float((self.cam_pos[:, 1] - self.cam_lookat[:, 1]).mean()),
        )

    def frame_transforms_vec7(self, frame_idx: int) -> np.ndarray:
        return pack_rigid_transforms_vec7(self.geom_xpos[frame_idx], self.geom_xmat[frame_idx])


# ---------------------------------------------------------------------------
# Zero-disk streaming H.264 MP4 writer (ffmpeg stdin pipe)
# ---------------------------------------------------------------------------

def find_ffmpeg() -> str:
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("Neither system ffmpeg nor imageio_ffmpeg is available") from exc


class StreamingH264Writer:
    """Zero-disk H.264 MP4 writer piping raw ``rgb24`` buffers directly into ``ffmpeg`` stdin."""

    def __init__(
        self,
        out_mp4: Path,
        width: int,
        height: int,
        fps: float = 24.0,
        crf: int = 19,
        preset: str = "medium",
    ):
        self.out_mp4 = Path(out_mp4).resolve()
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.frames_written = 0
        self.encode_pipe_s = 0.0
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = find_ffmpeg()
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}",
            "-r", f"{self.fps:.6g}",
            "-i", "pipe:0",
            "-an",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", str(int(crf)),
            "-preset", preset,
            "-movflags", "+faststart",
            str(self.out_mp4),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write_frame(self, rgb_u8: np.ndarray) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("StreamingH264Writer is already closed")
        if rgb_u8.shape != (self.height, self.width, 3) or rgb_u8.dtype != np.uint8:
            raise ValueError(f"Expected uint8 ({self.height},{self.width},3), got {rgb_u8.dtype} {rgb_u8.shape}")
        t0 = time.perf_counter()
        self._proc.stdin.write(np.ascontiguousarray(rgb_u8).tobytes())
        self.encode_pipe_s += time.perf_counter() - t0
        self.frames_written += 1

    def close(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self._proc.stdin is not None:
            self._proc.stdin.close()
            self._proc.stdin = None
        stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
        rc = self._proc.wait()
        self.encode_pipe_s += time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"ffmpeg streaming encode failed (rc={rc}):\n{stderr}")
        size_bytes = self.out_mp4.stat().st_size
        return {
            "file": self.out_mp4.name,
            "path": str(self.out_mp4),
            "frames": self.frames_written,
            "fps": self.fps,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
            "pipe_encode_overhead_s": round(self.encode_pipe_s, 4),
        }

    def __enter__(self) -> "StreamingH264Writer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
                self._proc.stdin = None
            if self._proc.poll() is None:
                self._proc.terminate()
                self._proc.wait(timeout=5)
        elif self._proc.stdin is not None:
            self.close()


# ---------------------------------------------------------------------------
# Single-GPU Persistent Worker Implementation (runs inside isolated process)
# ---------------------------------------------------------------------------

def _build_materials_and_lights(
    ek,
    lr,
    manifest: dict[str, Any],
    cfg: RenderJobConfig,
    cam_dir_xy: tuple[float, float],
    device: str,
    rand_override_seed: int | None = None,
) -> tuple[list[Any], list[int], list[Any], Any]:
    """Create PBR materials, per-geom material IDs, and Dome+Directional lights."""
    lparams = _sample_lighting_params(cfg, cam_dir_xy, rand_override_seed=rand_override_seed)
    mat_rng = np.random.default_rng((cfg.rand_seed if rand_override_seed is None else rand_override_seed) + 1009)

    floor_rgb, floor_rough = _create_studio_floor_textures(
        res=1024,
        tint=lparams["floor_tint"],
        roughness_offset=lparams["floor_roughness_offset"],
    )
    floor_mat = lr.Material(
        albedo=ek.array(floor_rgb, dtype=ek.uint8, device=device),
        roughness=ek.array(floor_rough, dtype=ek.float32, device=device),
        metalness=0.05,
        ior=1.5,
    )

    materials: list[Any] = [floor_mat]
    mat_cache: dict[tuple[Any, ...], int] = {}
    geom_mat_ids: list[int] = []

    for ginfo in manifest["geoms"]:
        if ginfo["geom_type"] == "plane":
            geom_mat_ids.append(0)
            continue
        rgba = ginfo["rgba"]
        bname = ginfo.get("body_name", "")
        is_rubber = any(k in bname.lower() for k in ("foot", "ankle_roll", "hand", "palm", "rubber", "toe"))
        key = (round(float(rgba[0]), 2), round(float(rgba[1]), 2), round(float(rgba[2]), 2), is_rubber)
        if key not in mat_cache:
            r, g, b = float(rgba[0]), float(rgba[1]), float(rgba[2])
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            sat = max(r, g, b) - min(r, g, b)
            if sat > 0.15:
                albedo = [r * 0.78, g * 0.78, b * 0.78]
                metallic = 0.14
                roughness = 0.28
            elif luma >= 0.45:
                # Anodized brushed titanium / silver aluminum armor shell.
                albedo = [0.62, 0.66, 0.72]
                metallic = 0.78
                roughness = 0.24
            elif is_rubber:
                # Matte vulcanized rubber soles & grippers.
                albedo = [0.032, 0.035, 0.040]
                metallic = 0.02
                roughness = 0.62
            else:
                # Deep forged carbon / dark anodized actuator housing.
                albedo = [0.048, 0.054, 0.064]
                metallic = 0.20
                roughness = 0.34

            if cfg.randomize_materials:
                scale = float(mat_rng.uniform(1.0 - cfg.albedo_jitter, 1.0 + cfg.albedo_jitter))
                tint_rgb = mat_rng.uniform(1.0 - 0.5 * cfg.albedo_jitter, 1.0 + 0.5 * cfg.albedo_jitter, size=3)
                albedo = [float(np.clip(albedo[c] * scale * tint_rgb[c], 0.015, 0.95)) for c in range(3)]
                roughness = float(np.clip(roughness + float(mat_rng.uniform(-cfg.roughness_jitter, cfg.roughness_jitter)), 0.08, 0.88))
                metallic = float(np.clip(metallic + float(mat_rng.uniform(-0.12, 0.12)), 0.0, 0.95))

            mat_cache[key] = len(materials)
            materials.append(
                lr.Material(
                    albedo=tuple(albedo),
                    roughness=roughness,
                    metalness=metallic,
                    ior=1.5,
                )
            )
        geom_mat_ids.append(mat_cache[key])

    # Procedural HDR DomeLight + soft-shadow Key DirectionalLight + cool Fill DirectionalLight.
    # Zero geometry added to BVH -> 100% clean depth & segmentation alignment!
    hdr = _generate_studio_hdri(width=512, height=256, preset=lparams["preset"], base_gain=1.0)
    dome = lr.DomeLight(
        enable=True,
        castShadow=False,
        color=(1.0, 1.0, 1.0),
        intensity=lparams["dome_intensity"],
        texture=ek.array(hdr, dtype=ek.float32, device=device),
    )
    key_dir = _direction_from_az_el(
        lparams["azimuth_deg"] + lparams["key_rel_az_deg"],
        lparams["key_elevation_deg"],
    )
    fill_dir = _direction_from_az_el(
        lparams["azimuth_deg"] + lparams["fill_rel_az_deg"],
        lparams["fill_elevation_deg"],
    )
    key_light = lr.DirectionalLight(
        enable=True,
        castShadow=True,
        color=lparams["key_color"],
        intensity=lparams["key_intensity"],
        dir=key_dir,
        angle=lparams["key_angle_deg"],
    )
    fill_light = lr.DirectionalLight(
        enable=True,
        castShadow=False,
        color=lparams["fill_color"],
        intensity=lparams["fill_intensity"],
        dir=fill_dir,
        angle=lparams["fill_angle_deg"],
    )
    lights = [dome, key_light, fill_light]

    # Rotate DomeLight around world +Z by azimuth_deg; directional lights already use absolute dir.
    dome_q = _z_rot_quat_xyzw(lparams["azimuth_deg"])
    light_trans_np = np.array(
        [[
            [0.0, 0.0, 0.0, dome_q[0], dome_q[1], dome_q[2], dome_q[3]],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]],
        dtype=np.float32,
    )
    light_trans = ek.array(light_trans_np, dtype=ek.float32, device=device)
    return materials, geom_mat_ids, lights, light_trans


def _build_lr_render_config(lr, cfg: RenderJobConfig):
    out_mask = lr.RenderOutput.COLOR
    if cfg.output_depth:
        out_mask |= lr.RenderOutput.DEPTH
    if cfg.output_seg:
        out_mask |= lr.RenderOutput.SEGMENTATION
    return lr.RenderConfig(
        width=cfg.width,
        height=cfg.height,
        spp=cfg.spp,
        seed=cfg.seed,
        max_bounce=cfg.max_bounce,
        max_diffuse=cfg.max_diffuse,
        max_glossy=cfg.max_glossy,
        max_transmission=0,
        max_transparent=2,
        min_bounce=2,
        clamp_indirect=10.0 * max(1.0, 2.0 ** float(cfg.exposure)),
        output_mask=out_mask,
        enable_oidn_denoising=(cfg.denoise == "oidn"),
        enable_denoising=(cfg.denoise in ("relax", "relax+taa")),
        enable_taa=(cfg.denoise == "relax+taa"),
        taa_max_accumulated_frames=int(cfg.taa_max_accumulated_frames),
    )


def _build_scene_cameras(lr, bundle: TrajectoryBundle, fr: int, cfg: RenderJobConfig) -> list[Any]:
    cam_specs = build_multiview_cameras(
        bundle.cam_pos[fr],
        bundle.cam_lookat[fr],
        float(bundle.cam_fovy[fr]),
        num_views=cfg.num_views,
        view_presets=cfg.view_presets,
    )
    return [
        lr.Camera(pos=pos, lookat=look, up=(0.0, 0.0, 1.0), vfov=vfov, near=0.05, far=35.0)
        for pos, look, vfov in cam_specs
    ]


def _build_gaussians(ek, lr, cfg: RenderJobConfig, device: str) -> tuple[list[Any], dict[str, Any] | None]:
    if not cfg.bg_3dgs:
        return [], None
    gs_data = load_3dgs_ply(Path(cfg.bg_3dgs))
    xform = build_affine_xform_16(
        offset=cfg.bg_3dgs_offset,
        scale=cfg.bg_3dgs_scale,
        rot_deg=cfg.bg_3dgs_rot,
    )
    sh_rest_ek = (
        ek.array(gs_data["sh_rest"], dtype=ek.float32, device=device)
        if gs_data["sh_rest"] is not None
        else None
    )
    rg = lr.RenderGaussian(
        positions=ek.array(gs_data["positions"], dtype=ek.float32, device=device),
        scales=ek.array(gs_data["scales"], dtype=ek.float32, device=device),
        rotations=ek.array(gs_data["rotations"], dtype=ek.float32, device=device),
        opacities=ek.array(gs_data["opacities"], dtype=ek.float32, device=device),
        sh_dc=ek.array(gs_data["sh_dc"], dtype=ek.float32, device=device),
        sh_rest=sh_rest_ek,
        sh_degree=int(gs_data["sh_degree"]),
        model_xform=xform,
        geometry_id=GAUSSIAN_GEOM_ID,
        visible=True,
        opacity_modifier=float(cfg.bg_3dgs_opacity_scale),
        color_space=str(cfg.bg_3dgs_color_space),
        radiance_scale=float(cfg.bg_3dgs_radiance_scale),
        cast_shadow=bool(cfg.bg_3dgs_cast_shadow),
        receive_shadow=bool(cfg.bg_3dgs_receive_shadow),
    )
    meta = {
        "ply_file": Path(gs_data["path"]).name,
        "num_gaussians": int(gs_data["count"]),
        "sh_degree": int(gs_data["sh_degree"]),
        "offset": list(cfg.bg_3dgs_offset),
        "scale": float(cfg.bg_3dgs_scale),
        "rot_deg": list(cfg.bg_3dgs_rot),
    }
    return [rg], meta


def _worker_main(
    worker_id: int,
    gpu_id: int,
    trajectory_json: str,
    cfg_dict: dict[str, Any],
    cmd_q: mp.Queue,
    res_conn: mp_conn.Connection,
) -> None:
    """Persistent single-GPU worker process.

    Pins ``MUSA_VISIBLE_DEVICES`` before importing ``ektro``/``lambdarenderer``,
    initializes the scene, BVH, optional 3DGS, kernels, and denoiser ONCE, then
    services frame/chunk renders and lighting-update commands without restarting.
    """
    os.environ["MUSA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MTHREADS_VISIBLE_DEVICES"] = str(gpu_id)

    t_init0 = time.perf_counter()
    try:
        import ektro as ek
        import lambdarenderer as lr

        cfg = RenderJobConfig(**cfg_dict)
        bundle = TrajectoryBundle(Path(trajectory_json))
        devs = ek.get_devices()
        device = "musa:0" if "musa:0" in devs else ("cuda:0" if "cuda:0" in devs else "cpu")

        materials, geom_mat_ids, lights, light_trans = _build_materials_and_lights(
            ek, lr, bundle.manifest, cfg, bundle.mean_cam_dir_xy, device
        )

        # Build base_geoms: one RenderGeometry per exported geom index so segmentation[:, :, 0]
        # yields exact export_idx (0..G-1), mapping directly to MuJoCo geom_id!
        mesh_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = {}
        base_geoms: list[Any] = []
        for idx, ginfo in enumerate(bundle.geoms):
            verts, faces, normals, uv = _build_geom_mesh_arrays(ginfo, bundle.bundle_dir, mesh_cache)
            base_geoms.append(
                lr.RenderGeometry(
                    positions=ek.array(verts, dtype=ek.float32, device=device),
                    indices=ek.array(faces, dtype=ek.uint32, device=device),
                    normals=ek.array(normals, dtype=ek.float32, device=device),
                    uv=ek.array(uv, dtype=ek.float32, device=device) if uv is not None else None,
                    material_id=geom_mat_ids[idx],
                    geo_flag=True,
                )
            )

        geoms_id_arr = ek.array(np.arange(len(bundle.geoms), dtype=np.uint32), dtype=ek.uint32, device=device)
        init_xform = ek.array(bundle.frame_transforms_vec7(0), dtype=ek.float32, device=device)
        init_cams = _build_scene_cameras(lr, bundle, 0, cfg)
        gaussians, gs_meta = _build_gaussians(ek, lr, cfg, device)

        scene = lr.RenderScene(
            materials=materials,
            cameras_sensor=init_cams,
            lights=lights,
            light_trans=light_trans,
            base_geoms=base_geoms,
            rigid_geoms=[lr.RenderRigidBodyGeometry(geoms_id=geoms_id_arr, transforms=init_xform)],
            gaussians=gaussians,
        )

        render_cfg = _build_lr_render_config(lr, cfg)

        t_renderer0 = time.perf_counter()
        renderer = lr.Renderer(scene, render_cfg, device=device, debug=False)
        # Warm up GPU kernels with 1 frame so cold JIT + denoiser init is accounted cleanly in init_s!
        renderer.set_camera_index(0)
        _warm = renderer.render()
        _ = _warm.display_rgb.to_numpy()
        renderer.reset_accumulation()
        t_init_total = time.perf_counter() - t_init0
        t_renderer_init = time.perf_counter() - t_renderer0

        res_conn.send(
            {
                "type": "ready",
                "worker_id": worker_id,
                "gpu_id": gpu_id,
                "device": device,
                "init_s": round(t_init_total, 4),
                "renderer_warmup_s": round(t_renderer_init, 4),
                "bg_3dgs": gs_meta,
            }
        )

        export_to_geom_id = bundle.export_to_geom_id
        num_geoms = len(export_to_geom_id)

        def _render_step(
            fr: int,
            *,
            return_depth: bool,
            return_seg: bool,
            discard_outputs: bool = False,
        ) -> tuple[list[np.ndarray], list[np.ndarray | None], list[np.ndarray | None], float, float, float]:
            t_f0 = time.perf_counter()
            scene.rigid_geoms[0].transforms = ek.array(
                bundle.frame_transforms_vec7(fr), dtype=ek.float32, device=device
            )
            scene.cameras_sensor = _build_scene_cameras(lr, bundle, fr, cfg)
            renderer.update_scene(scene)
            t_after_upd = time.perf_counter()

            n_views = max(1, int(cfg.num_views))
            rgb_views: list[np.ndarray] = []
            depth_views: list[np.ndarray | None] = []
            seg_views: list[np.ndarray | None] = []
            for vi in range(n_views):
                renderer.set_camera_index(vi)
                result = renderer.render()
                rgb_np = result.display_rgb.to_numpy()
                if discard_outputs:
                    continue
                rgb_views.append(np.ascontiguousarray(rgb_np))

                depth_arr = None
                if return_depth and result.depth is not None:
                    depth_arr = np.ascontiguousarray(result.depth.to_numpy().astype(np.float32))
                depth_views.append(depth_arr)

                seg_geom_arr = None
                if return_seg and result.segmentation is not None:
                    seg_np = result.segmentation.to_numpy()
                    raw_seg = seg_np[:, :, 0]
                    raw_kind = seg_np[:, :, 1]
                    clipped = np.clip(raw_seg, 0, max(num_geoms - 1, 0))
                    mesh_mapped = np.where(raw_seg >= 0, export_to_geom_id[clipped], -1)
                    seg_geom_arr = np.where(raw_kind == 5, SEG_ID_3DGS, mesh_mapped).astype(np.int32)
                seg_views.append(seg_geom_arr)

            t_end = time.perf_counter()
            bvh_ms = (t_after_upd - t_f0) * 1000.0
            views_ms = (t_end - t_after_upd) * 1000.0
            total_ms = (t_end - t_f0) * 1000.0
            return rgb_views, depth_views, seg_views, total_ms, bvh_ms, views_ms

        while True:
            cmd = cmd_q.get()
            if cmd is None or cmd.get("op") == "shutdown":
                break

            op = cmd["op"]
            if op == "reconfigure_lighting":
                new_cfg = RenderJobConfig(**cmd["cfg"])
                cfg = new_cfg
                new_mats, new_mids, new_lights, new_ltrans = _build_materials_and_lights(
                    ek,
                    lr,
                    bundle.manifest,
                    cfg,
                    bundle.mean_cam_dir_xy,
                    device,
                    rand_override_seed=cmd.get("rand_override_seed"),
                )
                scene.materials = new_mats
                for gi, mid in enumerate(new_mids):
                    scene.base_geoms[gi].material_id = mid
                scene.lights = new_lights
                scene.light_trans = new_ltrans
                scene.cameras_sensor = _build_scene_cameras(lr, bundle, 0, cfg)
                new_render_cfg = _build_lr_render_config(lr, cfg)
                need_cfg_update = (
                    new_render_cfg.width != render_cfg.width
                    or new_render_cfg.height != render_cfg.height
                    or new_render_cfg.spp != render_cfg.spp
                    or new_render_cfg.enable_oidn_denoising != render_cfg.enable_oidn_denoising
                    or new_render_cfg.enable_denoising != render_cfg.enable_denoising
                    or new_render_cfg.enable_taa != render_cfg.enable_taa
                    or new_render_cfg.taa_max_accumulated_frames != render_cfg.taa_max_accumulated_frames
                    or new_render_cfg.output_mask != render_cfg.output_mask
                    or new_render_cfg.seed != render_cfg.seed
                )
                if need_cfg_update:
                    render_cfg = new_render_cfg
                    renderer.set_render_config(render_cfg)
                renderer.update_scene(scene)
                if cfg.is_temporal:
                    renderer.reset_accumulation()
                res_conn.send(
                    {
                        "type": "reconfigured",
                        "request_id": int(cmd.get("request_id", 0)),
                        "worker_id": worker_id,
                        "gpu_id": gpu_id,
                    }
                )
                continue

            if op == "render_frame":
                fr = int(cmd["frame_idx"])
                slot_id = int(cmd.get("slot_id", 0))
                req_id = int(cmd.get("request_id", 0))
                return_depth = bool(cmd.get("return_depth", False))
                return_seg = bool(cmd.get("return_seg", False))
                rgb_views, depth_views, seg_views, frame_ms, bvh_ms, views_ms = _render_step(
                    fr, return_depth=return_depth, return_seg=return_seg, discard_outputs=False
                )
                res_conn.send(
                    {
                        "type": "frame",
                        "request_id": req_id,
                        "worker_id": worker_id,
                        "gpu_id": gpu_id,
                        "slot_id": slot_id,
                        "frame_idx": fr,
                        "rgb_u8": rgb_views[0],
                        "depth": depth_views[0],
                        "seg_geom_id": seg_views[0],
                        "rgb_views": rgb_views if len(rgb_views) > 1 else None,
                        "depth_views": depth_views if len(depth_views) > 1 else None,
                        "seg_views": seg_views if len(seg_views) > 1 else None,
                        "frame_ms": frame_ms,
                        "bvh_update_ms": bvh_ms,
                        "views_render_ms": views_ms,
                    }
                )
                continue

            if op == "render_chunk":
                req_id = int(cmd.get("request_id", 0))
                warmup_frames = [int(f) for f in cmd.get("warmup_frames", [])]
                items = [(int(s), int(f)) for s, f in cmd["items"]]
                return_depth = bool(cmd.get("return_depth", False))
                return_seg = bool(cmd.get("return_seg", False))
                if cmd.get("reset_temporal", True):
                    renderer.reset_accumulation()

                warmup_ms = 0.0
                if warmup_frames:
                    t_w0 = time.perf_counter()
                    for wfr in warmup_frames:
                        _render_step(wfr, return_depth=False, return_seg=False, discard_outputs=True)
                    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

                for idx_in_chunk, (slot_id, fr) in enumerate(items):
                    rgb_views, depth_views, seg_views, frame_ms, bvh_ms, views_ms = _render_step(
                        fr, return_depth=return_depth, return_seg=return_seg, discard_outputs=False
                    )
                    res_conn.send(
                        {
                            "type": "frame",
                            "request_id": req_id,
                            "worker_id": worker_id,
                            "gpu_id": gpu_id,
                            "slot_id": slot_id,
                            "frame_idx": fr,
                            "rgb_u8": rgb_views[0],
                            "depth": depth_views[0],
                            "seg_geom_id": seg_views[0],
                            "rgb_views": rgb_views if len(rgb_views) > 1 else None,
                            "depth_views": depth_views if len(depth_views) > 1 else None,
                            "seg_views": seg_views if len(seg_views) > 1 else None,
                            "frame_ms": frame_ms,
                            "bvh_update_ms": bvh_ms,
                            "views_render_ms": views_ms,
                            "chunk_warmup_ms": warmup_ms if idx_in_chunk == 0 else 0.0,
                            "chunk_warmup_frames": len(warmup_frames) if idx_in_chunk == 0 else 0,
                        }
                    )
                continue

        renderer.close()
    except Exception as exc:
        import traceback

        try:
            res_conn.send(
                {
                    "type": "error",
                    "worker_id": worker_id,
                    "gpu_id": gpu_id,
                    "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                }
            )
        except Exception:
            pass
    finally:
        try:
            res_conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Multi-GPU Persistent Worker Pool Coordinator
# ---------------------------------------------------------------------------

class PersistentLambdaRenderPool:
    """Multi-GPU persistent LambdaRender-Ektro worker pool.

    Spawns 1 worker per GPU in ``gpus``. Each worker compiles Ektro kernels,
    uploads the trajectory scene (and optional 3DGS ``.ply``), and initializes
    OIDN or GPU ReLAX/TAA ONCE, then stays warm across multiple
    ``render_frames`` / ``reconfigure_lighting`` calls.
    """

    def __init__(
        self,
        trajectory_json: Path,
        gpus: Sequence[int],
        config: RenderJobConfig,
    ):
        if not gpus:
            raise ValueError("gpus must be a non-empty sequence of physical GPU indices")
        self.trajectory_path = Path(trajectory_json).resolve()
        self.gpus = [int(g) for g in gpus]
        self.config = config
        self.bundle = TrajectoryBundle(self.trajectory_path)
        self._ctx = mp.get_context("spawn")
        self._cmd_queues: list[mp.Queue] = []
        self._res_conns: list[mp_conn.Connection] = []
        self._procs: list[mp.Process] = []
        self._pending_msgs: list[dict[str, Any]] = []
        self._next_req_id = 1
        self._tainted = False
        self._closed = False

        t0 = time.perf_counter()
        cfg_dict = asdict(config)
        for wid, gpu_id in enumerate(self.gpus):
            cq: mp.Queue = self._ctx.Queue()
            parent_conn, child_conn = self._ctx.Pipe(duplex=False)
            p = self._ctx.Process(
                target=_worker_main,
                args=(wid, gpu_id, str(self.trajectory_path), cfg_dict, cq, child_conn),
                daemon=True,
            )
            p.start()
            # Close parent's write handle immediately so OS delivers EOF if worker dies mid-send!
            child_conn.close()
            self._cmd_queues.append(cq)
            self._res_conns.append(parent_conn)
            self._procs.append(p)

        self.worker_init_info: list[dict[str, Any]] = []
        ready_count = 0
        try:
            while ready_count < len(self.gpus):
                msg = self._get_result_or_fail("init")
                if msg["type"] == "error":
                    raise RuntimeError(f"Worker {msg['worker_id']} (GPU {msg['gpu_id']}) init failed:\n{msg['error']}")
                if msg["type"] == "ready":
                    self.worker_init_info.append(msg)
                    ready_count += 1
        except Exception:
            self.close()
            raise
        self.pool_init_wall_s = round(time.perf_counter() - t0, 4)

    def _check_workers_alive(self, stage: str) -> None:
        if self._closed:
            raise RuntimeError(f"Render pool is already closed during {stage}")
        if self._tainted:
            raise RuntimeError(
                f"Render pool is tainted after an aborted in-flight operation; "
                f"close and recreate PersistentLambdaRenderPool before calling {stage}"
            )
        for wid, p in enumerate(self._procs):
            if not p.is_alive():
                conn = self._res_conns[wid]
                try:
                    if conn.poll(0.0):
                        msg = conn.recv()
                        if msg.get("type") == "error":
                            raise RuntimeError(
                                f"Worker {msg['worker_id']} (GPU {msg['gpu_id']}) {stage} failed:\n{msg['error']}"
                            )
                except (EOFError, OSError):
                    pass
                raise RuntimeError(
                    f"Render worker {wid} (GPU {self.gpus[wid]}, pid={p.pid}) exited unexpectedly "
                    f"during {stage} with exitcode={p.exitcode}"
                )

    def _get_result_or_fail(self, stage: str, poll_s: float = 0.5) -> dict[str, Any]:
        if self._pending_msgs:
            return self._pending_msgs.pop(0)
        while True:
            wait_handles: list[Any] = list(self._res_conns) + [p.sentinel for p in self._procs]
            ready = mp_conn.wait(wait_handles, timeout=poll_s)
            if not ready:
                self._check_workers_alive(stage)
                continue
            for wid, conn in enumerate(self._res_conns):
                if conn in ready:
                    try:
                        msg = conn.recv()
                    except (EOFError, OSError) as exc:
                        p = self._procs[wid]
                        p.join(timeout=0.2)
                        raise RuntimeError(
                            f"Render worker {wid} (GPU {self.gpus[wid]}, pid={p.pid}) died mid-transfer "
                            f"during {stage} (exitcode={p.exitcode})"
                        ) from exc
                    self._pending_msgs.append(msg)
            if self._pending_msgs:
                return self._pending_msgs.pop(0)
            # Only process sentinel(s) fired without a readable message -> worker exited!
            self._check_workers_alive(stage)

    def reconfigure_lighting(
        self,
        config: RenderJobConfig,
        rand_override_seed: int | None = None,
    ) -> None:
        """Update lighting / materials / render config across all persistent workers without restart."""
        self._check_workers_alive("reconfigure_lighting")
        req_id = self._next_req_id
        self._next_req_id += 1
        self.config = config
        cfg_dict = asdict(config)
        for cq in self._cmd_queues:
            cq.put(
                {
                    "op": "reconfigure_lighting",
                    "request_id": req_id,
                    "cfg": cfg_dict,
                    "rand_override_seed": rand_override_seed,
                }
            )
        ack = 0
        try:
            while ack < len(self.gpus):
                msg = self._get_result_or_fail("reconfigure_lighting")
                if msg["type"] == "error":
                    raise RuntimeError(f"Worker {msg['worker_id']} reconfigure failed:\n{msg['error']}")
                if msg["type"] == "reconfigured" and int(msg.get("request_id", -1)) == req_id:
                    ack += 1
        except Exception:
            self._tainted = True
            raise

    def render_frames(
        self,
        frame_indices: Sequence[int],
        *,
        out_mp4: Path | None = None,
        fps: float | None = None,
        return_arrays: bool = False,
        return_depth: bool = False,
        return_seg: bool = False,
        out_npz: Path | None = None,
        save_keyframes_dir: Path | None = None,
        save_keyframe_indices: Sequence[int] | None = None,
        reset_temporal: bool = True,
    ) -> dict[str, Any]:
        """Render ``frame_indices`` across all GPUs with optional zero-disk H.264 streaming.

        When ``denoise`` is ``"relax"`` or ``"relax+taa"``, dispatches **contiguous
        per-GPU temporal chunks** with ``temporal_warmup`` leading warmup frames on
        non-first GPUs so temporal motion vectors stay coherent across GPUs with low
        chunk-boundary delta. When ``denoise`` is ``"none"`` or ``"oidn"``, uses
        dynamic round-robin work stealing for near-linear multi-GPU scaling.
        """
        frames = [int(f) for f in frame_indices]
        if not frames:
            raise ValueError("frame_indices must be non-empty")
        total_frames = self.bundle.num_frames
        out_of_range = [f for f in frames if f < 0 or f >= total_frames]
        if out_of_range:
            raise ValueError(
                f"frame_indices contains out-of-range index(es) {out_of_range[:8]} "
                f"(valid range: 0..{total_frames - 1})"
            )
        self._check_workers_alive("render_frames")

        need_depth = bool(return_depth or out_npz is not None or save_keyframes_dir is not None)
        need_seg = bool(return_seg or out_npz is not None or save_keyframes_dir is not None)
        keyframe_set = set(int(k) for k in save_keyframe_indices) if save_keyframe_indices is not None else set()
        has_dups = len(set(frames)) != len(frames)

        # Initialize ALL host-side output resources BEFORE dispatching work to workers
        # so an invalid output path / ffmpeg failure leaves the persistent pool completely clean!
        if save_keyframes_dir is not None:
            Path(save_keyframes_dir).mkdir(parents=True, exist_ok=True)
            from PIL import Image
        else:
            Image = None

        if out_npz is not None:
            npz_path = Path(out_npz).resolve()
            npz_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            npz_path = None

        mp4_writer = (
            StreamingH264Writer(
                out_mp4,
                self.config.width,
                self.config.height,
                fps=self.bundle.fps if fps is None else float(fps),
            )
            if out_mp4 is not None
            else None
        )

        num_workers = len(self.gpus)
        num_views = max(1, int(self.config.num_views))
        pending = list(enumerate(frames))  # (slot_id, frame_idx)
        use_temporal_chunks = self.config.is_temporal
        dispatch_mode = "contiguous_temporal" if use_temporal_chunks else "dynamic_round_robin"

        req_id = self._next_req_id
        self._next_req_id += 1
        next_dispatch = 0
        inflight_per_worker = 2
        total_warmup_frames = 0
        dispatched = False

        reorder_buf: dict[int, np.ndarray] = {}
        next_write_pos = 0

        rgb_out: dict[int, np.ndarray] = {}
        depth_out: dict[int, np.ndarray] = {}
        seg_out: dict[int, np.ndarray] = {}
        rgb_slots_map: dict[int, np.ndarray] = {}
        depth_slots: dict[int, np.ndarray] = {}
        seg_slots: dict[int, np.ndarray] = {}

        # Per-view buffers when num_views > 1 (both frame-keyed and exact slot-ordered!).
        rgb_views_out: dict[int, dict[int, np.ndarray]] = {v: {} for v in range(num_views)}
        depth_views_out: dict[int, dict[int, np.ndarray]] = {v: {} for v in range(num_views)}
        seg_views_out: dict[int, dict[int, np.ndarray]] = {v: {} for v in range(num_views)}
        rgb_views_slots_map: dict[int, dict[int, np.ndarray]] = {v: {} for v in range(num_views)}
        depth_views_slots_map: dict[int, dict[int, np.ndarray]] = {v: {} for v in range(num_views)}
        seg_views_slots_map: dict[int, dict[int, np.ndarray]] = {v: {} for v in range(num_views)}

        per_frame_ms: list[float] = []
        bvh_update_ms_list: list[float] = []
        views_render_ms_list: list[float] = []
        warmup_ms_per_gpu: dict[int, float] = {g: 0.0 for g in self.gpus}
        worker_frame_counts = {g: 0 for g in self.gpus}

        t_render0 = time.perf_counter()
        received = 0
        mp4_meta = None
        try:
            if use_temporal_chunks:
                active_w = min(num_workers, len(pending))
                base, rem = divmod(len(pending), active_w)
                offset = 0
                for wid in range(active_w):
                    sz = base + (1 if wid < rem else 0)
                    chunk_items = pending[offset : offset + sz]
                    w_count = max(0, int(self.config.temporal_warmup))
                    w_start = max(0, offset - w_count)
                    warmup_frames = [frames[k] for k in range(w_start, offset)] if (offset > 0 and w_count > 0) else []
                    total_warmup_frames += len(warmup_frames)
                    self._cmd_queues[wid].put(
                        {
                            "op": "render_chunk",
                            "request_id": req_id,
                            "warmup_frames": warmup_frames,
                            "items": chunk_items,
                            "reset_temporal": bool(reset_temporal),
                            "return_depth": need_depth,
                            "return_seg": need_seg,
                        }
                    )
                    dispatched = True
                    offset += sz
                next_dispatch = len(pending)
            else:
                for wid in range(num_workers):
                    for _ in range(inflight_per_worker):
                        if next_dispatch < len(pending):
                            slot_id, fr = pending[next_dispatch]
                            self._cmd_queues[wid].put(
                                {
                                    "op": "render_frame",
                                    "request_id": req_id,
                                    "slot_id": slot_id,
                                    "frame_idx": fr,
                                    "return_depth": need_depth,
                                    "return_seg": need_seg,
                                }
                            )
                            dispatched = True
                            next_dispatch += 1

            while received < len(frames):
                msg = self._get_result_or_fail("render_frames")
                if msg["type"] == "error":
                    raise RuntimeError(f"Worker {msg['worker_id']} (GPU {msg['gpu_id']}) render failed:\n{msg['error']}")
                if msg["type"] != "frame" or int(msg.get("request_id", -1)) != req_id:
                    continue

                wid = int(msg["worker_id"])
                gpu_id = int(msg["gpu_id"])
                slot_id = int(msg["slot_id"])
                fr = int(msg["frame_idx"])
                rgb_u8 = msg["rgb_u8"]
                per_frame_ms.append(float(msg["frame_ms"]))
                bvh_update_ms_list.append(float(msg.get("bvh_update_ms", 0.0)))
                views_render_ms_list.append(float(msg.get("views_render_ms", 0.0)))
                if msg.get("chunk_warmup_ms", 0.0) > 0.0:
                    warmup_ms_per_gpu[gpu_id] += float(msg["chunk_warmup_ms"])
                worker_frame_counts[gpu_id] += 1
                received += 1

                # Keep this worker fed immediately in dynamic round-robin mode.
                if not use_temporal_chunks and next_dispatch < len(pending):
                    next_slot, next_fr = pending[next_dispatch]
                    self._cmd_queues[wid].put(
                        {
                            "op": "render_frame",
                            "request_id": req_id,
                            "slot_id": next_slot,
                            "frame_idx": next_fr,
                            "return_depth": need_depth,
                            "return_seg": need_seg,
                        }
                    )
                    next_dispatch += 1

                if mp4_writer is not None:
                    reorder_buf[slot_id] = rgb_u8
                    while next_write_pos in reorder_buf:
                        mp4_writer.write_frame(reorder_buf.pop(next_write_pos))
                        next_write_pos += 1

                if return_arrays:
                    rgb_out[fr] = rgb_u8
                    rgb_slots_map[slot_id] = rgb_u8
                    if msg.get("rgb_views") is not None:
                        for vi, vrgb in enumerate(msg["rgb_views"]):
                            rgb_views_out[vi][fr] = vrgb
                            rgb_views_slots_map[vi][slot_id] = vrgb
                    else:
                        rgb_views_out[0][fr] = rgb_u8
                        rgb_views_slots_map[0][slot_id] = rgb_u8
                if (return_depth or out_npz is not None) and msg["depth"] is not None:
                    depth_out[fr] = msg["depth"]
                    depth_slots[slot_id] = msg["depth"]
                    if msg.get("depth_views") is not None:
                        for vi, vd in enumerate(msg["depth_views"]):
                            if vd is not None:
                                depth_views_out[vi][fr] = vd
                                depth_views_slots_map[vi][slot_id] = vd
                if (return_seg or out_npz is not None) and msg["seg_geom_id"] is not None:
                    seg_out[fr] = msg["seg_geom_id"]
                    seg_slots[slot_id] = msg["seg_geom_id"]
                    if msg.get("seg_views") is not None:
                        for vi, vs in enumerate(msg["seg_views"]):
                            if vs is not None:
                                seg_views_out[vi][fr] = vs
                                seg_views_slots_map[vi][slot_id] = vs

                if save_keyframes_dir is not None and Image is not None and (not keyframe_set or fr in keyframe_set):
                    kf_dir = Path(save_keyframes_dir)
                    suffix = f"{fr:04d}_s{slot_id:04d}" if has_dups else f"{fr:04d}"
                    Image.fromarray(rgb_u8).save(kf_dir / f"rgb_{suffix}.png")
                    if msg["depth"] is not None:
                        Image.fromarray(colorize_depth_turbo(msg["depth"])).save(kf_dir / f"depth_vis_{suffix}.png")
                    if msg["seg_geom_id"] is not None:
                        Image.fromarray(colorize_geom_id_seg(msg["seg_geom_id"])).save(kf_dir / f"seg_vis_{suffix}.png")
                    if msg.get("rgb_views") is not None:
                        for vi, vrgb in enumerate(msg["rgb_views"]):
                            Image.fromarray(vrgb).save(kf_dir / f"view{vi}_rgb_{suffix}.png")

            if mp4_writer is not None:
                mp4_meta = mp4_writer.close()
                mp4_writer = None
        except Exception:
            if dispatched and received < len(frames):
                self._tainted = True
            raise
        finally:
            if mp4_writer is not None:
                mp4_writer.__exit__(RuntimeError, RuntimeError("aborted"), None)

        render_wall_s = time.perf_counter() - t_render0

        npz_meta = None
        if npz_path is not None:
            save_dict: dict[str, Any] = {"frame_indices": np.asarray(frames, dtype=np.int32)}
            if len(depth_slots) == len(frames):
                save_dict["depth"] = np.stack([depth_slots[i] for i in range(len(frames))], axis=0)
            if len(seg_slots) == len(frames):
                save_dict["seg_geom_id"] = np.stack([seg_slots[i] for i in range(len(frames))], axis=0)
            np.savez_compressed(npz_path, **save_dict)
            npz_meta = {"path": str(npz_path), "size_bytes": npz_path.stat().st_size}

        total_views_rendered = len(frames) * num_views
        bg_3dgs_info = next((w.get("bg_3dgs") for w in self.worker_init_info if w.get("bg_3dgs")), None)

        summary: dict[str, Any] = {
            "gpus": self.gpus,
            "num_gpus": len(self.gpus),
            "num_frames": len(frames),
            "frame_indices": list(frames),
            "has_duplicate_frames": has_dups,
            "num_views": num_views,
            "view_presets": list(resolve_view_presets(num_views, self.config.view_presets)),
            "total_views_rendered": total_views_rendered,
            "width": self.config.width,
            "height": self.config.height,
            "spp": self.config.spp,
            "denoise": self.config.denoise,
            "dispatch_mode": dispatch_mode,
            "temporal_warmup_frames": total_warmup_frames,
            "temporal_warmup_ms_per_gpu": {str(g): round(ms, 2) for g, ms in warmup_ms_per_gpu.items()},
            "pool_init_wall_s": self.pool_init_wall_s,
            "worker_init_info": self.worker_init_info,
            "render_wall_s": round(render_wall_s, 4),
            "steady_fps": round(len(frames) / max(render_wall_s, 1e-6), 3),
            "effective_view_fps": round(total_views_rendered / max(render_wall_s, 1e-6), 3),
            "mean_worker_frame_ms": round(float(np.mean(per_frame_ms)), 2),
            "p50_worker_frame_ms": round(float(np.median(per_frame_ms)), 2),
            "mean_bvh_update_ms": round(float(np.mean(bvh_update_ms_list)), 2),
            "mean_views_render_ms": round(float(np.mean(views_render_ms_list)), 2),
            "worker_frame_counts": worker_frame_counts,
            "bg_3dgs": bg_3dgs_info,
            "mp4": mp4_meta,
            "npz": npz_meta,
        }
        if return_arrays:
            summary["rgb"] = {f: rgb_out[f] for f in frames}
            summary["rgb_slots"] = [rgb_slots_map[i] for i in range(len(frames))]
            if num_views > 1:
                summary["rgb_views"] = {v: {f: rgb_views_out[v][f] for f in frames} for v in range(num_views)}
                summary["rgb_views_slots"] = {
                    v: [rgb_views_slots_map[v][i] for i in range(len(frames))] for v in range(num_views)
                }
        if return_depth:
            summary["depth"] = {f: depth_out[f] for f in frames if f in depth_out}
            summary["depth_slots"] = [depth_slots[i] for i in range(len(frames)) if i in depth_slots]
            if num_views > 1:
                summary["depth_views"] = {
                    v: {f: depth_views_out[v][f] for f in frames if f in depth_views_out[v]}
                    for v in range(num_views)
                }
                summary["depth_views_slots"] = {
                    v: [depth_views_slots_map[v][i] for i in range(len(frames)) if i in depth_views_slots_map[v]]
                    for v in range(num_views)
                }
        if return_seg:
            summary["seg_geom_id"] = {f: seg_out[f] for f in frames if f in seg_out}
            summary["seg_slots"] = [seg_slots[i] for i in range(len(frames)) if i in seg_slots]
            if num_views > 1:
                summary["seg_views"] = {
                    v: {f: seg_views_out[v][f] for f in frames if f in seg_views_out[v]}
                    for v in range(num_views)
                }
                summary["seg_views_slots"] = {
                    v: [seg_views_slots_map[v][i] for i in range(len(frames)) if i in seg_views_slots_map[v]]
                    for v in range(num_views)
                }
        return summary

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for wid, cq in enumerate(self._cmd_queues):
            if wid < len(self._procs) and self._procs[wid].is_alive():
                try:
                    cq.put_nowait({"op": "shutdown"})
                except Exception:
                    pass
        deadline = time.perf_counter() + 5.0
        for p in self._procs:
            remaining = max(0.0, deadline - time.perf_counter())
            p.join(timeout=remaining)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
            if p.is_alive():
                p.kill()
                p.join(timeout=1.0)
        for conn in self._res_conns:
            try:
                conn.close()
            except Exception:
                pass
        for q in self._cmd_queues:
            try:
                q.cancel_join_thread()
            except Exception:
                pass
            try:
                q.close()
            except Exception:
                pass

    def __enter__(self) -> "PersistentLambdaRenderPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def _parse_gpu_list(raw: str) -> list[int]:
    gpus = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not gpus:
        raise ValueError(f"Invalid --gpus value: {raw!r}")
    return gpus


def _parse_vec3(raw: str, flag_name: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) != 3:
        raise ValueError(f"{flag_name} requires 3 comma-separated floats (x,y,z), got {raw!r}")
    return (parts[0], parts[1], parts[2])


def _resolve_frame_indices(args: argparse.Namespace, total_frames: int) -> list[int]:
    if args.frames:
        return [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    start = max(0, int(args.frame_start))
    end = total_frames if args.frame_end < 0 else min(total_frames, int(args.frame_end))
    return list(range(start, end))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trajectory", type=Path, required=True, help="Path to export_trajectory.py trajectory.json")
    ap.add_argument("--gpus", default="0", help="Comma-separated MTT S5000 GPU indices (e.g. '0' or '0,1')")
    ap.add_argument("--width", type=int, default=0, help="Output width (<=0 uses trajectory camera width)")
    ap.add_argument("--height", type=int, default=0, help="Output height (<=0 uses trajectory camera height)")
    ap.add_argument("--spp", type=int, default=16, help="Samples per pixel")
    ap.add_argument(
        "--denoise",
        choices=list(VALID_DENOISE_MODES),
        default="oidn",
        help="Denoiser backend: none, oidn (CPU OIDN), relax (GPU 6-pass spatiotemporal), or relax+taa (GPU ReLAX + TAA)",
    )
    ap.add_argument("--taa-max-frames", type=int, default=6, help="Max TAA accumulated frames (1..255)")
    ap.add_argument(
        "--temporal-warmup",
        type=int,
        default=3,
        help="Leading warmup frames rendered-and-discarded by non-first GPUs in relax/relax+taa mode",
    )
    ap.add_argument("--num-views", type=int, default=1, help="Synchronized camera views rendered per BVH refit")
    ap.add_argument(
        "--view-presets",
        default="",
        help="Optional comma-separated camera presets (e.g. 'main,elevated,front_close')",
    )
    ap.add_argument("--bg-3dgs", type=Path, default=None, help="Optional 3DGS .ply scene for ray-order composite")
    ap.add_argument("--bg-3dgs-offset", default="0,0,0", help="3DGS world translation offset 'x,y,z' in meters")
    ap.add_argument("--bg-3dgs-scale", type=float, default=1.0, help="3DGS uniform scale factor")
    ap.add_argument("--bg-3dgs-rot", default="0,0,0", help="3DGS XYZ Euler rotation 'rx,ry,rz' in degrees")
    ap.add_argument("--bg-3dgs-opacity-scale", type=float, default=1.0, help="3DGS opacity multiplier")
    ap.add_argument("--bg-3dgs-radiance-scale", type=float, default=1.0, help="3DGS radiance multiplier")
    ap.add_argument("--bg-3dgs-no-shadow", action="store_true", help="Disable 3DGS shadow casting/receiving")
    ap.add_argument("--seed", type=int, default=0, help="Path-tracer RNG seed")
    ap.add_argument("--exposure", type=float, default=0.0, help="Exposure adjustment in EV stops")
    ap.add_argument("--env-azimuth", type=float, default=0.0, help="HDRI + lighting azimuth offset in degrees")
    ap.add_argument(
        "--lighting-preset",
        choices=["studio", "daylight", "warm_lab", "cool_lab"],
        default="studio",
        help="Procedural HDRI studio preset",
    )
    ap.add_argument("--randomize-lighting", action="store_true", help="Enable R2S2R lighting randomization")
    ap.add_argument("--randomize-materials", action="store_true", help="Enable R2S2R PBR material randomization")
    ap.add_argument("--roughness-jitter", type=float, default=0.14)
    ap.add_argument("--albedo-jitter", type=float, default=0.15)
    ap.add_argument("--rand-seed", type=int, default=42, help="Seed for R2S2R randomization")
    ap.add_argument("--frame-start", type=int, default=0)
    ap.add_argument("--frame-end", type=int, default=-1)
    ap.add_argument("--frames", default="", help="Optional comma-separated explicit frame indices")
    ap.add_argument("--out-mp4", type=Path, default=None, help="Zero-disk streaming H.264 MP4 output path")
    ap.add_argument("--fps", type=float, default=0.0, help="Video FPS override (<=0 uses trajectory fps)")
    ap.add_argument("--out-npz", type=Path, default=None, help="Optional compressed .npz path for depth & seg_geom_id")
    ap.add_argument("--save-keyframes-dir", type=Path, default=None, help="Optional directory for keyframe PNG passes")
    ap.add_argument("--save-keyframes", default="", help="Comma-separated keyframe indices to save (empty = all)")
    ap.add_argument("--no-depth", action="store_true", help="Disable depth pass")
    ap.add_argument("--no-seg", action="store_true", help="Disable segmentation pass")
    ap.add_argument("--summary-json", type=Path, default=None, help="Optional JSON summary output path")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    bundle = TrajectoryBundle(args.trajectory)
    width = int(args.width) if args.width > 0 else int(bundle.manifest["camera"]["width"])
    height = int(args.height) if args.height > 0 else int(bundle.manifest["camera"]["height"])
    frames = _resolve_frame_indices(args, bundle.num_frames)
    gpus = _parse_gpu_list(args.gpus)
    view_presets = tuple(x.strip() for x in args.view_presets.split(",") if x.strip()) if args.view_presets else ()

    cfg = RenderJobConfig(
        width=width,
        height=height,
        spp=int(args.spp),
        denoise=args.denoise,
        seed=int(args.seed),
        exposure=float(args.exposure),
        env_azimuth=float(args.env_azimuth),
        lighting_preset=args.lighting_preset,
        randomize_lighting=bool(args.randomize_lighting),
        randomize_materials=bool(args.randomize_materials),
        roughness_jitter=float(args.roughness_jitter),
        albedo_jitter=float(args.albedo_jitter),
        rand_seed=int(args.rand_seed),
        output_depth=not args.no_depth,
        output_seg=not args.no_seg,
        taa_max_accumulated_frames=int(args.taa_max_frames),
        temporal_warmup=int(args.temporal_warmup),
        num_views=int(args.num_views),
        view_presets=view_presets,
        bg_3dgs=str(args.bg_3dgs) if args.bg_3dgs is not None else None,
        bg_3dgs_offset=_parse_vec3(args.bg_3dgs_offset, "--bg-3dgs-offset"),
        bg_3dgs_scale=float(args.bg_3dgs_scale),
        bg_3dgs_rot=_parse_vec3(args.bg_3dgs_rot, "--bg-3dgs-rot"),
        bg_3dgs_opacity_scale=float(args.bg_3dgs_opacity_scale),
        bg_3dgs_radiance_scale=float(args.bg_3dgs_radiance_scale),
        bg_3dgs_cast_shadow=not args.bg_3dgs_no_shadow,
        bg_3dgs_receive_shadow=not args.bg_3dgs_no_shadow,
    )

    kf_indices = [int(x.strip()) for x in args.save_keyframes.split(",") if x.strip()] if args.save_keyframes else None

    with PersistentLambdaRenderPool(args.trajectory, gpus=gpus, config=cfg) as pool:
        summary = pool.render_frames(
            frames,
            out_mp4=args.out_mp4,
            fps=args.fps if args.fps > 0 else None,
            out_npz=args.out_npz,
            save_keyframes_dir=args.save_keyframes_dir,
            save_keyframe_indices=kf_indices,
        )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("LAMBDARENDER_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
