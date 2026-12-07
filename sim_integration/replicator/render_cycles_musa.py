#!/usr/bin/env python3
"""Standalone Blender Cycles MUSA PBR replicator renderer for s5000-sim-lab trajectories.

Invoke with unmodified Blender 4.5.3 LTS / 5.1.x via ``cycles_musa``:
    BLENDER_BIN=/path/to/blender MUSA_VISIBLE_DEVICES=4 \\
      bash /path/to/cycles_musa/scripts/run_blender_musa.sh -b \\
      --python sim_integration/replicator/render_cycles_musa.py -- \\
      --trajectory /path/to/bundle/trajectory.json \\
      --out-dir /path/to/renders --device GPU --samples 16

Zero dependency on ``mjlab``, ``warp``, or ``torch`` inside Blender's Python!
Outputs:
  - Photorealistic OIDN-denoised (or raw) RGB PNGs (``rgb/frame_XXXX.png``)
  - 32-bit exact ``IndexOB`` instance segmentation EXR (``indexob/index_XXXX.exr``)
    + colorized visualization PNG (``indexob_vis/frame_XXXX.png``)
  - 32-bit metric Depth (Z) EXR (``depth/depth_XXXX.exr``)
    + normalized Turbo colormap PNG (``depth_vis/frame_XXXX.png``)
  - Frame-range sharding (``--frame-start``, ``--frame-end``, ``--frames``) for
    single-GPU multi-process parallel rendering (e.g. ``N=4`` workers on 1x S5000).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import bpy
from mathutils import Matrix, Vector
import numpy as np


# ---------------------------------------------------------------------------
# Color maps & EXR post-visualization helpers (pure Blender + NumPy)
# ---------------------------------------------------------------------------

def _indexob_color_lut(max_id: int = 256) -> np.ndarray:
    """Deterministic vivid per-geom RGB palette; index 0=dark sky, 1=slate floor."""
    lut = np.zeros((max(max_id + 1, 256), 3), dtype=np.float32)
    lut[0] = (0.04, 0.05, 0.08)   # background / sky
    lut[1] = (0.16, 0.19, 0.24)   # ground plane (geom_id=0 -> pass_index=1)
    golden = 0.618033988749895
    for idx in range(2, lut.shape[0]):
        h = ((idx - 2) * golden + 0.13) % 1.0
        s = 0.72 + 0.22 * ((idx * 3) % 3) / 2.0
        v = 0.82 + 0.16 * ((idx * 5) % 2)
        # HSV -> RGB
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
        lut[idx] = (r + m, g + m, b + m)
    return lut


def _turbo_colormap(t: np.ndarray) -> np.ndarray:
    """Fast polynomial approximation of Google's Turbo colormap on [0, 1]."""
    x = np.clip(t, 0.0, 1.0).astype(np.float32)
    r = np.clip(0.1357 + x * (4.6154 + x * (-42.6603 + x * (132.1311 + x * (-152.9424 + x * 59.2864)))), 0.0, 1.0)
    g = np.clip(0.0914 + x * (2.1942 + x * (4.8430 + x * (-14.1850 + x * (4.2773 + x * 2.8296)))), 0.0, 1.0)
    b = np.clip(0.1067 + x * (12.6419 + x * (-60.5820 + x * (110.3628 + x * (-89.9031 + x * 27.3482)))), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _load_exr_single_channel(path: Path) -> np.ndarray:
    im = bpy.data.images.load(str(path), check_existing=False)
    w, h = im.size
    ch = im.channels
    buf = np.empty(w * h * ch, dtype=np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    # Blender image pixels are bottom-to-top; keep bottom-to-top when saving back via bpy.data.images.
    return buf.reshape(h, w, ch)[:, :, 0]


def _save_rgb_png_bottom_up(rgb_hw3: np.ndarray, path: Path) -> None:
    h, w, _ = rgb_hw3.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb_hw3, 0.0, 1.0)
    im = bpy.data.images.new("_tmp_vis", width=w, height=h, alpha=True)
    im.colorspace_settings.name = "sRGB"
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(path)
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


# ---------------------------------------------------------------------------
# Geometry builders (exact MuJoCo primitives + triangle meshes)
# ---------------------------------------------------------------------------

def _load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    faces = []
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
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _build_mesh_datablock(name: str, mesh_path: Path) -> bpy.types.Mesh:
    if mesh_path.suffix.lower() == ".obj":
        verts, faces = _load_obj(mesh_path)
    else:
        data = np.load(mesh_path)
        verts = np.asarray(data["vertices"], dtype=np.float32)
        faces = np.asarray(data["faces"], dtype=np.int32)

    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    # Smooth shading on robot shells; add EdgeSplit modifier later for crisp machined bevels.
    if len(me.polygons) > 0:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def _build_capsule_mesh(name: str, radius: float, half_length: float, segs: int = 24, rings: int = 8) -> bpy.types.Mesh:
    """Exact MuJoCo capsule along local Z: cylinder [-half_length, +half_length] + hemispheres."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []

    # Build latitudinal rings from bottom pole (-half_length - radius) to top pole (+half_length + radius).
    ring_specs: list[tuple[float, float]] = []
    for i in range(1, rings + 1):
        theta = -0.5 * math.pi + (0.5 * math.pi * i / rings)
        ring_specs.append((radius * math.cos(theta), -half_length + radius * math.sin(theta)))
    for i in range(0, rings):
        theta = 0.5 * math.pi * i / rings
        ring_specs.append((radius * math.cos(theta), half_length + radius * math.sin(theta)))

    bottom_idx = 0
    verts.append((0.0, 0.0, -half_length - radius))
    for r_xy, z in ring_specs:
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            verts.append((r_xy * math.cos(ang), r_xy * math.sin(ang), z))
    top_idx = len(verts)
    verts.append((0.0, 0.0, half_length + radius))

    # Bottom cap.
    for s in range(segs):
        s_next = (s + 1) % segs
        faces.append((bottom_idx, 1 + s_next, 1 + s))

    # Quad strips between rings.
    n_rings = len(ring_specs)
    for r_idx in range(n_rings - 1):
        base0 = 1 + r_idx * segs
        base1 = 1 + (r_idx + 1) * segs
        for s in range(segs):
            s_next = (s + 1) % segs
            faces.append((base0 + s, base0 + s_next, base1 + s_next, base1 + s))

    # Top cap.
    last_base = 1 + (n_rings - 1) * segs
    for s in range(segs):
        s_next = (s + 1) % segs
        faces.append((last_base + s, last_base + s_next, top_idx))

    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def _create_primitive_object(
    ginfo: dict[str, Any],
    collection: bpy.types.Collection,
    plane_extent: float = 24.0,
) -> bpy.types.Object:
    gtype = ginfo["geom_type"]
    size = ginfo["size"]
    name = f"geom_{ginfo['geom_id']:03d}_{ginfo['geom_name']}"

    if gtype == "plane":
        sx = float(size[0]) if float(size[0]) > 0.1 else plane_extent
        sy = float(size[1]) if float(size[1]) > 0.1 else plane_extent
        me = bpy.data.meshes.new(name)
        verts = [(-sx, -sy, 0.0), (sx, -sy, 0.0), (sx, sy, 0.0), (-sx, sy, 0.0)]
        me.from_pydata(verts, [], [(0, 1, 2, 3)])
        uv_layer = me.uv_layers.new(name="UVMap")
        uvs = [(0.0, 0.0), (sx * 2.0, 0.0), (sx * 2.0, sy * 2.0), (0.0, sy * 2.0)]
        for loop_idx, uv in enumerate(uvs):
            uv_layer.data[loop_idx].uv = uv
        me.update()
        obj = bpy.data.objects.new(name, me)
        collection.objects.link(obj)
        return obj

    if gtype == "capsule":
        me = _build_capsule_mesh(name, max(float(size[0]), 1e-4), max(float(size[1]), 1e-4))
        obj = bpy.data.objects.new(name, me)
        collection.objects.link(obj)
        return obj

    # Use Blender primitives for box, sphere, cylinder, ellipsoid.
    if gtype == "box":
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        obj = bpy.context.active_object
        obj.scale = (max(float(size[0]), 1e-4), max(float(size[1]), 1e-4), max(float(size[2]), 1e-4))
        bpy.ops.object.transform_apply(scale=True)
    elif gtype == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=max(float(size[0]), 1e-4))
        obj = bpy.context.active_object
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    elif gtype == "ellipsoid":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=1.0)
        obj = bpy.context.active_object
        obj.scale = (max(float(size[0]), 1e-4), max(float(size[1]), 1e-4), max(float(size[2]), 1e-4))
        bpy.ops.object.transform_apply(scale=True)
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    elif gtype == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=28, radius=max(float(size[0]), 1e-4), depth=max(2.0 * float(size[1]), 1e-4)
        )
        obj = bpy.context.active_object
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    else:
        bpy.ops.mesh.primitive_cube_add(size=0.1)
        obj = bpy.context.active_object

    obj.name = name
    # Ensure linked exclusively to target collection.
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Studio PBR shaders (100% compatible with cycles_musa optimized & general)
# ---------------------------------------------------------------------------

def _create_studio_floor_image(res: int = 1024) -> bpy.types.Image:
    """Create a crisp architectural robotics-lab floor tile image (packed in-memory)."""
    y, x = np.mgrid[0:res, 0:res].astype(np.float32) / float(res)
    # Subtle micro-concrete / brushed epoxy studio finish in dark-cool slate.
    base = np.full((res, res, 3), [0.16, 0.175, 0.195], dtype=np.float32)
    # Alternating slight tile tonal variation (2x2 tiles per UV unit = 0.5m tiles).
    tx = (x * 2.0).astype(np.int32)
    ty = (y * 2.0).astype(np.int32)
    checker = ((tx + ty) & 1).astype(np.float32)
    base += (checker[:, :, None] - 0.5) * np.array([0.024, 0.025, 0.028], dtype=np.float32)

    # Fine metric grid seams (major at 1m, minor at 0.5m).
    gx_major = np.minimum(x, 1.0 - x)
    gy_major = np.minimum(y, 1.0 - y)
    major_line = ((gx_major < 0.0055) | (gy_major < 0.0055)).astype(np.float32)

    fx_minor = np.abs(((x * 2.0) % 1.0) - 0.5)
    fy_minor = np.abs(((y * 2.0) % 1.0) - 0.5)
    minor_line = ((fx_minor > 0.494) | (fy_minor > 0.494)).astype(np.float32)

    # Subtle cyan-steel accent on major calibration lines, soft graphite on minor seams.
    base = base * (1.0 - 0.35 * minor_line[:, :, None]) + minor_line[:, :, None] * np.array([0.08, 0.09, 0.11], dtype=np.float32)
    base = base * (1.0 - 0.55 * major_line[:, :, None]) + major_line[:, :, None] * np.array([0.28, 0.36, 0.44], dtype=np.float32)

    rgba = np.ones((res, res, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(base, 0.0, 1.0)
    im = bpy.data.images.new("StudioLabFloorTex", width=res, height=res, alpha=True)
    im.colorspace_settings.name = "sRGB"
    im.pixels.foreach_set(rgba.ravel())
    im.pack()
    return im


def _make_studio_floor_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("PBR_StudioFloor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    # Strict cycles_musa optimized-profile parity: coat=0, sheen=0, transmission=0.
    bsdf.inputs["Metallic"].default_value = 0.04
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Transmission Weight"].default_value = 0.0

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    img_node = nt.nodes.new("ShaderNodeTexImage")
    img_node.image = _create_studio_floor_image(1024)
    img_node.extension = "REPEAT"
    nt.links.new(mapping.outputs["Vector"], img_node.inputs["Vector"])
    nt.links.new(img_node.outputs["Color"], bsdf.inputs["Base Color"])

    # Subtle FBM procedural micro-roughness variation for controlled architectural floor reflection.
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.noise_type = "FBM"
    noise.inputs["Scale"].default_value = 3.5
    noise.inputs["Detail"].default_value = 3.0
    noise.inputs["Roughness"].default_value = 0.55
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.34, 0.34, 0.34, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.46, 0.46, 0.46, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_robot_pbr_material(name: str, rgba: list[float], body_name: str = "") -> bpy.types.Material:
    """Create anodized aluminum / matte carbon / rubber / satin accent PBR shader.

    Uses only SVM opcodes preserved by cycles_musa's default ``optimized`` profile
    (Principled BSDF without coat/sheen/transmission + 3D FBM Noise + ColorRamp + Bump),
    guaranteeing maximum GPU speed AND ~50 dB GPU-vs-CPU parity.
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Transmission Weight"].default_value = 0.0

    r, g, b = float(rgba[0]), float(rgba[1]), float(rgba[2])
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    sat = max(r, g, b) - min(r, g, b)
    is_rubber = any(k in body_name.lower() for k in ("foot", "ankle_roll", "hand", "palm", "rubber", "toe"))

    if sat > 0.15:
        # Colored accent part (industrial satin coating).
        base_col = (r * 0.72, g * 0.72, b * 0.72, 1.0)
        metallic = 0.12
        r_min, r_max = 0.26, 0.36
        noise_scale = 28.0
        bump_str = 0.008
    elif luma >= 0.45:
        # Anodized brushed titanium / silver aluminum armor shell.
        base_col = (0.56, 0.60, 0.65, 1.0)
        metallic = 0.76
        r_min, r_max = 0.23, 0.33
        noise_scale = 36.0
        bump_str = 0.006
    elif is_rubber:
        # Matte vulcanized rubber grip / foot sole.
        base_col = (0.022, 0.024, 0.028, 1.0)
        metallic = 0.02
        r_min, r_max = 0.56, 0.70
        noise_scale = 55.0
        bump_str = 0.014
    else:
        # Deep matte forged carbon / dark anodized gunmetal actuator housing.
        base_col = (0.028, 0.032, 0.038, 1.0)
        metallic = 0.10
        r_min, r_max = 0.34, 0.46
        noise_scale = 44.0
        bump_str = 0.009

    bsdf.inputs["Base Color"].default_value = base_col
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = 0.44

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.noise_type = "FBM"
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.6
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (r_min, r_min, r_min, 1.0)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (r_max, r_max, r_max, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_str
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Studio lighting, camera, and Cycles configuration
# ---------------------------------------------------------------------------

def _lookat_matrix_4x4(pos: Sequence[float], target: Sequence[float], up=(0.0, 0.0, 1.0)) -> Matrix:
    """OpenGL/MuJoCo/Blender camera transform matrix (+X right, +Y up, -Z forward)."""
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    fwd = t - p
    fn = np.linalg.norm(fwd)
    fwd = np.array([1.0, 0.0, 0.0]) if fn < 1e-12 else fwd / fn
    right = np.cross(fwd, u)
    rn = np.linalg.norm(right)
    if rn < 1e-8:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        rn = np.linalg.norm(right)
    right /= rn
    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)
    rot = np.column_stack([right, cam_up, -fwd])
    mat = Matrix.Identity(4)
    for r in range(3):
        for c in range(3):
            mat[r][c] = float(rot[r, c])
        mat[r][3] = float(p[r])
    return mat


def _add_area_light(
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    energy: float,
    color: tuple[float, float, float],
    size_x: float,
    size_y: float,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.color = color
    ldata.shape = "RECTANGLE"
    ldata.size = size_x
    ldata.size_y = size_y
    if hasattr(ldata, "spread"):
        ldata.spread = math.radians(105.0)
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    lobj.matrix_world = _lookat_matrix_4x4(location, target)
    collection.objects.link(lobj)
    return lobj


def _setup_studio_lighting_and_world(
    scene: bpy.types.Scene,
    center_xy: tuple[float, float],
    cam_dir_xy: tuple[float, float],
    col: bpy.types.Collection,
):
    cx, cy = center_xy
    target = (cx, cy, 0.75)

    # Align 3-point softbox rig to the mean camera direction so Key/Fill/Rim always sculpt the front hero view.
    fx, fy = cam_dir_xy
    fn = math.hypot(fx, fy)
    if fn < 1e-6:
        fx, fy = 1.0, 0.0
    else:
        fx, fy = fx / fn, fy / fn
    rx, ry = -fy, fx  # Camera-right in world XY

    def _rel(fwd_m: float, right_m: float, z_m: float) -> tuple[float, float, float]:
        return (cx + fwd_m * fx + right_m * rx, cy + fwd_m * fy + right_m * ry, z_m)

    # 3-point robotics studio softbox rig: warm key (front-right), cool fill (front-left), crisp rim (rear).
    _add_area_light(
        "StudioKeyLight",
        location=_rel(2.6, 2.3, 3.0),
        target=target,
        energy=260.0,
        color=(1.0, 0.94, 0.86),
        size_x=2.2,
        size_y=1.6,
        collection=col,
    )
    _add_area_light(
        "StudioFillLight",
        location=_rel(2.2, -2.8, 2.1),
        target=target,
        energy=125.0,
        color=(0.74, 0.87, 1.0),
        size_x=2.8,
        size_y=1.8,
        collection=col,
    )
    _add_area_light(
        "StudioRimLight",
        location=_rel(-2.6, -1.5, 2.5),
        target=(cx, cy, 0.88),
        energy=280.0,
        color=(0.82, 0.92, 1.0),
        size_x=2.2,
        size_y=0.9,
        collection=col,
    )
    _add_area_light(
        "StudioOverheadStrip",
        location=_rel(0.2, 0.0, 4.0),
        target=target,
        energy=95.0,
        color=(0.96, 0.98, 1.0),
        size_x=2.6,
        size_y=0.8,
        collection=col,
    )

    # Clean dark-studio ambient world (keeps IndexOB=0 clean background while providing subtle bounce).
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.038, 0.046, 0.062, 1.0)
    bg.inputs["Strength"].default_value = 0.75
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _configure_cycles(scene: bpy.types.Scene, args: argparse.Namespace) -> None:
    scene.render.engine = "CYCLES"
    if args.device == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        cuda_devs = [d for d in prefs.devices if d.type == "CUDA"]
        if not cuda_devs:
            raise RuntimeError("No CUDA/MUSA Cycles device found! Ensure cycles_musa shim is loaded.")
        for d in prefs.devices:
            d.use = (d.type == "CUDA")
        scene.cycles.device = "GPU"
    else:
        scene.cycles.device = "CPU"

    scene.render.threads_mode = "FIXED"
    scene.render.threads = int(args.threads)
    scene.render.resolution_x = int(args.width)
    scene.render.resolution_y = int(args.height)
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = bool(args.persistent)

    scene.cycles.samples = int(args.samples)
    scene.cycles.seed = int(args.seed)
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_light_tree = False  # Identical light sampling across CPU & cycles_musa optimized profile
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.light_sampling_threshold = 0.01

    scene.cycles.use_denoising = bool(args.denoise)
    if args.denoise:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_use_gpu = False
        scene.cycles.denoising_prefilter = "FAST"

    # Photographic tone mapping (AgX in Blender 4.5+ / Standard fallback).
    try:
        scene.view_settings.view_transform = args.view_transform
        if args.view_transform == "AgX":
            scene.view_settings.look = "AgX - Medium High Contrast"
        else:
            scene.view_settings.look = "None"
    except Exception:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    scene.view_settings.exposure = float(args.exposure)

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15


def _setup_compositor_passes(
    scene: bpy.types.Scene,
    indexob_dir: Path | None,
    depth_dir: Path | None,
) -> tuple[Any, Any]:
    layer = next(v for v in scene.view_layers if v.use)
    layer.use_pass_object_index = indexob_dir is not None
    layer.use_pass_z = depth_dir is not None
    if hasattr(layer, "pass_alpha_threshold"):
        layer.pass_alpha_threshold = 0.01
    if hasattr(layer, "update_render_passes"):
        layer.update_render_passes()

    if indexob_dir is None and depth_dir is None:
        scene.use_nodes = False
        return None, None

    scene.use_nodes = True
    scene.render.use_compositing = True
    tree = scene.node_tree
    tree.nodes.clear()

    rl = tree.nodes.new("CompositorNodeRLayers")
    rl.scene = scene
    rl.layer = layer.name

    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], comp.inputs["Image"])

    idx_out = None
    if indexob_dir is not None:
        indexob_dir.mkdir(parents=True, exist_ok=True)
        idx_out = tree.nodes.new("CompositorNodeOutputFile")
        idx_out.base_path = str(indexob_dir)
        idx_out.format.file_format = "OPEN_EXR"
        idx_out.format.color_depth = "32"
        idx_out.format.color_mode = "BW"
        idx_out.format.exr_codec = "NONE"
        idx_out.file_slots[0].path = "index_"
        tree.links.new(rl.outputs["IndexOB"], idx_out.inputs[0])

    depth_out = None
    if depth_dir is not None:
        depth_dir.mkdir(parents=True, exist_ok=True)
        depth_out = tree.nodes.new("CompositorNodeOutputFile")
        depth_out.base_path = str(depth_dir)
        depth_out.format.file_format = "OPEN_EXR"
        depth_out.format.color_depth = "32"
        depth_out.format.color_mode = "BW"
        depth_out.format.exr_codec = "NONE"
        depth_out.file_slots[0].path = "depth_"
        tree.links.new(rl.outputs["Depth"], depth_out.inputs[0])

    return idx_out, depth_out


def _geom_matrix_4x4(xpos: np.ndarray, xmat9: np.ndarray) -> Matrix:
    r = xmat9.reshape(3, 3)
    return Matrix(
        (
            (float(r[0, 0]), float(r[0, 1]), float(r[0, 2]), float(xpos[0])),
            (float(r[1, 0]), float(r[1, 1]), float(r[1, 2]), float(xpos[1])),
            (float(r[2, 0]), float(r[2, 1]), float(r[2, 2]), float(xpos[2])),
            (0.0, 0.0, 0.0, 1.0),
        )
    )


def _resolve_frames(args: argparse.Namespace, total_frames: int) -> list[int]:
    if args.frames:
        return [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    start = max(0, int(args.frame_start))
    end = total_frames if args.frame_end < 0 else min(total_frames, int(args.frame_end))
    return list(range(start, end))


def render_trajectory(args: argparse.Namespace) -> dict[str, Any]:
    t0_load = time.perf_counter()

    traj_path = Path(args.trajectory).resolve()
    bundle_dir = traj_path.parent
    manifest = json.loads(traj_path.read_text(encoding="utf-8"))
    transforms = np.load(bundle_dir / manifest["transforms_file"])
    geom_xpos = transforms["geom_xpos"]      # [T, G, 3]
    geom_xmat = transforms["geom_xmat"]      # [T, G, 9]
    cam_pos = transforms["cam_pos"]          # [T, 3]
    cam_lookat = transforms["cam_lookat"]    # [T, 3]
    cam_fovy = transforms["cam_fovy"]        # [T]

    total_frames = int(manifest["num_frames"])
    frames = _resolve_frames(args, total_frames)
    if not frames:
        raise ValueError(f"No frames selected (total_frames={total_frames})")

    # Reset scene to a clean empty stage.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = scene.collection

    # Build cached materials & mesh datablocks.
    floor_mat = _make_studio_floor_material()
    mesh_cache: dict[int, bpy.types.Mesh] = {}
    mat_cache: dict[tuple[Any, ...], bpy.types.Material] = {}
    geom_objects: list[bpy.types.Object] = []

    for ginfo in manifest["geoms"]:
        gtype = ginfo["geom_type"]
        if gtype == "mesh":
            mid = int(ginfo["mesh_id"])
            if mid not in mesh_cache:
                mesh_cache[mid] = _build_mesh_datablock(f"mj_mesh_{mid:03d}", bundle_dir / ginfo["mesh_file"])
            obj = bpy.data.objects.new(f"geom_{ginfo['geom_id']:03d}_{ginfo['geom_name']}", mesh_cache[mid])
            col.objects.link(obj)
            # Crisp machined edges without losing smooth curved surfaces.
            mod = obj.modifiers.new(name="EdgeSplit", type="EDGE_SPLIT")
            mod.split_angle = math.radians(38.0)
            mod.use_edge_angle = True
        else:
            obj = _create_primitive_object(ginfo, col)

        obj.pass_index = int(ginfo["pass_index"])

        if gtype == "plane":
            obj.data.materials.append(floor_mat)
        else:
            rgba = ginfo["rgba"]
            bname = ginfo.get("body_name", "")
            is_rubber = any(k in bname.lower() for k in ("foot", "ankle_roll", "hand", "palm", "rubber", "toe"))
            key = (round(rgba[0], 2), round(rgba[1], 2), round(rgba[2], 2), is_rubber)
            if key not in mat_cache:
                mat_cache[key] = _make_robot_pbr_material(f"PBR_Mat_{len(mat_cache):02d}", rgba, bname)
            obj.data.materials.append(mat_cache[key])

        geom_objects.append(obj)

    # Create camera matching MuJoCo vertical FOV exactly.
    cam_data = bpy.data.cameras.new("ReplicatorCamera")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("ReplicatorCamera", cam_data)
    col.objects.link(cam_obj)
    scene.camera = cam_obj

    # Center studio lighting around mean robot lookat XY, aligned with mean camera direction.
    center_xy = (float(cam_lookat[:, 0].mean()), float(cam_lookat[:, 1].mean()))
    cam_dir_xy = (
        float((cam_pos[:, 0] - cam_lookat[:, 0]).mean()),
        float((cam_pos[:, 1] - cam_lookat[:, 1]).mean()),
    )
    _setup_studio_lighting_and_world(scene, center_xy, cam_dir_xy, col)

    # Override resolution from trajectory if user left width/height <= 0.
    if args.width <= 0:
        args.width = int(manifest["camera"]["width"])
    if args.height <= 0:
        args.height = int(manifest["camera"]["height"])

    _configure_cycles(scene, args)

    out_dir = Path(args.out_dir).resolve()
    rgb_dir = out_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    indexob_dir = (out_dir / "indexob") if args.indexob else None
    depth_dir = (out_dir / "depth") if args.depth else None
    indexob_vis_dir = (out_dir / "indexob_vis") if (args.indexob and args.save_pass_vis) else None
    depth_vis_dir = (out_dir / "depth_vis") if (args.depth and args.save_pass_vis) else None
    if indexob_vis_dir is not None:
        indexob_vis_dir.mkdir(parents=True, exist_ok=True)
    if depth_vis_dir is not None:
        depth_vis_dir.mkdir(parents=True, exist_ok=True)

    _setup_compositor_passes(scene, indexob_dir, depth_dir)
    load_s = time.perf_counter() - t0_load

    lut = _indexob_color_lut(max(int(g["pass_index"]) for g in manifest["geoms"]) + 8)
    per_frame_s: list[float] = []
    steady_start_ts: float | None = None

    for idx, fr in enumerate(frames):
        if idx == 1 or (idx == 0 and len(frames) == 1):
            steady_start_ts = time.monotonic()

        # Apply exact MuJoCo frame transforms.
        scene.frame_set(fr)
        for g_i, obj in enumerate(geom_objects):
            obj.matrix_world = _geom_matrix_4x4(geom_xpos[fr, g_i], geom_xmat[fr, g_i])

        fovy_deg = float(cam_fovy[fr])
        cam_data.lens = 24.0 / (2.0 * math.tan(math.radians(fovy_deg) * 0.5))
        cam_obj.matrix_world = _lookat_matrix_4x4(cam_pos[fr], cam_lookat[fr])

        scene.render.filepath = str(rgb_dir / f"frame_{fr:04d}.png")
        tf0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - tf0
        per_frame_s.append(dt)
        print(f"FRAME_DONE frame={fr} idx={idx} sec={dt:.4f}", flush=True)

        # Optional human-readable PNG visualizations of 32-bit EXR passes.
        if indexob_dir is not None and indexob_vis_dir is not None:
            exr_path = indexob_dir / f"index_{fr:04d}.exr"
            if exr_path.exists():
                idx_arr = np.rint(_load_exr_single_channel(exr_path)).astype(np.int32)
                idx_clamped = np.clip(idx_arr, 0, lut.shape[0] - 1)
                _save_rgb_png_bottom_up(lut[idx_clamped], indexob_vis_dir / f"frame_{fr:04d}.png")

        if depth_dir is not None and depth_vis_dir is not None:
            exr_path = depth_dir / f"depth_{fr:04d}.exr"
            if exr_path.exists():
                z = _load_exr_single_channel(exr_path)
                valid = np.isfinite(z) & (z < 50.0) & (z > 0.0)
                norm = np.zeros_like(z, dtype=np.float32)
                if np.any(valid):
                    z_min = float(args.depth_min_vis)
                    z_max = float(args.depth_max_vis)
                    # Near = bright warm, far = deep cool (inverted Turbo matches robotics conventions).
                    norm[valid] = 1.0 - np.clip((z[valid] - z_min) / max(z_max - z_min, 1e-4), 0.0, 1.0)
                vis = _turbo_colormap(norm)
                vis[~valid] = (0.04, 0.05, 0.08)
                _save_rgb_png_bottom_up(vis, depth_vis_dir / f"frame_{fr:04d}.png")

    steady_end_ts = time.monotonic()
    steady = per_frame_s[1:] if len(per_frame_s) > 1 else per_frame_s
    steady_sorted = sorted(steady)
    mean_s = sum(steady) / len(steady)
    med_s = steady_sorted[len(steady_sorted) // 2]

    summary = {
        "device": args.device,
        "threads": int(args.threads),
        "width": int(args.width),
        "height": int(args.height),
        "samples": int(args.samples),
        "denoise": bool(args.denoise),
        "indexob": bool(args.indexob),
        "depth": bool(args.depth),
        "load_s": round(load_s, 4),
        "frames": frames,
        "per_frame_s": [round(x, 4) for x in per_frame_s],
        "warmup_ms": round(per_frame_s[0] * 1000.0, 2),
        "steady_mean_ms": round(mean_s * 1000.0, 2),
        "steady_median_ms": round(med_s * 1000.0, 2),
        "steady_fps": round(1.0 / mean_s, 4) if mean_s > 0 else 0.0,
        "steady_start_ts": steady_start_ts,
        "steady_end_ts": steady_end_ts,
    }
    if args.timings_json:
        Path(args.timings_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("TIMING_SUMMARY", json.dumps(summary), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trajectory", required=True, help="Path to trajectory.json")
    ap.add_argument("--out-dir", required=True, help="Output directory for renders")
    ap.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--width", type=int, default=0, help="Override render width (0 = trajectory.json)")
    ap.add_argument("--height", type=int, default=0, help="Override render height (0 = trajectory.json)")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--denoise", type=int, default=1)
    ap.add_argument("--indexob", type=int, default=1)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--save-pass-vis", type=int, default=1, help="Also save colorized PNGs for IndexOB & Depth")
    ap.add_argument("--depth-min-vis", type=float, default=1.0)
    ap.add_argument("--depth-max-vis", type=float, default=5.5)
    ap.add_argument("--persistent", type=int, default=1)
    ap.add_argument("--view-transform", default="AgX")
    ap.add_argument("--exposure", type=float, default=0.05)
    ap.add_argument("--frame-start", type=int, default=0, help="Inclusive start frame index (for sharding)")
    ap.add_argument("--frame-end", type=int, default=-1, help="Exclusive end frame index (-1 = all)")
    ap.add_argument("--frames", default="", help="Optional comma-separated explicit frame indices")
    ap.add_argument("--timings-json", default="", help="Optional output JSON for render timing summary")
    return ap.parse_args(argv)


if __name__ == "__main__":
    render_trajectory(parse_args())
