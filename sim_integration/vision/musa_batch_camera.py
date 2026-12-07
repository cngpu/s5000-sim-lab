"""Zero-EGL pure-MUSA batched vision & raycast sensor engine on MTT S5000.

Provides:
- ``MusaSceneBVH``: Shared multi-world Warp BVH + per-mesh cubql BVH with exact
  asymmetric-mesh bounds (fixes centroid clipping on meshes whose vertices are
  not centered at the geom origin, e.g., 32/35 Unitree G1 meshes).
- ``MusaBatchCamera``: Single-kernel fused raycast + shading engine outputting
  zero-copy PyTorch MUSA tensors (``depth``, ``normal``, ``seg_geom_id``,
  ``rgb``, and ``rgbd_chw``) for fixed, body-attached ego-centric, or
  body-tracking third-person cameras.
- ``MusaLidarSensor``: Batched multi-ring LiDAR and yaw-aligned terrain
  height-scan sensor outputting zero-copy ``ranges``, ``hit_points``,
  ``normals``, and ``geom_ids``.
- ``MjlabVisionWrapper``: Non-invasive wrapper attaching cameras and LiDAR
  sensors (sharing one BVH) to any ``mjlab`` ``ManagerBasedRlEnv`` on the
  shared MUSA external stream with zero host synchronization.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Literal, Sequence, Tuple

import mujoco
import mujoco_warp as mjw
from mujoco_warp._src import bvh as mjw_bvh
from mujoco_warp._src.ray import _ray_eliminate, ray_geom, ray_mesh_with_bvh
from mujoco_warp._src.types import MJ_MAXVAL, Data, GeomType, Model, vec6
import numpy as np
import torch
import warp as wp

wp.set_module_options({"enable_backward": False})


# ---------------------------------------------------------------------------
# Helpers: geometry, streams, geom-group masks, body lookup
# ---------------------------------------------------------------------------

def get_shared_torch_stream(device: str | wp.Device) -> torch.cuda.Stream:
    """Return a PyTorch stream matching Warp's active MUSA/CUDA stream."""
    wp_dev = wp.get_device(device)
    raw_stream = wp.get_stream(wp_dev).cuda_stream
    # Resolve matching PyTorch device string (musa:N on Moore Threads, cuda:N otherwise).
    probe = wp.to_torch(wp.zeros(1, dtype=wp.float32, device=wp_dev))
    if not raw_stream:
        return torch.cuda.default_stream(probe.device)
    return torch.cuda.ExternalStream(raw_stream, device=probe.device)


def quat_wxyz_to_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to a 3x3 float64 rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def lookat_rotation_matrix(
    pos: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Build OpenGL/MuJoCo camera rotation matrix (+X right, +Y up, -Z forward)."""
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)

    forward = t - p
    fn = np.linalg.norm(forward)
    if fn < 1e-12:
        forward = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        forward = forward / fn

    right = np.cross(forward, u)
    rn = np.linalg.norm(right)
    if rn < 1e-8:
        # Forward nearly parallel to up; choose fallback up vector.
        alt_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, alt_up)
        rn = np.linalg.norm(right)
    right = right / rn
    cam_up = np.cross(right, forward)
    cam_up = cam_up / np.linalg.norm(cam_up)

    # Columns are [+X (right), +Y (up), +Z (-forward)].
    return np.column_stack([right, cam_up, -forward])


def _geom_groups_to_vec6(geom_groups: Sequence[int] | None) -> vec6:
    """Convert geom group tuple to mujoco_warp vec6 (-1 include all, 0 exclude, 1 include)."""
    if geom_groups is None:
        return vec6(-1.0, -1.0, -1.0, -1.0, -1.0, -1.0)
    mask = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for g in geom_groups:
        if 0 <= int(g) <= 5:
            mask[int(g)] = 1.0
    return vec6(*mask)


def resolve_body_id(mj_model: mujoco.MjModel, body: int | str) -> int:
    """Resolve a MuJoCo body ID from int, exact name, or unique suffix (e.g. 'torso_link')."""
    if isinstance(body, (int, np.integer)):
        bid = int(body)
        if not (0 <= bid < mj_model.nbody):
            raise ValueError(f"body_id {bid} out of range [0, {mj_model.nbody})")
        return bid
    # Exact match first.
    try:
        return int(mj_model.body(body).id)
    except KeyError:
        pass
    # Unique suffix match (handles mjlab entity prefixes like 'robot/torso_link').
    matches = [
        i
        for i in range(mj_model.nbody)
        if mj_model.body(i).name.endswith(f"/{body}") or mj_model.body(i).name == body
    ]
    if len(matches) == 1:
        return matches[0]
    avail = [mj_model.body(i).name for i in range(mj_model.nbody)]
    raise KeyError(f"Body {body!r} not found (matches={matches}). Available: {avail}")


def _to_wp_vec3(v: Sequence[float]) -> wp.vec3:
    return wp.vec3(float(v[0]), float(v[1]), float(v[2]))


def _to_wp_mat33(m: np.ndarray) -> wp.mat33:
    a = np.asarray(m, dtype=np.float32).reshape(3, 3)
    return wp.mat33(
        float(a[0, 0]), float(a[0, 1]), float(a[0, 2]),
        float(a[1, 0]), float(a[1, 1]), float(a[1, 2]),
        float(a[2, 0]), float(a[2, 1]), float(a[2, 2]),
    )


def _geom_groups_to_bitmask(geom_groups: Sequence[int] | None) -> int:
    """Convert geom group tuple to a 6-bit mask (0x3F = include all)."""
    if geom_groups is None:
        return 0x3F
    mask = 0
    for g in geom_groups:
        gi = int(g)
        if 0 <= gi <= 5:
            mask |= 1 << gi
    return mask


# ---------------------------------------------------------------------------
# Native MTT S5000 (mp_31) SMEM-BVH Backend Loader (Auto-JIT + Graceful Fallback)
# ---------------------------------------------------------------------------

_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_LIB_CHECKED: bool = False
_NATIVE_LIB_PATH: Path | None = None
_SMEM_STACK_DEPTH = 32


def _configure_native_lib_signatures(lib: ctypes.CDLL) -> None:
    c_u64 = ctypes.c_uint64
    c_i32 = ctypes.c_int32
    c_u32 = ctypes.c_uint32
    c_f32 = ctypes.c_float
    c_vp = ctypes.c_void_p
    p_u64 = ctypes.POINTER(c_u64)
    p_i32 = ctypes.POINTER(c_i32)
    p_f32 = ctypes.POINTER(c_f32)

    lib.musa_vision_extract_scene_bvh.argtypes = [
        c_u64, c_u64, c_u64, c_i32, p_u64, p_u64, p_u64, p_i32,
    ]
    lib.musa_vision_extract_scene_bvh.restype = ctypes.c_int

    lib.musa_vision_build_mesh_atlas.argtypes = [
        c_i32, p_u64, p_u64, p_u64, p_i32,
        c_i32, p_u64, p_u64, p_u64, p_i32,
        p_i32, p_i32, p_i32,
    ]
    lib.musa_vision_build_mesh_atlas.restype = c_vp

    lib.musa_vision_destroy_mesh_atlas.argtypes = [c_vp]
    lib.musa_vision_destroy_mesh_atlas.restype = None

    lib.musa_vision_launch_camera.argtypes = [
        c_vp, c_vp, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64,
        c_u64, c_u64, c_u64, c_u64,
        c_u64, c_u64, c_u64, c_u64, c_u64,
        c_u64, ctypes.c_int,
        c_u32, ctypes.c_int, ctypes.c_int, c_f32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f32, c_f32,
        ctypes.c_int, ctypes.c_int,
        p_f32, p_f32, p_f32,
        c_f32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_f32, p_f32,
        c_u64, c_u64, c_u64, c_u64, c_u64,
    ]
    lib.musa_vision_launch_camera.restype = ctypes.c_int

    lib.musa_vision_launch_lidar.argtypes = [
        c_vp, c_vp, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64,
        c_u64, c_u64, c_u64, c_u64,
        c_u64, c_u64, c_u64, c_u64, c_u64,
        c_u64, ctypes.c_int,
        c_u32, ctypes.c_int, ctypes.c_int, c_f32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        p_f32, p_f32, c_f32,
        c_u64, c_u64,
        c_u64, c_u64, c_u64, c_u64,
    ]
    lib.musa_vision_launch_lidar.restype = ctypes.c_int

    lib.musa_vision_query_kernel_stats.argtypes = [
        ctypes.c_int, p_i32, p_i32, p_i32, p_i32, p_i32,
    ]
    lib.musa_vision_query_kernel_stats.restype = ctypes.c_int


def _resolve_native_cache_dir() -> Path:
    for env_key in ("MUSA_VISION_CACHE_DIR", "WARP_CACHE_DIR", "WARP_CACHE_PATH"):
        val = os.environ.get(env_key)
        if val:
            return Path(val) / "musa_vision_native"
    kcd = getattr(wp.config, "kernel_cache_dir", None)
    if kcd:
        return Path(kcd) / "musa_vision_native"
    return Path.home() / ".cache" / "musa_vision_native"


def _load_native_vision_lib() -> ctypes.CDLL | None:
    """Load or auto-JIT-compile the native mp_31 SMEM-BVH shared library.

    Returns ``None`` cleanly on non-MUSA hosts or if ``mcc`` is unavailable so
    callers fall back transparently to the pure-Warp backend.
    """
    global _NATIVE_LIB, _NATIVE_LIB_CHECKED, _NATIVE_LIB_PATH
    if _NATIVE_LIB_CHECKED:
        return _NATIVE_LIB

    here = Path(__file__).resolve().parent
    src_path = here / "musa_bvh_raycast.mu"
    build_script = here / "build_vision_kernel.sh"
    arch = os.environ.get("MUSA_VISION_ARCH", "mp_31")

    # Optional explicit .so override.
    override_so = os.environ.get("MUSA_VISION_NATIVE_SO")
    if override_so and Path(override_so).is_file():
        try:
            lib = ctypes.CDLL(override_so)
            _configure_native_lib_signatures(lib)
            _NATIVE_LIB = lib
            _NATIVE_LIB_PATH = Path(override_so)
            _NATIVE_LIB_CHECKED = True
            return _NATIVE_LIB
        except (OSError, AttributeError):
            pass

    if not src_path.is_file():
        _NATIVE_LIB_CHECKED = True
        return None

    h = hashlib.sha256()
    h.update(src_path.read_bytes())
    if build_script.is_file():
        h.update(build_script.read_bytes())
    h.update(arch.encode("utf-8"))
    digest = h.hexdigest()[:16]

    cache_dir = _resolve_native_cache_dir()
    so_path = cache_dir / f"libmusa_bvh_raycast_{arch}_{digest}.so"

    if not so_path.is_file():
        musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
        mcc_path = musa_home / "bin" / "mcc"
        if not (mcc_path.is_file() and os.access(mcc_path, os.X_OK) and build_script.is_file()):
            _NATIVE_LIB_CHECKED = True
            return None
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["MUSA_VISION_ARCH"] = arch
            env["MUSA_HOME"] = str(musa_home)
            if "TMPDIR" not in env:
                env["TMPDIR"] = str(cache_dir)
            subprocess.run(
                ["bash", str(build_script), str(so_path)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
        except Exception:
            _NATIVE_LIB_CHECKED = True
            return None

    try:
        lib = ctypes.CDLL(str(so_path))
        _configure_native_lib_signatures(lib)
        _NATIVE_LIB = lib
        _NATIVE_LIB_PATH = so_path
    except (OSError, AttributeError):
        _NATIVE_LIB = None
        _NATIVE_LIB_PATH = None
    _NATIVE_LIB_CHECKED = True
    return _NATIVE_LIB


def get_native_kernel_stats() -> dict[str, dict[str, Any]] | None:
    """Query hardware register, local-spill, SMEM, and occupancy stats for native mp_31 kernels."""
    lib = _load_native_vision_lib()
    if lib is None:
        return None
    names = (
        "render_camera_mesh_plane",
        "render_camera_prim",
        "render_camera_mixed",
        "lidar_scan_mesh_plane",
        "lidar_scan_prim",
        "lidar_scan_mixed",
    )
    out: dict[str, dict[str, Any]] = {}
    for kid, name in enumerate(names):
        regs = ctypes.c_int32()
        lmem = ctypes.c_int32()
        smem = ctypes.c_int32()
        ab = ctypes.c_int32()
        mt = ctypes.c_int32()
        rc = lib.musa_vision_query_kernel_stats(
            kid,
            ctypes.byref(regs),
            ctypes.byref(lmem),
            ctypes.byref(smem),
            ctypes.byref(ab),
            ctypes.byref(mt),
        )
        if rc == 0:
            occ = 100.0 * (ab.value * 128) / max(mt.value, 1)
            out[name] = {
                "regs": int(regs.value),
                "priv_bytes": int(lmem.value),
                "smem_bytes": int(smem.value),
                "active_blocks_per_sm": int(ab.value),
                "max_threads_per_sm": int(mt.value),
                "occupancy_pct": round(occ, 2),
            }
    return out


# ---------------------------------------------------------------------------
# Warp kernels: exact scene BVH bounds, camera ray+shade, LiDAR raycast
# ---------------------------------------------------------------------------

@wp.func
def _aabb_box(pos: wp.vec3, rot: wp.mat33, half: wp.vec3) -> Tuple[wp.vec3, wp.vec3]:
    """Tight world-space AABB of an oriented box centered at `pos` with half-extents `half`."""
    ex = (
        wp.abs(rot[0, 0]) * half[0]
        + wp.abs(rot[0, 1]) * half[1]
        + wp.abs(rot[0, 2]) * half[2]
    )
    ey = (
        wp.abs(rot[1, 0]) * half[0]
        + wp.abs(rot[1, 1]) * half[1]
        + wp.abs(rot[1, 2]) * half[2]
    )
    ez = (
        wp.abs(rot[2, 0]) * half[0]
        + wp.abs(rot[2, 1]) * half[1]
        + wp.abs(rot[2, 2]) * half[2]
    )
    ext = wp.vec3(ex, ey, ez)
    return pos - ext, pos + ext


@wp.kernel
def _compute_exact_bvh_bounds(
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_xpos: wp.array2d[wp.vec3],
    geom_xmat: wp.array2d[wp.mat33],
    bvh_ngeom: int,
    enabled_geom_ids: wp.array[int],
    mesh_local_center: wp.array[wp.vec3],
    mesh_local_half: wp.array[wp.vec3],
    hfield_bounds_size: wp.array[wp.vec3],
    lower_out: wp.array[wp.vec3],
    upper_out: wp.array[wp.vec3],
    group_out: wp.array[int],
):
    worldid, geom_local_id = wp.tid()
    geom_id = enabled_geom_ids[geom_local_id]
    pos = geom_xpos[worldid, geom_id]
    rot = geom_xmat[worldid, geom_id]
    size = geom_size[worldid % geom_size.shape[0], geom_id]
    gtype = geom_type[geom_id]

    lower = pos
    upper = pos
    eps = wp.vec3(1.0e-3, 1.0e-3, 1.0e-3)

    if gtype == GeomType.SPHERE:
        r = size[0]
        ext = wp.vec3(r, r, r)
        lower = pos - ext
        upper = pos + ext
    elif gtype == GeomType.CAPSULE:
        r = size[0]
        hl = size[1]
        zaxis = wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
        p1 = pos - zaxis * hl
        p2 = pos + zaxis * hl
        inf_r = wp.vec3(r, r, r)
        lower = wp.min(p1, p2) - inf_r
        upper = wp.max(p1, p2) + inf_r
    elif gtype == GeomType.PLANE:
        sx = size[0]
        sy = size[1]
        if sx <= 0.0 or sy <= 0.0:
            sx = 1000.0
            sy = 1000.0
        lower, upper = _aabb_box(pos, rot, wp.vec3(sx, sy, 0.01))
    elif gtype == GeomType.BOX:
        lower, upper = _aabb_box(pos, rot, size)
    elif gtype == GeomType.ELLIPSOID:
        row0 = wp.vec3(rot[0, 0] * size[0], rot[0, 1] * size[1], rot[0, 2] * size[2])
        row1 = wp.vec3(rot[1, 0] * size[0], rot[1, 1] * size[1], rot[1, 2] * size[2])
        row2 = wp.vec3(rot[2, 0] * size[0], rot[2, 1] * size[1], rot[2, 2] * size[2])
        ext = wp.vec3(wp.length(row0), wp.length(row1), wp.length(row2))
        lower = pos - ext
        upper = pos + ext
    elif gtype == GeomType.CYLINDER:
        r = size[0]
        hh = size[1]
        ax = wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
        bx = wp.vec3(rot[0, 0], rot[1, 0], rot[2, 0])
        by = wp.vec3(rot[0, 1], rot[1, 1], rot[2, 1])
        rx = r * wp.sqrt(bx[0] * bx[0] + by[0] * by[0])
        ry = r * wp.sqrt(bx[1] * bx[1] + by[1] * by[1])
        rz = r * wp.sqrt(bx[2] * bx[2] + by[2] * by[2])
        ext = wp.vec3(rx + hh * wp.abs(ax[0]), ry + hh * wp.abs(ax[1]), rz + hh * wp.abs(ax[2]))
        lower = pos - ext
        upper = pos + ext
    elif gtype == GeomType.MESH:
        did = geom_dataid[worldid % geom_dataid.shape[0], geom_id]
        if did >= 0:
            world_center = pos + rot @ mesh_local_center[did]
            lower, upper = _aabb_box(world_center, rot, mesh_local_half[did])
    elif gtype == GeomType.HFIELD:
        did = geom_dataid[worldid % geom_dataid.shape[0], geom_id]
        if did >= 0:
            hs = hfield_bounds_size[did]
            hcenter = pos + wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2]) * hs[2]
            lower, upper = _aabb_box(hcenter, rot, hs)

    idx = worldid * bvh_ngeom + geom_local_id
    lower_out[idx] = lower - eps
    upper_out[idx] = upper + eps
    group_out[idx] = worldid


@wp.func
def _trace_single_ray(
    bvh_ngeom: int,
    body_weldid: wp.array[int],
    geom_type: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_matid: wp.array2d[int],
    geom_group: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    geom_rgba: wp.array2d[wp.vec4],
    mat_rgba: wp.array2d[wp.vec4],
    geom_xpos: wp.array2d[wp.vec3],
    geom_xmat: wp.array2d[wp.mat33],
    bvh_id: wp.uint64,
    group_root: wp.array[int],
    enabled_geom_ids: wp.array[int],
    mesh_bvh_id: wp.array[wp.uint64],
    hfield_bvh_id: wp.array[wp.uint64],
    worldid: int,
    ray_origin: wp.vec3,
    ray_dir: wp.vec3,
    geomgroup: vec6,
    flg_static: bool,
    bodyexclude: int,
    max_dist: float,
) -> Tuple[float, int, wp.vec3]:
    """Trace one ray against world `worldid` using the scene + mesh BVHs."""
    min_dist = max_dist
    min_geomid = int(-1)
    min_normal = wp.vec3(0.0, 0.0, 0.0)

    query = wp.bvh_query_ray(bvh_id, ray_origin, ray_dir, group_root[worldid])
    bounds_nr = int(0)

    w_dataid = worldid % geom_dataid.shape[0]
    w_matid = worldid % geom_matid.shape[0]
    w_size = worldid % geom_size.shape[0]
    w_rgba = worldid % geom_rgba.shape[0]
    w_mrgba = worldid % mat_rgba.shape[0]

    while wp.bvh_query_next(query, bounds_nr, min_dist):
        bvh_local = bounds_nr - (worldid * bvh_ngeom)
        geomid = enabled_geom_ids[bvh_local]

        if _ray_eliminate(
            body_weldid,
            geom_bodyid,
            geom_matid[w_matid],
            geom_group,
            geom_rgba[w_rgba],
            mat_rgba[w_mrgba],
            geomid,
            geomgroup,
            flg_static,
            bodyexclude,
        ):
            continue

        pos = geom_xpos[worldid, geomid]
        mat = geom_xmat[worldid, geomid]
        gtype = geom_type[geomid]

        dist = float(-1.0)
        normal = wp.vec3(0.0, 0.0, 0.0)

        if gtype == GeomType.MESH or gtype == GeomType.HFIELD:
            bvh_ids = mesh_bvh_id if gtype == GeomType.MESH else hfield_bvh_id
            did = geom_dataid[w_dataid, geomid]
            if did >= 0:
                t, n, _u, _v, _f, _mid = ray_mesh_with_bvh(
                    bvh_ids,
                    did,
                    pos,
                    mat,
                    ray_origin,
                    ray_dir,
                    min_dist,
                    True,
                )
                dist = t
                normal = n
        else:
            dist, normal = ray_geom(pos, mat, geom_size[w_size, geomid], ray_origin, ray_dir, gtype)

        if dist >= 0.0 and dist < min_dist:
            min_dist = dist
            min_geomid = geomid
            min_normal = normal

    if min_geomid >= 0:
        nlen = wp.length(min_normal)
        if nlen > 1.0e-8:
            min_normal = min_normal / nlen
        return min_dist, min_geomid, min_normal
    return -1.0, -1, wp.vec3(0.0, 0.0, 0.0)


@wp.func
def _shade_hit(
    geom_type: wp.array[int],
    geom_matid: wp.array2d[int],
    geom_rgba: wp.array2d[wp.vec4],
    mat_rgba: wp.array2d[wp.vec4],
    geom_xpos: wp.array2d[wp.vec3],
    geom_xmat: wp.array2d[wp.mat33],
    worldid: int,
    geomid: int,
    hit_dist: float,
    hit_point: wp.vec3,
    normal: wp.vec3,
    ray_dir: wp.vec3,
    checkerboard_ground: bool,
    checker_tile_size: float,
    light_dir: wp.vec3,
) -> wp.vec3:
    """Physically grounded Lambertian + hemisphere ambient + Blinn-Phong + ground checker shading."""
    w_matid = worldid % geom_matid.shape[0]
    matid = geom_matid[w_matid, geomid]
    if matid >= 0:
        rgba = mat_rgba[worldid % mat_rgba.shape[0], matid]
    else:
        rgba = geom_rgba[worldid % geom_rgba.shape[0], geomid]

    albedo = wp.vec3(rgba[0], rgba[1], rgba[2])

    # Optional crisp procedural checkerboard on ground planes so robot motion is obvious.
    if checkerboard_ground and geom_type[geomid] == GeomType.PLANE:
        pos = geom_xpos[worldid, geomid]
        rot = geom_xmat[worldid, geomid]
        local_p = wp.transpose(rot) @ (hit_point - pos)
        ix = int(wp.floor(local_p[0] / checker_tile_size))
        iy = int(wp.floor(local_p[1] / checker_tile_size))
        parity = (ix + iy) & 1
        # Smooth distance fade to prevent high-frequency horizon aliasing.
        fade = wp.exp(-0.045 * hit_dist)
        c_light = wp.vec3(0.76, 0.80, 0.85)
        c_dark = wp.vec3(0.50, 0.56, 0.63)
        c_mid = wp.vec3(0.63, 0.68, 0.74)
        tile_col = c_light if parity == 0 else c_dark
        albedo = c_mid * (1.0 - fade) + tile_col * fade

    # Ensure shading normal faces the viewer for two-sided visual readability.
    n = normal
    if wp.dot(n, ray_dir) > 0.0:
        n = -n

    view_dir = -ray_dir

    # Hemisphere ambient (sky tint overhead, warm bounce from ground).
    up_factor = 0.5 * (n[2] + 1.0)
    ambient = wp.vec3(0.20, 0.23, 0.28) * (1.0 - up_factor) + wp.vec3(0.32, 0.36, 0.42) * up_factor

    # Key directional sun light (Lambertian + Blinn-Phong specular).
    ndotl = wp.max(wp.dot(n, light_dir), 0.0)
    half_vec = wp.normalize(light_dir + view_dir)
    spec = wp.pow(wp.max(wp.dot(n, half_vec), 0.0), 32.0) * 0.24

    # Soft opposite fill light so shadowed faces retain crisp 3D shading.
    fill_dir = wp.normalize(wp.vec3(-light_dir[0], -light_dir[1], 0.35))
    fill_ndotl = wp.max(wp.dot(n, fill_dir), 0.0) * 0.22

    # Gentle height-dependent ground contact cue (subtle ambient occlusion near z=0).
    ao = 0.86 + 0.14 * wp.clamp(hit_point[2] * 2.5, 0.0, 1.0)

    diffuse_term = ambient + wp.vec3(0.74, 0.73, 0.70) * ndotl + wp.vec3(0.55, 0.62, 0.72) * fill_ndotl
    color = wp.cw_mul(albedo, diffuse_term) * ao + wp.vec3(spec, spec, spec)

    # Gentle atmospheric distance fog blending toward horizon sky.
    fog = 1.0 - wp.exp(-0.018 * hit_dist)
    horizon_sky = wp.vec3(0.72, 0.80, 0.90)
    color = color * (1.0 - fog) + horizon_sky * fog

    return wp.vec3(
        wp.clamp(color[0], 0.0, 1.0),
        wp.clamp(color[1], 0.0, 1.0),
        wp.clamp(color[2], 0.0, 1.0),
    )


@wp.func
def _sky_color(ray_dir: wp.vec3) -> wp.vec3:
    t = wp.clamp(ray_dir[2] * 1.4 + 0.12, 0.0, 1.0)
    horizon = wp.vec3(0.76, 0.83, 0.92)
    zenith = wp.vec3(0.28, 0.46, 0.74)
    return horizon * (1.0 - t) + zenith * t


@wp.func
def _compute_camera_pose(
    track_mode: int,
    body_id: int,
    body_xpos: wp.array2d[wp.vec3],
    body_xmat: wp.array2d[wp.mat33],
    local_pos: wp.vec3,
    local_rot: wp.mat33,
    target_offset: wp.vec3,
    worldid: int,
) -> Tuple[wp.vec3, wp.mat33]:
    """Resolve camera (pos, rot) in world frame.

    track_mode:
      0 = fixed world camera
      1 = rigid body-attached ego-centric camera
      2 = world-offset chase camera tracking body position + target_offset
    """
    if track_mode == 0 or body_id < 0:
        return local_pos, local_rot

    bpos = body_xpos[worldid, body_id]
    if track_mode == 1:
        bmat = body_xmat[worldid, body_id]
        return bpos + bmat @ local_pos, bmat @ local_rot

    # track_mode == 2: chase camera at bpos + local_pos looking at bpos + target_offset
    cam_pos = bpos + local_pos
    target = bpos + target_offset
    fwd = target - cam_pos
    flen = wp.length(fwd)
    if flen < 1.0e-8:
        return cam_pos, local_rot
    fwd = fwd / flen
    up = wp.vec3(0.0, 0.0, 1.0)
    right = wp.cross(fwd, up)
    rlen = wp.length(right)
    if rlen < 1.0e-6:
        right = wp.cross(fwd, wp.vec3(0.0, 1.0, 0.0))
        rlen = wp.length(right)
    right = right / rlen
    cam_up = wp.normalize(wp.cross(right, fwd))
    neg_fwd = -fwd
    cam_rot = wp.mat33(
        right[0], cam_up[0], neg_fwd[0],
        right[1], cam_up[1], neg_fwd[1],
        right[2], cam_up[2], neg_fwd[2],
    )
    return cam_pos, cam_rot


@wp.kernel
def _render_camera_kernel(
    # Model / BVH
    bvh_ngeom: int,
    body_weldid: wp.array[int],
    geom_type: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_matid: wp.array2d[int],
    geom_group: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    geom_rgba: wp.array2d[wp.vec4],
    mat_rgba: wp.array2d[wp.vec4],
    # Data
    geom_xpos: wp.array2d[wp.vec3],
    geom_xmat: wp.array2d[wp.mat33],
    body_xpos: wp.array2d[wp.vec3],
    body_xmat: wp.array2d[wp.mat33],
    # BVH handles
    bvh_id: wp.uint64,
    group_root: wp.array[int],
    enabled_geom_ids: wp.array[int],
    mesh_bvh_id: wp.array[wp.uint64],
    hfield_bvh_id: wp.array[wp.uint64],
    # Camera parameters
    width: int,
    height: int,
    half_w: float,
    half_h: float,
    track_mode: int,
    body_id: int,
    local_pos: wp.vec3,
    local_rot: wp.mat33,
    target_offset: wp.vec3,
    geomgroup: vec6,
    flg_static: bool,
    bodyexclude: int,
    max_dist: float,
    miss_depth: float,
    z_depth: bool,
    render_rgb: bool,
    write_rgbd_chw: bool,
    checkerboard_ground: bool,
    checker_tile_size: float,
    light_dir: wp.vec3,
    # Outputs
    depth_out: wp.array3d[float],
    normal_out: wp.array3d[wp.vec3],
    seg_out: wp.array3d[int],
    rgb_out: wp.array3d[wp.vec3],
    rgbd_chw_out: wp.array4d[float],
):
    worldid, pixid = wp.tid()
    py = pixid // width
    px = pixid % width

    cam_pos, cam_rot = _compute_camera_pose(
        track_mode, body_id, body_xpos, body_xmat, local_pos, local_rot, target_offset, worldid
    )

    u = (float(px) + 0.5) / float(width)
    v = (float(py) + 0.5) / float(height)
    cx = (2.0 * u - 1.0) * half_w
    cy = (1.0 - 2.0 * v) * half_h
    ray_cam = wp.normalize(wp.vec3(cx, cy, -1.0))
    ray_dir = wp.normalize(cam_rot @ ray_cam)

    hit_dist, hit_gid, hit_normal = _trace_single_ray(
        bvh_ngeom,
        body_weldid,
        geom_type,
        geom_bodyid,
        geom_dataid,
        geom_matid,
        geom_group,
        geom_size,
        geom_rgba,
        mat_rgba,
        geom_xpos,
        geom_xmat,
        bvh_id,
        group_root,
        enabled_geom_ids,
        mesh_bvh_id,
        hfield_bvh_id,
        worldid,
        cam_pos,
        ray_dir,
        geomgroup,
        flg_static,
        bodyexclude,
        max_dist,
    )

    if hit_gid >= 0:
        out_d = hit_dist * (-ray_cam[2]) if z_depth else hit_dist
        depth_out[worldid, py, px] = out_d
        normal_out[worldid, py, px] = hit_normal
        seg_out[worldid, py, px] = hit_gid
        norm_d = wp.clamp(out_d / max_dist, 0.0, 1.0)
        if render_rgb:
            hit_pt = cam_pos + ray_dir * hit_dist
            col = _shade_hit(
                geom_type,
                geom_matid,
                geom_rgba,
                mat_rgba,
                geom_xpos,
                geom_xmat,
                worldid,
                hit_gid,
                hit_dist,
                hit_pt,
                hit_normal,
                ray_dir,
                checkerboard_ground,
                checker_tile_size,
                light_dir,
            )
            rgb_out[worldid, py, px] = col
            if write_rgbd_chw:
                rgbd_chw_out[worldid, 0, py, px] = col[0]
                rgbd_chw_out[worldid, 1, py, px] = col[1]
                rgbd_chw_out[worldid, 2, py, px] = col[2]
                rgbd_chw_out[worldid, 3, py, px] = norm_d
    else:
        depth_out[worldid, py, px] = miss_depth
        normal_out[worldid, py, px] = wp.vec3(0.0, 0.0, 0.0)
        seg_out[worldid, py, px] = -1
        if render_rgb:
            col = _sky_color(ray_dir)
            rgb_out[worldid, py, px] = col
            if write_rgbd_chw:
                rgbd_chw_out[worldid, 0, py, px] = col[0]
                rgbd_chw_out[worldid, 1, py, px] = col[1]
                rgbd_chw_out[worldid, 2, py, px] = col[2]
                rgbd_chw_out[worldid, 3, py, px] = 1.0


@wp.kernel
def _lidar_scan_kernel(
    # Model / BVH
    bvh_ngeom: int,
    body_weldid: wp.array[int],
    geom_type: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_matid: wp.array2d[int],
    geom_group: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    geom_rgba: wp.array2d[wp.vec4],
    mat_rgba: wp.array2d[wp.vec4],
    # Data
    geom_xpos: wp.array2d[wp.vec3],
    geom_xmat: wp.array2d[wp.mat33],
    body_xpos: wp.array2d[wp.vec3],
    body_xmat: wp.array2d[wp.mat33],
    # BVH handles
    bvh_id: wp.uint64,
    group_root: wp.array[int],
    enabled_geom_ids: wp.array[int],
    mesh_bvh_id: wp.array[wp.uint64],
    hfield_bvh_id: wp.array[wp.uint64],
    # LiDAR configuration
    align_mode: int,  # 0=world, 1=body rigid, 2=body yaw-only
    body_id: int,
    mount_pos: wp.vec3,
    mount_rot: wp.mat33,
    local_origins: wp.array[wp.vec3],
    local_dirs: wp.array[wp.vec3],
    geomgroup: vec6,
    flg_static: bool,
    bodyexclude: int,
    max_dist: float,
    miss_range: float,
    # Outputs
    ranges_out: wp.array2d[float],
    hit_points_out: wp.array2d[wp.vec3],
    normals_out: wp.array2d[wp.vec3],
    geomids_out: wp.array2d[int],
):
    worldid, rayid = wp.tid()

    base_pos = mount_pos
    base_rot = mount_rot
    if align_mode == 1 and body_id >= 0:
        bpos = body_xpos[worldid, body_id]
        bmat = body_xmat[worldid, body_id]
        base_pos = bpos + bmat @ mount_pos
        base_rot = bmat @ mount_rot
    elif align_mode == 2 and body_id >= 0:
        # Yaw-only frame around world +Z (ideal for terrain height-scans).
        bpos = body_xpos[worldid, body_id]
        bmat = body_xmat[worldid, body_id]
        fx = bmat[0, 0]
        fy = bmat[1, 0]
        fn = wp.sqrt(fx * fx + fy * fy)
        cy = 1.0
        sy = 0.0
        if fn > 1.0e-6:
            cy = fx / fn
            sy = fy / fn
        yaw_mat = wp.mat33(
            cy, -sy, 0.0,
            sy,  cy, 0.0,
            0.0, 0.0, 1.0,
        )
        base_pos = bpos + yaw_mat @ mount_pos
        base_rot = yaw_mat @ mount_rot

    ray_origin = base_pos + base_rot @ local_origins[rayid]
    ray_dir = wp.normalize(base_rot @ local_dirs[rayid])

    hit_dist, hit_gid, hit_normal = _trace_single_ray(
        bvh_ngeom,
        body_weldid,
        geom_type,
        geom_bodyid,
        geom_dataid,
        geom_matid,
        geom_group,
        geom_size,
        geom_rgba,
        mat_rgba,
        geom_xpos,
        geom_xmat,
        bvh_id,
        group_root,
        enabled_geom_ids,
        mesh_bvh_id,
        hfield_bvh_id,
        worldid,
        ray_origin,
        ray_dir,
        geomgroup,
        flg_static,
        bodyexclude,
        max_dist,
    )

    if hit_gid >= 0:
        ranges_out[worldid, rayid] = hit_dist
        hit_points_out[worldid, rayid] = ray_origin + ray_dir * hit_dist
        normals_out[worldid, rayid] = hit_normal
        geomids_out[worldid, rayid] = hit_gid
    else:
        ranges_out[worldid, rayid] = miss_range
        hit_points_out[worldid, rayid] = ray_origin + ray_dir * max_dist
        normals_out[worldid, rayid] = wp.vec3(0.0, 0.0, 0.0)
        geomids_out[worldid, rayid] = -1


# ---------------------------------------------------------------------------
# Public classes: MusaSceneBVH, MusaBatchCamera, MusaLidarSensor, MjlabVisionWrapper
# ---------------------------------------------------------------------------

class MusaSceneBVH:
    """Shared GPU scene BVH + mesh cubql BVHs for batched multi-world raycasting."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        nworld: int,
        device: str | wp.Device = "cuda:0",
        enabled_geom_groups: Sequence[int] | None = None,
        mesh_constructor: str = "cubql",
        scene_constructor: str = "sah",
    ) -> None:
        self.mj_model = mj_model
        self.nworld = int(nworld)
        self.device = wp.get_device(device)
        self.enabled_geom_groups = (
            tuple(range(6)) if enabled_geom_groups is None else tuple(int(g) for g in enabled_geom_groups)
        )

        mjd = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, mjd)

        geom_mask = np.isin(mj_model.geom_group, list(self.enabled_geom_groups))
        enabled_ids_np = np.nonzero(geom_mask)[0].astype(np.int32)
        if enabled_ids_np.size == 0:
            raise ValueError(
                f"No geoms enabled for groups {self.enabled_geom_groups} in model (ngeom={mj_model.ngeom})"
            )
        self.bvh_ngeom = int(enabled_ids_np.size)

        with wp.ScopedDevice(self.device):
            self.enabled_geom_ids = wp.array(enabled_ids_np, dtype=int)

            # Build per-mesh Warp cubql BVHs AND exact local (center, half) bounds.
            self._mesh_registry: dict[int, wp.Mesh] = {}
            mesh_ids = [wp.uint64(0) for _ in range(max(mj_model.nmesh, 1))]
            mesh_centers = [wp.vec3(0.0, 0.0, 0.0) for _ in range(max(mj_model.nmesh, 1))]
            mesh_halfs = [wp.vec3(0.0, 0.0, 0.0) for _ in range(max(mj_model.nmesh, 1))]

            for mid in range(mj_model.nmesh):
                v_start = int(mj_model.mesh_vertadr[mid])
                v_end = v_start + int(mj_model.mesh_vertnum[mid])
                pts = np.asarray(mj_model.mesh_vert[v_start:v_end], dtype=np.float32)

                f_start = int(mj_model.mesh_faceadr[mid])
                f_end = (
                    int(mj_model.mesh_face.shape[0])
                    if (mid + 1) >= mj_model.mesh_faceadr.shape[0]
                    else int(mj_model.mesh_faceadr[mid + 1])
                )
                faces = np.asarray(mj_model.mesh_face[f_start:f_end], dtype=np.int32).reshape(-1)

                pmin = pts.min(axis=0)
                pmax = pts.max(axis=0)
                center = 0.5 * (pmin + pmax)
                half = 0.5 * (pmax - pmin) + 1.0e-4

                mesh = wp.Mesh(
                    points=wp.array(pts, dtype=wp.vec3),
                    indices=wp.array(faces, dtype=wp.int32),
                    bvh_constructor=mesh_constructor,
                    bvh_leaf_size=2,
                )
                self._mesh_registry[mid] = mesh
                mesh_ids[mid] = mesh.id
                mesh_centers[mid] = wp.vec3(float(center[0]), float(center[1]), float(center[2]))
                mesh_halfs[mid] = wp.vec3(float(half[0]), float(half[1]), float(half[2]))

            self.mesh_bvh_id = wp.array(mesh_ids, dtype=wp.uint64)
            self.mesh_local_center = wp.array(mesh_centers, dtype=wp.vec3)
            self.mesh_local_half = wp.array(mesh_halfs, dtype=wp.vec3)

            # Build per-hfield BVHs if present.
            self._hfield_registry: dict[int, wp.Mesh] = {}
            nhf = int(mj_model.nhfield)
            hf_ids = [wp.uint64(0) for _ in range(max(nhf, 1))]
            hf_sizes = [wp.vec3(0.0, 0.0, 0.0) for _ in range(max(nhf, 1))]
            for hid in range(nhf):
                hmesh, hhalf = mjw_bvh.build_hfield_bvh(mj_model, hid, constructor=mesh_constructor)
                self._hfield_registry[hid] = hmesh
                hf_ids[hid] = hmesh.id
                hf_sizes[hid] = hhalf
            self.hfield_bvh_id = wp.array(hf_ids, dtype=wp.uint64)
            self.hfield_bounds_size = wp.array(hf_sizes, dtype=wp.vec3)

            # Allocate scene BVH buffers and perform initial build.
            total_leaves = self.nworld * self.bvh_ngeom
            self.lower = wp.empty(total_leaves, dtype=wp.vec3)
            self.upper = wp.empty(total_leaves, dtype=wp.vec3)
            self.group = wp.empty(total_leaves, dtype=int)
            self.group_root = wp.empty(self.nworld, dtype=int)

            geom_type_wp = wp.array(mj_model.geom_type, dtype=int)
            geom_dataid_wp = wp.array(mj_model.geom_dataid[np.newaxis, :], dtype=int)
            geom_size_wp = wp.array(mj_model.geom_size[np.newaxis, :, :], dtype=wp.vec3)
            geom_xpos_wp = wp.array(
                np.tile(mjd.geom_xpos[np.newaxis, :, :], (self.nworld, 1, 1)), dtype=wp.vec3
            )
            geom_xmat_wp = wp.array(
                np.tile(
                    mjd.geom_xmat.reshape(mj_model.ngeom, 3, 3)[np.newaxis, :, :, :],
                    (self.nworld, 1, 1, 1),
                ),
                dtype=wp.mat33,
            )

            wp.launch(
                kernel=_compute_exact_bvh_bounds,
                dim=(self.nworld, self.bvh_ngeom),
                inputs=[
                    geom_type_wp,
                    geom_dataid_wp,
                    geom_size_wp,
                    geom_xpos_wp,
                    geom_xmat_wp,
                    self.bvh_ngeom,
                    self.enabled_geom_ids,
                    self.mesh_local_center,
                    self.mesh_local_half,
                    self.hfield_bounds_size,
                    self.lower,
                    self.upper,
                    self.group,
                ],
            )

            self.bvh = wp.Bvh(self.lower, self.upper, groups=self.group, constructor=scene_constructor)
            self.bvh_id = self.bvh.id

            wp.launch(
                kernel=mjw_bvh.compute_bvh_group_roots,
                dim=self.nworld,
                inputs=[self.bvh_id],
                outputs=[self.group_root],
            )

        # Initialize optional native mp_31 SMEM-BVH2 packed atlas (graceful fallback if absent).
        self._native_lib: ctypes.CDLL | None = None
        self._native_ready: bool = False
        self._native_atlas: int | None = None
        self._native_scene_node_lowers: int = 0
        self._native_scene_node_uppers: int = 0
        self._native_scene_prim_indices: int = 0
        self._native_scene_max_depth: int = 0
        self._native_mesh_max_depth: int = 0
        self._native_max_stack_depth: int = 0
        self._native_has_meshes: bool = False
        self._native_kernel_kind: int = 0
        enabled_types = set(int(t) for t in mj_model.geom_type[enabled_ids_np])
        has_mesh_or_hf = (int(GeomType.MESH) in enabled_types) or (int(GeomType.HFIELD) in enabled_types)
        non_plane_prims = enabled_types - {int(GeomType.PLANE), int(GeomType.MESH), int(GeomType.HFIELD)}
        if not has_mesh_or_hf:
            self._native_kernel_kind = 0  # KERNEL_PRIM_ONLY
        elif not non_plane_prims:
            self._native_kernel_kind = 1  # KERNEL_MESH_PLANE
        else:
            self._native_kernel_kind = 2  # KERNEL_FULL_MIXED
        self._init_native_backend(total_leaves)

    def _init_native_backend(self, total_leaves: int) -> None:
        if self.device.is_cpu:
            return
        lib = _load_native_vision_lib()
        if lib is None:
            return

        with wp.ScopedDevice(self.device):
            wp.synchronize()

        nl_ptr = ctypes.c_uint64(0)
        nu_ptr = ctypes.c_uint64(0)
        pi_ptr = ctypes.c_uint64(0)
        sc_depth = ctypes.c_int32(0)
        rc = lib.musa_vision_extract_scene_bvh(
            ctypes.c_uint64(int(self.bvh_id)),
            ctypes.c_uint64(int(self.lower.ptr)),
            ctypes.c_uint64(int(self.upper.ptr)),
            ctypes.c_int32(int(total_leaves)),
            ctypes.byref(nl_ptr),
            ctypes.byref(nu_ptr),
            ctypes.byref(pi_ptr),
            ctypes.byref(sc_depth),
        )
        if rc != 0 or nl_ptr.value == 0 or nu_ptr.value == 0 or pi_ptr.value == 0:
            return

        nmesh = int(self.mj_model.nmesh)
        nhfield = int(self.mj_model.nhfield)
        atlas_ptr: int | None = None
        mesh_depth = ctypes.c_int32(0)

        if nmesh > 0 or nhfield > 0:
            m_ids = (ctypes.c_uint64 * max(nmesh, 1))()
            m_pts = (ctypes.c_uint64 * max(nmesh, 1))()
            m_idx = (ctypes.c_uint64 * max(nmesh, 1))()
            m_tri = (ctypes.c_int32 * max(nmesh, 1))()
            for mid in range(nmesh):
                mesh = self._mesh_registry[mid]
                m_ids[mid] = int(mesh.id)
                m_pts[mid] = int(mesh.points.ptr)
                m_idx[mid] = int(mesh.indices.ptr)
                m_tri[mid] = int(len(mesh.indices) // 3)

            h_ids = (ctypes.c_uint64 * max(nhfield, 1))()
            h_pts = (ctypes.c_uint64 * max(nhfield, 1))()
            h_idx = (ctypes.c_uint64 * max(nhfield, 1))()
            h_tri = (ctypes.c_int32 * max(nhfield, 1))()
            for hid in range(nhfield):
                hmesh = self._hfield_registry[hid]
                h_ids[hid] = int(hmesh.id)
                h_pts[hid] = int(hmesh.points.ptr)
                h_idx[hid] = int(hmesh.indices.ptr)
                h_tri[hid] = int(len(hmesh.indices) // 3)

            tot_nodes = ctypes.c_int32(0)
            tot_tris = ctypes.c_int32(0)
            atlas_ptr = lib.musa_vision_build_mesh_atlas(
                ctypes.c_int32(nmesh), m_ids, m_pts, m_idx, m_tri,
                ctypes.c_int32(nhfield), h_ids, h_pts, h_idx, h_tri,
                ctypes.byref(mesh_depth),
                ctypes.byref(tot_nodes),
                ctypes.byref(tot_tris),
            )
            if not atlas_ptr:
                return

        self._native_lib = lib
        self._native_atlas = atlas_ptr
        self._native_scene_node_lowers = int(nl_ptr.value)
        self._native_scene_node_uppers = int(nu_ptr.value)
        self._native_scene_prim_indices = int(pi_ptr.value)
        self._native_scene_max_depth = int(sc_depth.value)
        self._native_mesh_max_depth = int(mesh_depth.value)
        self._native_max_stack_depth = int(sc_depth.value) + int(mesh_depth.value)
        self._native_has_meshes = (nmesh > 0) or (nhfield > 0)
        self._native_ready = True

    def __del__(self) -> None:
        atlas = getattr(self, "_native_atlas", None)
        lib = getattr(self, "_native_lib", None)
        if atlas and lib is not None:
            try:
                lib.musa_vision_destroy_mesh_atlas(ctypes.c_void_p(atlas))
            except Exception:
                pass
            self._native_atlas = None

    def refit(self, model_gpu: Model, data_gpu: Data) -> None:
        """Asynchronously refit the multi-world scene BVH from live GPU geom poses."""
        with wp.ScopedDevice(self.device):
            wp.launch(
                kernel=_compute_exact_bvh_bounds,
                dim=(self.nworld, self.bvh_ngeom),
                inputs=[
                    model_gpu.geom_type,
                    model_gpu.geom_dataid,
                    model_gpu.geom_size,
                    data_gpu.geom_xpos,
                    data_gpu.geom_xmat,
                    self.bvh_ngeom,
                    self.enabled_geom_ids,
                    self.mesh_local_center,
                    self.mesh_local_half,
                    self.hfield_bounds_size,
                    self.lower,
                    self.upper,
                    self.group,
                ],
            )
            self.bvh.refit()


@dataclass(frozen=True)
class CameraFrame:
    """Zero-copy PyTorch MUSA tensor views returned by ``MusaBatchCamera.render``."""

    rgb: torch.Tensor          # [B, H, W, 3] float32 in [0, 1]
    depth: torch.Tensor        # [B, H, W]    float32 meters
    normal: torch.Tensor       # [B, H, W, 3] float32 world-space unit normal
    seg_geom_id: torch.Tensor  # [B, H, W]    int32 (-1 on miss)
    rgbd_chw: torch.Tensor     # [B, 4, H, W] float32 (R,G,B in [0,1], norm depth in [0,1])


class MusaBatchCamera:
    """Zero-EGL pure-MUSA batched pinhole camera powered by Warp BVH + Mesh raycasting."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        nworld: int,
        width: int = 64,
        height: int = 64,
        fovy: float = 55.0,
        *,
        pos: Sequence[float] = (2.0, 0.0, 1.2),
        lookat: Sequence[float] | None = (0.0, 0.0, 0.7),
        quat: Sequence[float] | None = None,
        up: Sequence[float] = (0.0, 0.0, 1.0),
        body: int | str | None = None,
        track_mode: Literal["fixed", "rigid", "lookat_body"] | None = None,
        target_offset: Sequence[float] = (0.0, 0.0, 0.0),
        geom_groups: Sequence[int] | None = (0, 1, 2),
        flg_static: bool = True,
        body_exclude: int | str | None = None,
        max_dist: float = 50.0,
        miss_depth: float | None = None,
        depth_mode: Literal["ray", "z"] = "ray",
        render_rgb: bool = True,
        enable_rgbd_chw: bool = True,
        checkerboard_ground: bool = True,
        checker_tile_size: float = 0.5,
        light_dir: Sequence[float] = (0.45, -0.35, 0.82),
        device: str | wp.Device = "cuda:0",
        scene_bvh: MusaSceneBVH | None = None,
        backend: Literal["auto", "native", "warp"] | None = None,
    ) -> None:
        self.mj_model = mj_model
        self.nworld = int(nworld)
        self.width = int(width)
        self.height = int(height)
        self.fovy = float(fovy)
        self.max_dist = float(max_dist)
        self.miss_depth = float(math.inf if miss_depth is None else miss_depth)
        self.z_depth = depth_mode == "z"
        self.render_rgb = bool(render_rgb)
        self.enable_rgbd_chw = bool(enable_rgbd_chw and render_rgb)
        self.flg_static = bool(flg_static)
        self.checkerboard_ground = bool(checkerboard_ground)
        self.checker_tile_size = float(checker_tile_size)
        self.device = wp.get_device(device)

        # Resolve body attachment / tracking mode.
        self.body_id = -1 if body is None else resolve_body_id(mj_model, body)
        if track_mode is None:
            resolved_mode = "rigid" if self.body_id >= 0 else "fixed"
        else:
            resolved_mode = track_mode
        if resolved_mode == "fixed":
            self._track_mode_int = 0
        elif resolved_mode == "rigid":
            if self.body_id < 0:
                raise ValueError("track_mode='rigid' requires a valid `body` name or ID")
            self._track_mode_int = 1
        elif resolved_mode == "lookat_body":
            if self.body_id < 0:
                raise ValueError("track_mode='lookat_body' requires a valid `body` name or ID")
            self._track_mode_int = 2
        else:
            raise ValueError(f"Unsupported track_mode={resolved_mode!r}")
        self.track_mode = resolved_mode

        # Resolve camera pose (pos, rot).
        self._pos_np = np.asarray(pos, dtype=np.float64)
        self._target_offset_np = np.asarray(target_offset, dtype=np.float64)
        if quat is not None:
            self._rot_np = quat_wxyz_to_matrix(quat)
        elif lookat is not None:
            self._rot_np = lookat_rotation_matrix(self._pos_np, lookat, up=up)
        else:
            self._rot_np = np.eye(3, dtype=np.float64)

        self._local_pos_wp = _to_wp_vec3(self._pos_np)
        self._local_rot_wp = _to_wp_mat33(self._rot_np)
        self._target_offset_wp = _to_wp_vec3(self._target_offset_np)

        # Pinhole frustum half-extents at unit distance.
        fovy_rad = math.radians(self.fovy)
        self.half_h = float(math.tan(0.5 * fovy_rad))
        self.half_w = float(self.half_h * (self.width / self.height))

        # Filtering & lighting.
        self.geom_groups = None if geom_groups is None else tuple(int(g) for g in geom_groups)
        self._geomgroup_vec6 = _geom_groups_to_vec6(self.geom_groups)
        self._geomgroup_mask = _geom_groups_to_bitmask(self.geom_groups)
        self.body_exclude = -1 if body_exclude is None else resolve_body_id(mj_model, body_exclude)

        ld = np.asarray(light_dir, dtype=np.float64)
        ld = ld / max(np.linalg.norm(ld), 1e-12)
        self._light_dir_wp = _to_wp_vec3(ld)

        # Native C ctypes float arrays (persistent, zero per-frame allocations).
        self._pos_c = (ctypes.c_float * 3)(*[float(v) for v in self._pos_np])
        self._rot_c = (ctypes.c_float * 9)(*[float(v) for v in self._rot_np.reshape(9)])
        self._target_offset_c = (ctypes.c_float * 3)(*[float(v) for v in self._target_offset_np])
        self._light_dir_c = (ctypes.c_float * 3)(*[float(v) for v in ld])

        # Shared or private scene BVH.
        if scene_bvh is None:
            self.scene_bvh = MusaSceneBVH(
                mj_model=mj_model,
                nworld=self.nworld,
                device=self.device,
                enabled_geom_groups=self.geom_groups,
            )
            self._owns_bvh = True
        else:
            self.scene_bvh = scene_bvh
            self._owns_bvh = False

        # Pre-allocate Warp output buffers + persistent zero-copy PyTorch views.
        with wp.ScopedDevice(self.device):
            self._depth_wp = wp.zeros((self.nworld, self.height, self.width), dtype=wp.float32)
            self._normal_wp = wp.zeros((self.nworld, self.height, self.width), dtype=wp.vec3)
            self._seg_wp = wp.zeros((self.nworld, self.height, self.width), dtype=wp.int32)
            self._rgb_wp = wp.zeros((self.nworld, self.height, self.width), dtype=wp.vec3)
            self._rgbd_chw_wp = wp.zeros(
                (self.nworld, 4, self.height, self.width), dtype=wp.float32
            )

            self.depth: torch.Tensor = wp.to_torch(self._depth_wp)
            self.normal: torch.Tensor = wp.to_torch(self._normal_wp)
            self.seg_geom_id: torch.Tensor = wp.to_torch(self._seg_wp)
            self.rgb: torch.Tensor = wp.to_torch(self._rgb_wp)
            self.rgbd_chw: torch.Tensor = wp.to_torch(self._rgbd_chw_wp)

            # Resolve backend ("auto" prefers native mp_31 SMEM-BVH when ready).
            req_backend = backend if backend is not None else os.environ.get("MUSA_VISION_BACKEND", "auto")
            if req_backend == "native" and not self.scene_bvh._native_ready:
                raise RuntimeError("Requested backend='native' but native mp_31 SMEM-BVH library is unavailable")
            self._use_native = (req_backend in ("auto", "native")) and self.scene_bvh._native_ready
            self.active_backend = "native_mp31" if self._use_native else "warp"

            # Optional global stack overflow buffer ONLY if tree depth can exceed SMEM depth.
            self._overflow_wp: wp.array | None = None
            self._overflow_cap: int = 0
            if self._use_native and self.scene_bvh._native_max_stack_depth >= _SMEM_STACK_DEPTH:
                self._overflow_cap = max(32, self.scene_bvh._native_max_stack_depth - _SMEM_STACK_DEPTH + 16)
                self._overflow_wp = wp.empty(
                    (self.nworld * self.height * self.width, self._overflow_cap), dtype=wp.uint32
                )

        self._frame = CameraFrame(
            rgb=self.rgb,
            depth=self.depth,
            normal=self.normal,
            seg_geom_id=self.seg_geom_id,
            rgbd_chw=self.rgbd_chw,
        )

    def set_pose(
        self,
        pos: Sequence[float],
        lookat: Sequence[float] | None = None,
        rot_mat: np.ndarray | None = None,
        up: Sequence[float] = (0.0, 0.0, 1.0),
    ) -> None:
        """Update camera position/orientation synchronously for both Warp and native backends."""
        self._pos_np = np.asarray(pos, dtype=np.float64)
        if rot_mat is not None:
            self._rot_np = np.asarray(rot_mat, dtype=np.float64).reshape(3, 3)
        elif lookat is not None:
            self._rot_np = lookat_rotation_matrix(self._pos_np, np.asarray(lookat, dtype=np.float64), up=up)
        self._local_pos_wp = _to_wp_vec3(self._pos_np)
        self._local_rot_wp = _to_wp_mat33(self._rot_np)
        for i in range(3):
            self._pos_c[i] = float(self._pos_np[i])
        flat_rot = self._rot_np.reshape(9)
        for i in range(9):
            self._rot_c[i] = float(flat_rot[i])

    def _can_run_native(self, model_gpu: Model, data_gpu: Data) -> bool:
        if not self._use_native or not self.scene_bvh._native_ready:
            return False
        mat_rgba_arr = model_gpu.mat_rgba
        mat_ok = mat_rgba_arr is None or mat_rgba_arr.is_contiguous
        return (
            model_gpu.body_weldid.is_contiguous
            and model_gpu.geom_type.is_contiguous
            and model_gpu.geom_bodyid.is_contiguous
            and model_gpu.geom_dataid.is_contiguous
            and model_gpu.geom_matid.is_contiguous
            and model_gpu.geom_group.is_contiguous
            and model_gpu.geom_size.is_contiguous
            and model_gpu.geom_rgba.is_contiguous
            and mat_ok
            and data_gpu.geom_xpos.is_contiguous
            and data_gpu.geom_xmat.is_contiguous
            and data_gpu.xpos.is_contiguous
            and data_gpu.xmat.is_contiguous
        )

    def render(self, model_gpu: Model, data_gpu: Data, refit_bvh: bool = True) -> CameraFrame:
        """Render RGB, depth, normal, segmentation, and CHW RGB-D on GPU (zero host sync)."""
        if refit_bvh:
            self.scene_bvh.refit(model_gpu, data_gpu)

        if self._can_run_native(model_gpu, data_gpu):
            lib = self.scene_bvh._native_lib
            assert lib is not None
            stream_ptr = wp.get_stream(self.device).cuda_stream
            ngeom = int(model_gpu.geom_type.shape[0])
            nbody = int(data_gpu.xpos.shape[1])
            mat_rgba_arr = model_gpu.mat_rgba
            nmat = int(mat_rgba_arr.shape[1]) if (mat_rgba_arr is not None and len(mat_rgba_arr.shape) >= 2) else 0
            mat_rgba_rows = int(mat_rgba_arr.shape[0]) if nmat > 0 else 1
            mat_rgba_ptr = int(mat_rgba_arr.ptr) if (nmat > 0 and mat_rgba_arr.ptr) else 0

            rc = lib.musa_vision_launch_camera(
                ctypes.c_void_p(stream_ptr),
                ctypes.c_void_p(self.scene_bvh._native_atlas or 0),
                self.scene_bvh._native_kernel_kind,
                ngeom, nmat, nbody, self.scene_bvh.bvh_ngeom,
                int(model_gpu.geom_dataid.shape[0]),
                int(model_gpu.geom_matid.shape[0]),
                int(model_gpu.geom_size.shape[0]),
                int(model_gpu.geom_rgba.shape[0]),
                mat_rgba_rows,
                int(model_gpu.body_weldid.ptr),
                int(model_gpu.geom_type.ptr),
                int(model_gpu.geom_bodyid.ptr),
                int(model_gpu.geom_dataid.ptr),
                int(model_gpu.geom_matid.ptr),
                int(model_gpu.geom_group.ptr),
                int(model_gpu.geom_size.ptr),
                int(model_gpu.geom_rgba.ptr),
                mat_rgba_ptr,
                int(data_gpu.geom_xpos.ptr),
                int(data_gpu.geom_xmat.ptr),
                int(data_gpu.xpos.ptr),
                int(data_gpu.xmat.ptr),
                self.scene_bvh._native_scene_node_lowers,
                self.scene_bvh._native_scene_node_uppers,
                self.scene_bvh._native_scene_prim_indices,
                int(self.scene_bvh.group_root.ptr),
                int(self.scene_bvh.enabled_geom_ids.ptr),
                int(self._overflow_wp.ptr) if self._overflow_wp is not None else 0,
                self._overflow_cap,
                self._geomgroup_mask,
                1 if self.flg_static else 0,
                self.body_exclude,
                self.max_dist,
                self.nworld, self.width, self.height, self.half_w, self.half_h,
                self._track_mode_int, self.body_id,
                self._pos_c, self._rot_c, self._target_offset_c,
                self.miss_depth,
                1 if self.z_depth else 0,
                1 if self.render_rgb else 0,
                1 if self.enable_rgbd_chw else 0,
                1 if self.checkerboard_ground else 0,
                self.checker_tile_size,
                self._light_dir_c,
                int(self._depth_wp.ptr),
                int(self._normal_wp.ptr),
                int(self._seg_wp.ptr),
                int(self._rgb_wp.ptr),
                int(self._rgbd_chw_wp.ptr),
            )
            if rc == 0:
                return self._frame
            raise RuntimeError(f"musa_vision_launch_camera failed with musaError={rc}")

        with wp.ScopedDevice(self.device):
            wp.launch(
                kernel=_render_camera_kernel,
                dim=(self.nworld, self.height * self.width),
                inputs=[
                    self.scene_bvh.bvh_ngeom,
                    model_gpu.body_weldid,
                    model_gpu.geom_type,
                    model_gpu.geom_bodyid,
                    model_gpu.geom_dataid,
                    model_gpu.geom_matid,
                    model_gpu.geom_group,
                    model_gpu.geom_size,
                    model_gpu.geom_rgba,
                    model_gpu.mat_rgba,
                    data_gpu.geom_xpos,
                    data_gpu.geom_xmat,
                    data_gpu.xpos,
                    data_gpu.xmat,
                    self.scene_bvh.bvh_id,
                    self.scene_bvh.group_root,
                    self.scene_bvh.enabled_geom_ids,
                    self.scene_bvh.mesh_bvh_id,
                    self.scene_bvh.hfield_bvh_id,
                    self.width,
                    self.height,
                    self.half_w,
                    self.half_h,
                    self._track_mode_int,
                    self.body_id,
                    self._local_pos_wp,
                    self._local_rot_wp,
                    self._target_offset_wp,
                    self._geomgroup_vec6,
                    self.flg_static,
                    self.body_exclude,
                    self.max_dist,
                    self.miss_depth,
                    self.z_depth,
                    self.render_rgb,
                    self.enable_rgbd_chw,
                    self.checkerboard_ground,
                    self.checker_tile_size,
                    self._light_dir_wp,
                ],
                outputs=[
                    self._depth_wp,
                    self._normal_wp,
                    self._seg_wp,
                    self._rgb_wp,
                    self._rgbd_chw_wp,
                ],
            )
        return self._frame

    def rgb_uint8(self) -> torch.Tensor:
        """Return RGB tensor converted to uint8 [B, H, W, 3] on GPU."""
        return (self.rgb * 255.0).clamp(0.0, 255.0).to(torch.uint8)

    def compute_world_rays_cpu(self, mj_data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact float64 (origin [3], ray_dirs [H, W, 3]) matching the GPU camera kernel."""
        if self._track_mode_int == 0 or self.body_id < 0:
            cam_pos = self._pos_np.copy()
            cam_rot = self._rot_np.copy()
        elif self._track_mode_int == 1:
            bpos = np.asarray(mj_data.xpos[self.body_id], dtype=np.float64)
            bmat = np.asarray(mj_data.xmat[self.body_id], dtype=np.float64).reshape(3, 3)
            cam_pos = bpos + bmat @ self._pos_np
            cam_rot = bmat @ self._rot_np
        else:
            bpos = np.asarray(mj_data.xpos[self.body_id], dtype=np.float64)
            cam_pos = bpos + self._pos_np
            cam_rot = lookat_rotation_matrix(cam_pos, bpos + self._target_offset_np)

        px = np.arange(self.width, dtype=np.float64)
        py = np.arange(self.height, dtype=np.float64)
        u = (px + 0.5) / float(self.width)
        v = (py + 0.5) / float(self.height)
        cx = (2.0 * u - 1.0) * self.half_w
        cy = (1.0 - 2.0 * v) * self.half_h
        gx, gy = np.meshgrid(cx, cy, indexing="xy")
        dirs_cam = np.stack([gx, gy, -np.ones_like(gx)], axis=-1)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_world = np.einsum("ij,hwj->hwi", cam_rot, dirs_cam)
        return cam_pos, dirs_world

    def save_samples_png(
        self,
        out_dir: str | Path,
        env_idx: int = 0,
        prefix: str = "sample",
        depth_max_vis: float | None = None,
    ) -> dict[str, Path]:
        """Save RGB, depth, normal, and segmentation visualizations as PNG files."""
        from PIL import Image

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        wp.synchronize()

        rgb_np = np.clip(self.rgb[env_idx].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        depth_np = self.depth[env_idx].detach().cpu().numpy()
        normal_np = self.normal[env_idx].detach().cpu().numpy()
        seg_np = self.seg_geom_id[env_idx].detach().cpu().numpy()

        # Depth turbo-like colormap (valid hits normalized, miss -> dark navy).
        valid = np.isfinite(depth_np) & (seg_np >= 0)
        dmax = (
            float(depth_max_vis)
            if depth_max_vis is not None
            else (float(np.percentile(depth_np[valid], 98)) if valid.any() else 5.0)
        )
        dmin = float(np.percentile(depth_np[valid], 2)) if valid.any() else 0.0
        span = max(dmax - dmin, 1e-4)
        t = np.clip((depth_np - dmin) / span, 0.0, 1.0)
        # Near=bright warm yellow-orange, far=deep indigo.
        inv = 1.0 - t
        dr = np.clip(1.5 * inv - 0.2, 0.0, 1.0)
        dg = np.clip(np.sin(inv * math.pi) * 0.95 + 0.15 * inv, 0.0, 1.0)
        db = np.clip(0.95 * t + 0.15, 0.0, 1.0)
        depth_rgb = np.stack([dr, dg, db], axis=-1)
        depth_rgb[~valid] = np.array([0.04, 0.06, 0.12], dtype=np.float32)
        depth_u8 = np.clip(depth_rgb * 255.0, 0, 255).astype(np.uint8)

        # World-space surface normal mapped [-1, 1] -> [0, 255], miss -> dark gray.
        nrm_rgb = np.clip((normal_np * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        nrm_rgb[seg_np < 0] = np.array([18, 22, 30], dtype=np.uint8)

        # Deterministic high-contrast segmentation palette per geom ID.
        seg_rgb = np.zeros((*seg_np.shape, 3), dtype=np.uint8)
        seg_rgb[seg_np < 0] = np.array([18, 22, 30], dtype=np.uint8)
        for gid in np.unique(seg_np[seg_np >= 0]):
            g = int(gid)
            # Golden-ratio HSV-like spread for visually distinct geom colors.
            hue = ((g * 0.61803398875) % 1.0) * 6.0
            c = 0.80
            x = c * (1.0 - abs((hue % 2.0) - 1.0))
            m = 0.16
            if hue < 1:
                rr, gg, bb = c, x, 0.0
            elif hue < 2:
                rr, gg, bb = x, c, 0.0
            elif hue < 3:
                rr, gg, bb = 0.0, c, x
            elif hue < 4:
                rr, gg, bb = 0.0, x, c
            elif hue < 5:
                rr, gg, bb = x, 0.0, c
            else:
                rr, gg, bb = c, 0.0, x
            seg_rgb[seg_np == g] = np.array(
                [int((rr + m) * 255), int((gg + m) * 255), int((bb + m) * 255)], dtype=np.uint8
            )

        paths = {
            "rgb": out / f"{prefix}_rgb.png",
            "depth": out / f"{prefix}_depth.png",
            "normal": out / f"{prefix}_normal.png",
            "segmentation": out / f"{prefix}_segmentation.png",
        }
        Image.fromarray(rgb_np, mode="RGB").save(paths["rgb"])
        Image.fromarray(depth_u8, mode="RGB").save(paths["depth"])
        Image.fromarray(nrm_rgb, mode="RGB").save(paths["normal"])
        Image.fromarray(seg_rgb, mode="RGB").save(paths["segmentation"])
        return paths


@dataclass(frozen=True)
class LidarScan:
    """Zero-copy PyTorch MUSA tensor views returned by ``MusaLidarSensor.scan``."""

    ranges: torch.Tensor      # [B, N_rays]    float32 meters
    hit_points: torch.Tensor  # [B, N_rays, 3] float32 world-space hit points
    normals: torch.Tensor     # [B, N_rays, 3] float32 world-space unit normals
    geom_ids: torch.Tensor    # [B, N_rays]    int32 (-1 on miss)


class MusaLidarSensor:
    """Zero-EGL pure-MUSA batched LiDAR & terrain height-scan sensor."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        nworld: int,
        local_origins: np.ndarray,
        local_dirs: np.ndarray,
        *,
        body: int | str | None = None,
        alignment: Literal["world", "body", "yaw"] | None = None,
        mount_pos: Sequence[float] = (0.0, 0.0, 0.0),
        mount_quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        geom_groups: Sequence[int] | None = (0, 1, 2),
        flg_static: bool = True,
        body_exclude: int | str | None = None,
        max_dist: float = 30.0,
        miss_range: float | None = None,
        device: str | wp.Device = "cuda:0",
        scene_bvh: MusaSceneBVH | None = None,
        backend: Literal["auto", "native", "warp"] | None = None,
    ) -> None:
        origins_np = np.asarray(local_origins, dtype=np.float32)
        dirs_np = np.asarray(local_dirs, dtype=np.float32)
        if origins_np.ndim != 2 or origins_np.shape[1] != 3 or dirs_np.shape != origins_np.shape:
            raise ValueError("local_origins and local_dirs must both have shape [N_rays, 3]")
        norms = np.linalg.norm(dirs_np, axis=1, keepdims=True)
        dirs_np = dirs_np / np.maximum(norms, 1e-12)

        self.mj_model = mj_model
        self.nworld = int(nworld)
        self.num_rays = int(origins_np.shape[0])
        self.max_dist = float(max_dist)
        self.miss_range = float(max_dist if miss_range is None else miss_range)
        self.flg_static = bool(flg_static)
        self.device = wp.get_device(device)

        self.body_id = -1 if body is None else resolve_body_id(mj_model, body)
        if alignment is None:
            resolved_align = "body" if self.body_id >= 0 else "world"
        else:
            resolved_align = alignment
        self._align_mode_int = {"world": 0, "body": 1, "yaw": 2}[resolved_align]
        self.alignment = resolved_align

        self._mount_pos_wp = _to_wp_vec3(mount_pos)
        mount_rot_np = quat_wxyz_to_matrix(mount_quat)
        self._mount_rot_wp = _to_wp_mat33(mount_rot_np)
        self._mount_pos_c = (ctypes.c_float * 3)(*[float(v) for v in mount_pos])
        self._mount_rot_c = (ctypes.c_float * 9)(*[float(v) for v in mount_rot_np.reshape(9)])
        self.geom_groups = None if geom_groups is None else tuple(int(g) for g in geom_groups)
        self._geomgroup_vec6 = _geom_groups_to_vec6(self.geom_groups)
        self._geomgroup_mask = _geom_groups_to_bitmask(self.geom_groups)
        self.body_exclude = -1 if body_exclude is None else resolve_body_id(mj_model, body_exclude)

        if scene_bvh is None:
            self.scene_bvh = MusaSceneBVH(
                mj_model=mj_model,
                nworld=self.nworld,
                device=self.device,
                enabled_geom_groups=self.geom_groups,
            )
            self._owns_bvh = True
        else:
            self.scene_bvh = scene_bvh
            self._owns_bvh = False

        with wp.ScopedDevice(self.device):
            self._local_origins_wp = wp.array(origins_np, dtype=wp.vec3)
            self._local_dirs_wp = wp.array(dirs_np, dtype=wp.vec3)

            self._ranges_wp = wp.zeros((self.nworld, self.num_rays), dtype=wp.float32)
            self._hit_points_wp = wp.zeros((self.nworld, self.num_rays), dtype=wp.vec3)
            self._normals_wp = wp.zeros((self.nworld, self.num_rays), dtype=wp.vec3)
            self._geomids_wp = wp.zeros((self.nworld, self.num_rays), dtype=wp.int32)

            self.ranges: torch.Tensor = wp.to_torch(self._ranges_wp)
            self.hit_points: torch.Tensor = wp.to_torch(self._hit_points_wp)
            self.normals: torch.Tensor = wp.to_torch(self._normals_wp)
            self.geom_ids: torch.Tensor = wp.to_torch(self._geomids_wp)

            req_backend = backend if backend is not None else os.environ.get("MUSA_VISION_BACKEND", "auto")
            if req_backend == "native" and not self.scene_bvh._native_ready:
                raise RuntimeError("Requested backend='native' but native mp_31 SMEM-BVH library is unavailable")
            self._use_native = (req_backend in ("auto", "native")) and self.scene_bvh._native_ready
            self.active_backend = "native_mp31" if self._use_native else "warp"

            self._overflow_wp: wp.array | None = None
            self._overflow_cap: int = 0
            if self._use_native and self.scene_bvh._native_max_stack_depth >= _SMEM_STACK_DEPTH:
                self._overflow_cap = max(32, self.scene_bvh._native_max_stack_depth - _SMEM_STACK_DEPTH + 16)
                self._overflow_wp = wp.empty(
                    (self.nworld * self.num_rays, self._overflow_cap), dtype=wp.uint32
                )

        self._scan = LidarScan(
            ranges=self.ranges,
            hit_points=self.hit_points,
            normals=self.normals,
            geom_ids=self.geom_ids,
        )

    @classmethod
    def spherical(
        cls,
        mj_model: mujoco.MjModel,
        nworld: int,
        num_channels: int = 16,
        num_azimuth: int = 64,
        vfov_deg: tuple[float, float] = (-20.0, 20.0),
        hfov_deg: tuple[float, float] = (-180.0, 180.0),
        **kwargs: Any,
    ) -> MusaLidarSensor:
        """Create a multi-ring spherical LiDAR (e.g. 16x64 = 1024 rays)."""
        elev = np.deg2rad(np.linspace(vfov_deg[0], vfov_deg[1], num_channels, dtype=np.float32))
        azim = np.deg2rad(
            np.linspace(hfov_deg[0], hfov_deg[1], num_azimuth, endpoint=False, dtype=np.float32)
        )
        ee, aa = np.meshgrid(elev, azim, indexing="ij")
        ce = np.cos(ee)
        dx = ce * np.cos(aa)
        dy = ce * np.sin(aa)
        dz = np.sin(ee)
        dirs = np.stack([dx, dy, dz], axis=-1).reshape(-1, 3)
        origins = np.zeros_like(dirs)
        return cls(mj_model, nworld, origins, dirs, **kwargs)

    @classmethod
    def height_scan(
        cls,
        mj_model: mujoco.MjModel,
        nworld: int,
        grid_size: tuple[float, float] = (1.6, 1.2),
        grid_shape: tuple[int, int] = (16, 16),
        ray_start_z: float = 1.5,
        **kwargs: Any,
    ) -> MusaLidarSensor:
        """Create a downward grid terrain height-scanner (default 16x16 = 256 rays)."""
        nx, ny = grid_shape
        xs = np.linspace(-0.5 * grid_size[0], 0.5 * grid_size[0], nx, dtype=np.float32)
        ys = np.linspace(-0.5 * grid_size[1], 0.5 * grid_size[1], ny, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        origins = np.stack([gx, gy, np.full_like(gx, float(ray_start_z))], axis=-1).reshape(-1, 3)
        dirs = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (origins.shape[0], 1))
        kwargs.setdefault("alignment", "yaw" if kwargs.get("body") is not None else "world")
        return cls(mj_model, nworld, origins, dirs, **kwargs)

    def _can_run_native(self, model_gpu: Model, data_gpu: Data) -> bool:
        if not self._use_native or not self.scene_bvh._native_ready:
            return False
        mat_rgba_arr = model_gpu.mat_rgba
        mat_ok = mat_rgba_arr is None or mat_rgba_arr.is_contiguous
        return (
            model_gpu.body_weldid.is_contiguous
            and model_gpu.geom_type.is_contiguous
            and model_gpu.geom_bodyid.is_contiguous
            and model_gpu.geom_dataid.is_contiguous
            and model_gpu.geom_matid.is_contiguous
            and model_gpu.geom_group.is_contiguous
            and model_gpu.geom_size.is_contiguous
            and model_gpu.geom_rgba.is_contiguous
            and mat_ok
            and data_gpu.geom_xpos.is_contiguous
            and data_gpu.geom_xmat.is_contiguous
            and data_gpu.xpos.is_contiguous
            and data_gpu.xmat.is_contiguous
        )

    def scan(self, model_gpu: Model, data_gpu: Data, refit_bvh: bool = True) -> LidarScan:
        """Execute batched LiDAR / height-scan raycasting on GPU (zero host sync)."""
        if refit_bvh:
            self.scene_bvh.refit(model_gpu, data_gpu)

        if self._can_run_native(model_gpu, data_gpu):
            lib = self.scene_bvh._native_lib
            assert lib is not None
            stream_ptr = wp.get_stream(self.device).cuda_stream
            ngeom = int(model_gpu.geom_type.shape[0])
            nbody = int(data_gpu.xpos.shape[1])
            mat_rgba_arr = model_gpu.mat_rgba
            nmat = int(mat_rgba_arr.shape[1]) if (mat_rgba_arr is not None and len(mat_rgba_arr.shape) >= 2) else 0
            mat_rgba_rows = int(mat_rgba_arr.shape[0]) if nmat > 0 else 1
            mat_rgba_ptr = int(mat_rgba_arr.ptr) if (nmat > 0 and mat_rgba_arr.ptr) else 0

            rc = lib.musa_vision_launch_lidar(
                ctypes.c_void_p(stream_ptr),
                ctypes.c_void_p(self.scene_bvh._native_atlas or 0),
                self.scene_bvh._native_kernel_kind,
                ngeom, nmat, nbody, self.scene_bvh.bvh_ngeom,
                int(model_gpu.geom_dataid.shape[0]),
                int(model_gpu.geom_matid.shape[0]),
                int(model_gpu.geom_size.shape[0]),
                int(model_gpu.geom_rgba.shape[0]),
                mat_rgba_rows,
                int(model_gpu.body_weldid.ptr),
                int(model_gpu.geom_type.ptr),
                int(model_gpu.geom_bodyid.ptr),
                int(model_gpu.geom_dataid.ptr),
                int(model_gpu.geom_matid.ptr),
                int(model_gpu.geom_group.ptr),
                int(model_gpu.geom_size.ptr),
                int(model_gpu.geom_rgba.ptr),
                mat_rgba_ptr,
                int(data_gpu.geom_xpos.ptr),
                int(data_gpu.geom_xmat.ptr),
                int(data_gpu.xpos.ptr),
                int(data_gpu.xmat.ptr),
                self.scene_bvh._native_scene_node_lowers,
                self.scene_bvh._native_scene_node_uppers,
                self.scene_bvh._native_scene_prim_indices,
                int(self.scene_bvh.group_root.ptr),
                int(self.scene_bvh.enabled_geom_ids.ptr),
                int(self._overflow_wp.ptr) if self._overflow_wp is not None else 0,
                self._overflow_cap,
                self._geomgroup_mask,
                1 if self.flg_static else 0,
                self.body_exclude,
                self.max_dist,
                self.nworld, self.num_rays, self._align_mode_int, self.body_id,
                self._mount_pos_c, self._mount_rot_c, self.miss_range,
                int(self._local_origins_wp.ptr),
                int(self._local_dirs_wp.ptr),
                int(self._ranges_wp.ptr),
                int(self._hit_points_wp.ptr),
                int(self._normals_wp.ptr),
                int(self._geomids_wp.ptr),
            )
            if rc == 0:
                return self._scan
            raise RuntimeError(f"musa_vision_launch_lidar failed with musaError={rc}")

        with wp.ScopedDevice(self.device):
            wp.launch(
                kernel=_lidar_scan_kernel,
                dim=(self.nworld, self.num_rays),
                inputs=[
                    self.scene_bvh.bvh_ngeom,
                    model_gpu.body_weldid,
                    model_gpu.geom_type,
                    model_gpu.geom_bodyid,
                    model_gpu.geom_dataid,
                    model_gpu.geom_matid,
                    model_gpu.geom_group,
                    model_gpu.geom_size,
                    model_gpu.geom_rgba,
                    model_gpu.mat_rgba,
                    data_gpu.geom_xpos,
                    data_gpu.geom_xmat,
                    data_gpu.xpos,
                    data_gpu.xmat,
                    self.scene_bvh.bvh_id,
                    self.scene_bvh.group_root,
                    self.scene_bvh.enabled_geom_ids,
                    self.scene_bvh.mesh_bvh_id,
                    self.scene_bvh.hfield_bvh_id,
                    self._align_mode_int,
                    self.body_id,
                    self._mount_pos_wp,
                    self._mount_rot_wp,
                    self._local_origins_wp,
                    self._local_dirs_wp,
                    self._geomgroup_vec6,
                    self.flg_static,
                    self.body_exclude,
                    self.max_dist,
                    self.miss_range,
                ],
                outputs=[
                    self._ranges_wp,
                    self._hit_points_wp,
                    self._normals_wp,
                    self._geomids_wp,
                ],
            )
        return self._scan


class MjlabVisionWrapper:
    """Attach zero-copy ``MusaBatchCamera`` and ``MusaLidarSensor`` to any ``mjlab`` env.

    Does not modify ``mjlab`` core files. All sensors share a single ``MusaSceneBVH``
    (refit once per env step/reset) and execute on the shared Warp/PyTorch MUSA stream.
    """

    def __init__(
        self,
        env: Any,
        cameras: dict[str, dict[str, Any]] | None = None,
        lidars: dict[str, dict[str, Any]] | None = None,
        enabled_geom_groups: Sequence[int] | None = (0, 1, 2),
    ) -> None:
        self.env = env
        self.sim = env.sim
        self.device = self.sim.wp_device
        self.nworld = int(self.sim.wp_data.nworld)
        self.torch_stream = get_shared_torch_stream(self.device)

        self.scene_bvh = MusaSceneBVH(
            mj_model=self.sim.mj_model,
            nworld=self.nworld,
            device=self.device,
            enabled_geom_groups=enabled_geom_groups,
        )

        self.cameras: dict[str, MusaBatchCamera] = {}
        for name, cfg in (cameras or {}).items():
            cam_cfg = dict(cfg)
            cam_cfg.setdefault("geom_groups", enabled_geom_groups)
            self.cameras[name] = MusaBatchCamera(
                mj_model=self.sim.mj_model,
                nworld=self.nworld,
                device=self.device,
                scene_bvh=self.scene_bvh,
                **cam_cfg,
            )

        self.lidars: dict[str, MusaLidarSensor] = {}
        for name, cfg in (lidars or {}).items():
            lcfg = dict(cfg)
            kind = lcfg.pop("kind", "spherical")
            lcfg.setdefault("geom_groups", enabled_geom_groups)
            if kind == "spherical":
                self.lidars[name] = MusaLidarSensor.spherical(
                    mj_model=self.sim.mj_model,
                    nworld=self.nworld,
                    device=self.device,
                    scene_bvh=self.scene_bvh,
                    **lcfg,
                )
            elif kind == "height_scan":
                self.lidars[name] = MusaLidarSensor.height_scan(
                    mj_model=self.sim.mj_model,
                    nworld=self.nworld,
                    device=self.device,
                    scene_bvh=self.scene_bvh,
                    **lcfg,
                )
            else:
                raise ValueError(f"Unsupported lidar kind {kind!r}")

    def render_sensors(self) -> tuple[dict[str, CameraFrame], dict[str, LidarScan]]:
        """Refit shared BVH once and render all attached cameras and LiDARs asynchronously."""
        self.scene_bvh.refit(self.sim.wp_model, self.sim.wp_data)
        cam_out = {
            name: cam.render(self.sim.wp_model, self.sim.wp_data, refit_bvh=False)
            for name, cam in self.cameras.items()
        }
        lidar_out = {
            name: lidar.scan(self.sim.wp_model, self.sim.wp_data, refit_bvh=False)
            for name, lidar in self.lidars.items()
        }
        return cam_out, lidar_out

    def reset(self, *args: Any, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        obs, extras = self.env.reset(*args, **kwargs)
        cams, lidars = self.render_sensors()
        extras = dict(extras) if extras is not None else {}
        extras["vision"] = cams
        extras["lidar"] = lidars
        return obs, extras

    def step(self, actions: torch.Tensor) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        obs, rew, terminated, truncated, extras = self.env.step(actions)
        cams, lidars = self.render_sensors()
        extras = dict(extras) if extras is not None else {}
        extras["vision"] = cams
        extras["lidar"] = lidars
        return obs, rew, terminated, truncated, extras

    def close(self) -> None:
        self.env.close()
