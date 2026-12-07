// Native MTT S5000 (mp_31) Zero-Spill Transposed-SMEM BVH2 Raycast & Shading Engine
// for Zero-EGL Pure-MUSA Batched Camera & LiDAR Simulation.
//
// Key mp_31 optimizations (informed by Hsch22/cycles_musa):
//   1. Transposed SMEM BVH traversal stack: smem_stack[sp * 128 + threadIdx.x]
//      with blockDim.x = 128 -> priv = 0 B, zero bank conflicts, high occupancy.
//   2. 64-byte cache-line-aligned parent-stores-children PackedBVH2Node +
//      contiguous leaf-ordered 3xfloat4 triangles -> zero indirection during
//      mesh traversal; fits all 35 Unitree G1 meshes inside S5000's 60 MB L2.
//   3. Ray-coherent 2D 16x8 block / 8x4 warp pixel tiles -> minimal BVH branch
//      divergence and uniform per-world camera/pose loads.
//   4. FMA slab AABB tests + near-child-first ordered traversal + inline leaf
//      intersection + single-pass pre-edge Moller-Trumbore triangle test with
//      inline backface culling (eliminating 8x restart loop).
//   5. All device helpers __forceinline__ -> zero non-inlined device symbols,
//      zero i1/bool ABI hazards, zero stack-spilled pointer arguments.
//   6. Shared MUSA stream execution writing directly to zero-copy torch_musa
//      tensors with zero host synchronization.

#include <musa_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>

namespace {

constexpr int BLOCK_DIM = 128;
constexpr int SMEM_STACK_DEPTH = 32;  // 32 * 128 * 4 = 16 KB/block
constexpr float MJ_MINVAL_F = 1.0e-15f;
constexpr float SLAB_TMAX_ULP = 1.00000024f;  // 2-ULP conservative FMA slab bound

// Kernel specialization modes (eliminates unused primitive/mesh register pressure)
constexpr int KERNEL_PRIM_ONLY  = 0;
constexpr int KERNEL_MESH_PLANE = 1;
constexpr int KERNEL_FULL_MIXED = 2;
// MuJoCo mjtGeom enum values
constexpr int GEOM_PLANE     = 0;
constexpr int GEOM_HFIELD    = 1;
constexpr int GEOM_SPHERE    = 2;
constexpr int GEOM_CAPSULE   = 3;
constexpr int GEOM_ELLIPSOID = 4;
constexpr int GEOM_CYLINDER  = 5;
constexpr int GEOM_BOX       = 6;
constexpr int GEOM_MESH      = 7;

// Leaf reference encoding in uint32_t:
//   0xFFFFFFFFu           : empty
//   bit 31 == 0           : internal PackedBVH2Node index
//   bit 31 == 1           : leaf; bits [0..25] = tri_start, bits [26..30] = tri_count (1..31)
constexpr uint32_t BVH2_EMPTY_REF   = 0xFFFFFFFFu;
constexpr uint32_t BVH2_LEAF_BIT    = 0x80000000u;
constexpr uint32_t BVH2_START_MASK  = 0x03FFFFFFu;
constexpr uint32_t BVH2_COUNT_SHIFT = 26u;
constexpr uint32_t BVH2_COUNT_MASK  = 0x1Fu;
constexpr int      BVH2_MAX_LEAF    = 31;

// Exact ABI mirrors of Warp's wp::BVH and wp::Mesh (validated at runtime!)
struct WpBVHPackedNodeHalf {
    float x, y, z;
    uint32_t i_b;  // bits 0..30 = i, bit 31 = b (is_leaf)
};

struct WpBVH {
    WpBVHPackedNodeHalf* node_lowers;
    WpBVHPackedNodeHalf* node_uppers;
    int* node_parents;
    int* node_counts;
    int* primitive_indices;
    int max_depth;
    int max_nodes;
    int num_nodes;
    int num_leaf_nodes;
    int* root;
    float* item_lowers;
    float* item_uppers;
    int* item_groups;
    int num_items;
    int leaf_size;
    int constructor_type;
    int _pad0;
    void* context;
};

struct WpArrayT {
    uint64_t data;
    uint64_t grad;
    int32_t shape[4];
    int32_t strides[4];
    uint16_t ndim;
    uint16_t flags;
    int32_t _pad;
};

struct WpMesh {
    WpArrayT points;
    WpArrayT velocities;
    WpArrayT indices;
    uint64_t lowers;
    uint64_t uppers;
    uint64_t solid_angle_props;
    int32_t num_points;
    int32_t num_tris;
    WpBVH bvh;
    uint64_t context;
    float average_edge_length;
    int32_t _pad1;
};

// 64-byte cache-line-aligned parent-stores-children BVH2 node
struct alignas(16) PackedBVH2Node {
    float4 c0_lo;  // xyz = c0 min, w = bitcast<float>(c0_ref)
    float4 c0_hi;  // xyz = c0 max, w = bitcast<float>(c1_ref)
    float4 c1_lo;  // xyz = c1 min, w = 0
    float4 c1_hi;  // xyz = c1 max, w = 0
};

// 48-byte 16-byte-aligned triangle (3 x float4 vector loads)
struct alignas(16) PackedTri {
    float4 v0;
    float4 v1;
    float4 v2;
};

struct PackedMeshAtlas {
    PackedBVH2Node* d_nodes;
    PackedTri*      d_tris;
    uint32_t*       d_mesh_roots;
    uint32_t*       d_hfield_roots;
    int             num_nodes;
    int             num_tris;
    int             nmesh;
    int             nhfield;
    int             max_depth;
};

// ---------------------------------------------------------------------------
// Scalar/Vector Device Math Helpers (ALL __forceinline__, ZERO local arrays!)
// ---------------------------------------------------------------------------

struct f3 {
    float x, y, z;
};

struct m33 {
    float m00, m01, m02;
    float m10, m11, m12;
    float m20, m21, m22;
};

__device__ __forceinline__ f3 make_f3(float x, float y, float z) {
    f3 r; r.x = x; r.y = y; r.z = z; return r;
}

__device__ __forceinline__ f3 f3_add(f3 a, f3 b) {
    return make_f3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ f3 f3_sub(f3 a, f3 b) {
    return make_f3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ f3 f3_mul(f3 a, float s) {
    return make_f3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ f3 f3_cw_mul(f3 a, f3 b) {
    return make_f3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__device__ __forceinline__ f3 f3_fma(f3 a, float s, f3 b) {
    return make_f3(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z));
}

__device__ __forceinline__ float f3_dot(f3 a, f3 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}

__device__ __forceinline__ f3 f3_cross(f3 a, f3 b) {
    return make_f3(
        fmaf(a.y, b.z, -a.z * b.y),
        fmaf(a.z, b.x, -a.x * b.z),
        fmaf(a.x, b.y, -a.y * b.x)
    );
}

__device__ __forceinline__ f3 f3_normalize(f3 v) {
    float len2 = f3_dot(v, v);
    if (len2 > 0.0f) {
        float inv = rsqrtf(len2);
        return f3_mul(v, inv);
    }
    return make_f3(0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ f3 f3_normalize_exact(f3 v) {
    float len = sqrtf(f3_dot(v, v));
    if (len > 1.0e-8f) {
        float inv = 1.0f / len;
        return f3_mul(v, inv);
    }
    return make_f3(0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ f3 load_f3(const float* p, size_t idx) {
    const float* q = p + idx * 3;
    return make_f3(__ldg(q), __ldg(q + 1), __ldg(q + 2));
}

__device__ __forceinline__ m33 load_m33(const float* p, size_t idx) {
    const float* q = p + idx * 9;
    m33 r;
    r.m00 = __ldg(q + 0); r.m01 = __ldg(q + 1); r.m02 = __ldg(q + 2);
    r.m10 = __ldg(q + 3); r.m11 = __ldg(q + 4); r.m12 = __ldg(q + 5);
    r.m20 = __ldg(q + 6); r.m21 = __ldg(q + 7); r.m22 = __ldg(q + 8);
    return r;
}

__device__ __forceinline__ f3 mat_mul_vec(const m33& m, f3 v) {
    return make_f3(
        fmaf(m.m00, v.x, fmaf(m.m01, v.y, m.m02 * v.z)),
        fmaf(m.m10, v.x, fmaf(m.m11, v.y, m.m12 * v.z)),
        fmaf(m.m20, v.x, fmaf(m.m21, v.y, m.m22 * v.z))
    );
}

__device__ __forceinline__ f3 matT_mul_vec(const m33& m, f3 v) {
    return make_f3(
        fmaf(m.m00, v.x, fmaf(m.m10, v.y, m.m20 * v.z)),
        fmaf(m.m01, v.x, fmaf(m.m11, v.y, m.m21 * v.z)),
        fmaf(m.m02, v.x, fmaf(m.m12, v.y, m.m22 * v.z))
    );
}

__device__ __forceinline__ m33 mat_mul_mat(const m33& a, const m33& b) {
    m33 r;
    r.m00 = fmaf(a.m00, b.m00, fmaf(a.m01, b.m10, a.m02 * b.m20));
    r.m01 = fmaf(a.m00, b.m01, fmaf(a.m01, b.m11, a.m02 * b.m21));
    r.m02 = fmaf(a.m00, b.m02, fmaf(a.m01, b.m12, a.m02 * b.m22));
    r.m10 = fmaf(a.m10, b.m00, fmaf(a.m11, b.m10, a.m12 * b.m20));
    r.m11 = fmaf(a.m10, b.m01, fmaf(a.m11, b.m11, a.m12 * b.m21));
    r.m12 = fmaf(a.m10, b.m02, fmaf(a.m11, b.m12, a.m12 * b.m22));
    r.m20 = fmaf(a.m20, b.m00, fmaf(a.m21, b.m10, a.m22 * b.m20));
    r.m21 = fmaf(a.m20, b.m01, fmaf(a.m21, b.m11, a.m22 * b.m21));
    r.m22 = fmaf(a.m20, b.m02, fmaf(a.m21, b.m12, a.m22 * b.m22));
    return r;
}

__device__ __forceinline__ float safe_rcp_dir(float d) {
    float ad = fabsf(d);
    if (ad < 1.0e-18f) {
        return (d < 0.0f) ? -1.0e18f : 1.0e18f;
    }
    return 1.0f / d;
}

__device__ __forceinline__ f3 make_inv_dir(f3 d) {
    return make_f3(safe_rcp_dir(d.x), safe_rcp_dir(d.y), safe_rcp_dir(d.z));
}

// FMA slab AABB test with conservative 2-ULP tmax bound
__device__ __forceinline__ int slab_aabb_test(
    f3 inv_dir, f3 neg_orig_inv, float4 lo, float4 hi, float max_t, float& t_near_out
) {
    float tx0 = fmaf(lo.x, inv_dir.x, neg_orig_inv.x);
    float tx1 = fmaf(hi.x, inv_dir.x, neg_orig_inv.x);
    float ty0 = fmaf(lo.y, inv_dir.y, neg_orig_inv.y);
    float ty1 = fmaf(hi.y, inv_dir.y, neg_orig_inv.y);
    float tz0 = fmaf(lo.z, inv_dir.z, neg_orig_inv.z);
    float tz1 = fmaf(hi.z, inv_dir.z, neg_orig_inv.z);

    float tmin = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fmaxf(fminf(tz0, tz1), 0.0f));
    float tmax = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fmaxf(tz0, tz1));
    tmax *= SLAB_TMAX_ULP;
    t_near_out = tmin;
    return (tmin <= fminf(tmax, max_t)) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Transposed SMEM Stack Push/Pop Helpers (blockDim.x = 128, priv = 0 B)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void smem_push(
    uint32_t* smem, uint32_t* overflow, int tid, size_t ray_idx, int overflow_cap,
    int& sp, uint32_t val
) {
    if (sp < SMEM_STACK_DEPTH) {
        smem[sp * BLOCK_DIM + tid] = val;
        ++sp;
    } else if (overflow != nullptr) {
        int ov = sp - SMEM_STACK_DEPTH;
        if (ov < overflow_cap) {
            overflow[ray_idx * (size_t)overflow_cap + (size_t)ov] = val;
            ++sp;
        }
    }
}

__device__ __forceinline__ uint32_t smem_pop(
    uint32_t* smem, uint32_t* overflow, int tid, size_t ray_idx, int overflow_cap,
    int& sp
) {
    --sp;
    if (sp < SMEM_STACK_DEPTH) {
        return smem[sp * BLOCK_DIM + tid];
    }
    if (overflow != nullptr) {
        int ov = sp - SMEM_STACK_DEPTH;
        if (ov < overflow_cap) {
            return overflow[ray_idx * (size_t)overflow_cap + (size_t)ov];
        }
    }
    return BVH2_EMPTY_REF;
}

// ---------------------------------------------------------------------------
// Analytic Primitive Intersections (exact match to mujoco_warp/_src/ray.py)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float safe_div_f(float x, float y) {
    return x / ((y != 0.0f) ? y : MJ_MINVAL_F);
}

__device__ __forceinline__ float ray_quad_roots(float a, float b, float c, float& x0_out, float& x1_out) {
    float det = fmaf(b, b, -a * c);
    if (det < MJ_MINVAL_F) {
        x0_out = -1.0f;
        x1_out = -1.0f;
        return -1.0f;
    }
    det = sqrtf(det);
    float den = safe_div_f(1.0f, a);
    float x0 = (-b - det) * den;
    float x1 = (-b + det) * den;
    x0_out = x0;
    x1_out = x1;
    if (x0 >= 0.0f) return x0;
    if (x1 >= 0.0f) return x1;
    return -1.0f;
}

__device__ __forceinline__ float ray_plane_prim(
    f3 pos, const m33& mat, f3 size, f3 pnt, f3 vec, f3& normal_out
) {
    f3 lpnt = matT_mul_vec(mat, f3_sub(pnt, pos));
    f3 lvec = matT_mul_vec(mat, vec);
    if (lvec.z > -MJ_MINVAL_F) return -1.0f;
    float x = -lpnt.z / lvec.z;
    if (x < 0.0f) return -1.0f;
    float px = fmaf(x, lvec.x, lpnt.x);
    float py = fmaf(x, lvec.y, lpnt.y);
    if ((size.x <= 0.0f || fabsf(px) <= size.x) && (size.y <= 0.0f || fabsf(py) <= size.y)) {
        normal_out = make_f3(mat.m02, mat.m12, mat.m22);
        return x;
    }
    return -1.0f;
}

__device__ __forceinline__ float ray_sphere_prim(
    f3 pos, float dist_sqr, f3 pnt, f3 vec, f3& normal_out
) {
    f3 dif = f3_sub(pnt, pos);
    float a = f3_dot(vec, vec);
    float b = f3_dot(vec, dif);
    float c = f3_dot(dif, dif) - dist_sqr;
    float r0, r1;
    float sol = ray_quad_roots(a, b, c, r0, r1);
    if (sol >= 0.0f) {
        f3 s = f3_fma(vec, sol, pnt);
        normal_out = f3_normalize_exact(f3_sub(s, pos));
    }
    return sol;
}

__device__ __forceinline__ float ray_capsule_prim(
    f3 pos, const m33& mat, f3 size, f3 pnt, f3 vec, f3& normal_out
) {
    float ssz = size.x + size.y;
    f3 dummy_n;
    if (ray_sphere_prim(pos, ssz * ssz, pnt, vec, dummy_n) < 0.0f) return -1.0f;

    f3 lpnt = matT_mul_vec(mat, f3_sub(pnt, pos));
    f3 lvec = matT_mul_vec(mat, vec);

    float x = -1.0f;
    int part = 0;

    float sq_r = size.x * size.x;
    float a = fmaf(lvec.x, lvec.x, lvec.y * lvec.y);
    float b = fmaf(lvec.x, lpnt.x, lvec.y * lpnt.y);
    float c = fmaf(lpnt.x, lpnt.x, fmaf(lpnt.y, lpnt.y, -sq_r));
    float r0, r1;
    float sol = ray_quad_roots(a, b, c, r0, r1);
    if (sol >= 0.0f && fabsf(fmaf(sol, lvec.z, lpnt.z)) <= size.y) {
        x = sol;
    }

    // Top cap
    a += lvec.z * lvec.z;
    f3 ldif = make_f3(lpnt.x, lpnt.y, lpnt.z - size.y);
    b = f3_dot(lvec, ldif);
    c = f3_dot(ldif, ldif) - sq_r;
    ray_quad_roots(a, b, c, r0, r1);
    if (r0 >= 0.0f && fmaf(r0, lvec.z, lpnt.z) >= size.y && (x < 0.0f || r0 < x)) {
        x = r0; part = 1;
    }
    if (r1 >= 0.0f && fmaf(r1, lvec.z, lpnt.z) >= size.y && (x < 0.0f || r1 < x)) {
        x = r1; part = 1;
    }

    // Bottom cap
    ldif.z = lpnt.z + size.y;
    b = f3_dot(lvec, ldif);
    c = f3_dot(ldif, ldif) - sq_r;
    ray_quad_roots(a, b, c, r0, r1);
    if (r0 >= 0.0f && fmaf(r0, lvec.z, lpnt.z) <= -size.y && (x < 0.0f || r0 < x)) {
        x = r0; part = -1;
    }
    if (r1 >= 0.0f && fmaf(r1, lvec.z, lpnt.z) <= -size.y && (x < 0.0f || r1 < x)) {
        x = r1; part = -1;
    }

    if (x >= 0.0f) {
        f3 ln;
        ln.x = fmaf(lvec.x, x, lpnt.x);
        ln.y = fmaf(lvec.y, x, lpnt.y);
        ln.z = (part == 0) ? 0.0f : (fmaf(lvec.z, x, lpnt.z) - size.y * (float)part);
        ln = f3_normalize_exact(ln);
        normal_out = mat_mul_vec(mat, ln);
    }
    return x;
}

__device__ __forceinline__ float ray_ellipsoid_prim(
    f3 pos, const m33& mat, f3 size, f3 pnt, f3 vec, f3& normal_out
) {
    f3 lpnt = matT_mul_vec(mat, f3_sub(pnt, pos));
    f3 lvec = matT_mul_vec(mat, vec);
    f3 s = make_f3(
        safe_div_f(1.0f, size.x * size.x),
        safe_div_f(1.0f, size.y * size.y),
        safe_div_f(1.0f, size.z * size.z)
    );
    f3 slvec = f3_cw_mul(s, lvec);
    float a = f3_dot(slvec, lvec);
    float b = f3_dot(slvec, lpnt);
    float c = f3_dot(f3_cw_mul(s, lpnt), lpnt) - 1.0f;
    float r0, r1;
    float sol = ray_quad_roots(a, b, c, r0, r1);
    if (sol >= 0.0f) {
        f3 l = f3_fma(lvec, sol, lpnt);
        f3 ln = f3_normalize_exact(f3_cw_mul(s, l));
        normal_out = mat_mul_vec(mat, ln);
    }
    return sol;
}

__device__ __forceinline__ float ray_cylinder_prim(
    f3 pos, const m33& mat, f3 size, f3 pnt, f3 vec, f3& normal_out
) {
    float ssz = fmaf(size.x, size.x, size.y * size.y);
    f3 dummy_n;
    if (ray_sphere_prim(pos, ssz, pnt, vec, dummy_n) < 0.0f) return -1.0f;

    f3 lpnt = matT_mul_vec(mat, f3_sub(pnt, pos));
    f3 lvec = matT_mul_vec(mat, vec);
    float x = -1.0f;
    int part = 0;
    float sq_r = size.x * size.x;

    if (fabsf(lvec.z) > MJ_MINVAL_F) {
        float inv_lz = 1.0f / lvec.z;
        // Bottom cap (side = -1)
        float sol0 = (-size.y - lpnt.z) * inv_lz;
        if (sol0 >= 0.0f) {
            float px = fmaf(sol0, lvec.x, lpnt.x);
            float py = fmaf(sol0, lvec.y, lpnt.y);
            if (fmaf(px, px, py * py) <= sq_r) {
                x = sol0; part = -1;
            }
        }
        // Top cap (side = +1)
        float sol1 = (size.y - lpnt.z) * inv_lz;
        if (sol1 >= 0.0f) {
            float px = fmaf(sol1, lvec.x, lpnt.x);
            float py = fmaf(sol1, lvec.y, lpnt.y);
            if (fmaf(px, px, py * py) <= sq_r && (x < 0.0f || sol1 < x)) {
                x = sol1; part = 1;
            }
        }
    }

    float a = fmaf(lvec.x, lvec.x, lvec.y * lvec.y);
    float b = fmaf(lvec.x, lpnt.x, lvec.y * lpnt.y);
    float c = fmaf(lpnt.x, lpnt.x, fmaf(lpnt.y, lpnt.y, -sq_r));
    float r0, r1;
    float sol = ray_quad_roots(a, b, c, r0, r1);
    if (sol >= 0.0f && fabsf(fmaf(sol, lvec.z, lpnt.z)) <= size.y) {
        if (x < 0.0f || sol < x) {
            x = sol; part = 0;
        }
    }

    if (x >= 0.0f) {
        f3 ln;
        if (part == 0) {
            ln = f3_normalize_exact(make_f3(fmaf(lvec.x, x, lpnt.x), fmaf(lvec.y, x, lpnt.y), 0.0f));
        } else {
            ln = make_f3(0.0f, 0.0f, (float)part);
        }
        normal_out = mat_mul_vec(mat, ln);
    }
    return x;
}

__device__ __forceinline__ float ray_box_prim(
    f3 pos, const m33& mat, f3 size, f3 pnt, f3 vec, f3& normal_out
) {
    float ssz = f3_dot(size, size);
    f3 dummy_n;
    if (ray_sphere_prim(pos, ssz, pnt, vec, dummy_n) < 0.0f) return -1.0f;

    f3 lpnt = matT_mul_vec(mat, f3_sub(pnt, pos));
    f3 lvec = matT_mul_vec(mat, vec);

    float x = -1.0f;
    int face_axis = -1;
    float face_side = 0.0f;

    // Unrolled X, Y, Z axes (zero local array indexing!)
    if (fabsf(lvec.x) > MJ_MINVAL_F) {
        float inv = 1.0f / lvec.x;
        float s0 = (-size.x - lpnt.x) * inv;
        if (s0 >= 0.0f && fabsf(fmaf(s0, lvec.y, lpnt.y)) <= size.y && fabsf(fmaf(s0, lvec.z, lpnt.z)) <= size.z) {
            if (x < 0.0f || s0 < x) { x = s0; face_axis = 0; face_side = -1.0f; }
        }
        float s1 = (size.x - lpnt.x) * inv;
        if (s1 >= 0.0f && fabsf(fmaf(s1, lvec.y, lpnt.y)) <= size.y && fabsf(fmaf(s1, lvec.z, lpnt.z)) <= size.z) {
            if (x < 0.0f || s1 < x) { x = s1; face_axis = 0; face_side = 1.0f; }
        }
    }
    if (fabsf(lvec.y) > MJ_MINVAL_F) {
        float inv = 1.0f / lvec.y;
        float s0 = (-size.y - lpnt.y) * inv;
        if (s0 >= 0.0f && fabsf(fmaf(s0, lvec.x, lpnt.x)) <= size.x && fabsf(fmaf(s0, lvec.z, lpnt.z)) <= size.z) {
            if (x < 0.0f || s0 < x) { x = s0; face_axis = 1; face_side = -1.0f; }
        }
        float s1 = (size.y - lpnt.y) * inv;
        if (s1 >= 0.0f && fabsf(fmaf(s1, lvec.x, lpnt.x)) <= size.x && fabsf(fmaf(s1, lvec.z, lpnt.z)) <= size.z) {
            if (x < 0.0f || s1 < x) { x = s1; face_axis = 1; face_side = 1.0f; }
        }
    }
    if (fabsf(lvec.z) > MJ_MINVAL_F) {
        float inv = 1.0f / lvec.z;
        float s0 = (-size.z - lpnt.z) * inv;
        if (s0 >= 0.0f && fabsf(fmaf(s0, lvec.x, lpnt.x)) <= size.x && fabsf(fmaf(s0, lvec.y, lpnt.y)) <= size.y) {
            if (x < 0.0f || s0 < x) { x = s0; face_axis = 2; face_side = -1.0f; }
        }
        float s1 = (size.z - lpnt.z) * inv;
        if (s1 >= 0.0f && fabsf(fmaf(s1, lvec.x, lpnt.x)) <= size.x && fabsf(fmaf(s1, lvec.y, lpnt.y)) <= size.y) {
            if (x < 0.0f || s1 < x) { x = s1; face_axis = 2; face_side = 1.0f; }
        }
    }

    if (x >= 0.0f) {
        f3 ln = make_f3(
            (face_axis == 0) ? face_side : 0.0f,
            (face_axis == 1) ? face_side : 0.0f,
            (face_axis == 2) ? face_side : 0.0f
        );
        normal_out = mat_mul_vec(mat, ln);
    }
    return x;
}

// ---------------------------------------------------------------------------
// Packed BVH2 Triangle Leaf + Traversal (Zero-Spill SMEM Stack, Fast Pre-Edge MT)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void test_packed_leaf_mt(
    const PackedTri* __restrict__ packed_tris,
    uint32_t leaf_ref,
    f3 lpnt,
    f3 lvec,
    float& best_t,
    int& best_tri
) {
    uint32_t tri_start = leaf_ref & BVH2_START_MASK;
    uint32_t tri_count = (leaf_ref >> BVH2_COUNT_SHIFT) & BVH2_COUNT_MASK;
    uint32_t tri_end = tri_start + tri_count;

    for (uint32_t ti = tri_start; ti < tri_end; ++ti) {
        // PackedTri stores v0, e1=(v1-v0), e2=(v2-v0) as 3 x float4!
        const float4* tp = reinterpret_cast<const float4*>(packed_tris + ti);
        float4 v0 = __ldg(tp + 0);
        float4 e1_4 = __ldg(tp + 1);
        float4 e2_4 = __ldg(tp + 2);

        f3 e1 = make_f3(e1_4.x, e1_4.y, e1_4.z);
        f3 e2 = make_f3(e2_4.x, e2_4.y, e2_4.z);

        // pvec = cross(lvec, e2); det = dot(e1, pvec) = -dot(lvec, cross(e1, e2)).
        // Front-facing triangles satisfy det > 0 (inline backface culling!).
        f3 pvec = f3_cross(lvec, e2);
        float det = f3_dot(e1, pvec);
        if (det <= 0.0f) continue;

        f3 tvec = make_f3(lpnt.x - v0.x, lpnt.y - v0.y, lpnt.z - v0.z);
        float u = f3_dot(tvec, pvec);
        if (u < 0.0f || u > det) continue;

        f3 qvec = f3_cross(tvec, e1);
        float v = f3_dot(lvec, qvec);
        if (v < 0.0f || (u + v) > det) continue;

        float T = f3_dot(e2, qvec);
        if (T < 0.0f || T >= best_t * det) continue;

        best_t = T / det;
        best_tri = (int)ti;
    }
}

__device__ __forceinline__ float trace_packed_mesh_bvh2(
    const PackedBVH2Node* __restrict__ packed_nodes,
    const PackedTri* __restrict__ packed_tris,
    uint32_t root_ref,
    const float* __restrict__ geom_xpos,
    const float* __restrict__ geom_xmat,
    size_t gidx,
    f3 ray_origin, f3 ray_dir,
    float max_t,
    uint32_t* smem_stack,
    uint32_t* overflow,
    int tid, size_t ray_idx, int overflow_cap,
    int base_sp,
    f3& normal_out
) {
    if (root_ref == BVH2_EMPTY_REF) return -1.0f;

    f3 lpnt, lvec;
    {
        f3 pos = load_f3(geom_xpos, gidx);
        m33 mat = load_m33(geom_xmat, gidx);
        lpnt = matT_mul_vec(mat, f3_sub(ray_origin, pos));
        lvec = matT_mul_vec(mat, ray_dir);
    }

    float best_t = max_t;
    int best_tri = -1;

    f3 inv_lvec = make_inv_dir(lvec);
    f3 neg_lpnt_inv = make_f3(-lpnt.x * inv_lvec.x, -lpnt.y * inv_lvec.y, -lpnt.z * inv_lvec.z);

    int sp = base_sp;
    uint32_t cur = root_ref;

    for (;;) {
        if (cur & BVH2_LEAF_BIT) {
            test_packed_leaf_mt(packed_tris, cur, lpnt, lvec, best_t, best_tri);
            if (sp == base_sp) break;
            cur = smem_pop(smem_stack, overflow, tid, ray_idx, overflow_cap, sp);
            continue;
        }

        // Single 64-byte cache-line fetch (4 x float4)
        const float4* np = reinterpret_cast<const float4*>(packed_nodes + cur);
        float4 c0_lo = __ldg(np + 0);
        float4 c0_hi = __ldg(np + 1);
        float4 c1_lo = __ldg(np + 2);
        float4 c1_hi = __ldg(np + 3);

        float t0 = 0.0f, t1 = 0.0f;
        int h0 = slab_aabb_test(inv_lvec, neg_lpnt_inv, c0_lo, c0_hi, best_t, t0);
        int h1 = slab_aabb_test(inv_lvec, neg_lpnt_inv, c1_lo, c1_hi, best_t, t1);

        uint32_t r0 = __float_as_uint(c0_lo.w);
        uint32_t r1 = __float_as_uint(c0_hi.w);

        if (h0 & h1) {
            uint32_t near_r = (t0 <= t1) ? r0 : r1;
            uint32_t far_r  = (t0 <= t1) ? r1 : r0;
            smem_push(smem_stack, overflow, tid, ray_idx, overflow_cap, sp, far_r);
            cur = near_r;
        } else if (h0) {
            cur = r0;
        } else if (h1) {
            cur = r1;
        } else {
            if (sp == base_sp) break;
            cur = smem_pop(smem_stack, overflow, tid, ray_idx, overflow_cap, sp);
        }
    }

    if (best_tri >= 0) {
        const float4* tp = reinterpret_cast<const float4*>(packed_tris + best_tri);
        float4 e1_4 = __ldg(tp + 1);
        float4 e2_4 = __ldg(tp + 2);
        f3 ln = f3_cross(make_f3(e1_4.x, e1_4.y, e1_4.z), make_f3(e2_4.x, e2_4.y, e2_4.z));
        m33 mat = load_m33(geom_xmat, gidx);
        normal_out = f3_normalize_exact(mat_mul_vec(mat, ln));
        return best_t;
    }
    return -1.0f;
}

// ---------------------------------------------------------------------------
// Kernel Parameter Structs (By-value in constant memory -> clean mp_31 ABI!)
// ---------------------------------------------------------------------------

struct SceneParams {
    // Model geometry arrays
    int ngeom;
    int nmat;
    int nbody;
    int bvh_ngeom;
    int geom_dataid_rows;
    int geom_matid_rows;
    int geom_size_rows;
    int geom_rgba_rows;
    int mat_rgba_rows;

    const int*    body_weldid;
    const int*    geom_type;
    const int*    geom_bodyid;
    const int*    geom_dataid;
    const int*    geom_matid;
    const int*    geom_group;
    const float*  geom_size;
    const float4* geom_rgba;
    const float4* mat_rgba;

    // Live Data arrays
    const float*  geom_xpos;
    const float*  geom_xmat;
    const float*  body_xpos;
    const float*  body_xmat;

    // Scene BVH arrays (from Warp WpBVH, refit in-place each frame)
    const float4* scene_node_lowers;
    const float4* scene_node_uppers;
    const int*    scene_prim_indices;
    const int*    group_root;
    const int*    enabled_geom_ids;

    // Packed Mesh + Hfield BVH2 Atlas
    const PackedBVH2Node* packed_nodes;
    const PackedTri*      packed_tris;
    const uint32_t*       mesh_roots;
    const uint32_t*       hfield_roots;
    int                   nmesh;
    int                   nhfield;

    // Optional global stack overflow buffer (nullptr when max_depth < SMEM_STACK_DEPTH)
    uint32_t* overflow_buf;
    int       overflow_cap;

    // Filtering
    uint32_t geomgroup_mask;
    int      flg_static;
    int      bodyexclude;
    float    max_dist;
};

struct CameraRenderParams {
    SceneParams scene;

    int   nworld;
    int   width;
    int   height;
    int   tiles_x;
    float half_w;
    float half_h;
    float inv_width;
    float inv_height;

    int   track_mode;
    int   body_id;
    f3    local_pos;
    m33   local_rot;
    f3    target_offset;

    float miss_depth;
    int   z_depth;
    int   render_rgb;
    int   write_rgbd_chw;
    int   checkerboard_ground;
    float inv_checker_tile_size;
    f3    light_dir;
    f3    fill_dir;

    float* depth_out;
    float* normal_out;
    int*   seg_out;
    float* rgb_out;
    float* rgbd_chw_out;
};

struct LidarScanParams {
    SceneParams scene;

    int   nworld;
    int   num_rays;
    int   align_mode;
    int   body_id;
    f3    mount_pos;
    m33   mount_rot;
    float miss_range;

    const float* local_origins;
    const float* local_dirs;

    float* ranges_out;
    float* hit_points_out;
    float* normals_out;
    int*   geomids_out;
};

// ---------------------------------------------------------------------------
// Unified Scene + Mesh BVH Raycast Core (Zero-Spill Transposed SMEM Stack)
// ---------------------------------------------------------------------------

template <int KERNEL_KIND>
__device__ __forceinline__ int trace_scene_geom(
    const SceneParams& sc,
    int worldid,
    int geomid,
    f3 ray_origin,
    f3 ray_dir,
    float& min_dist,
    int& min_geomid,
    f3& min_normal,
    uint32_t* smem_stack,
    int tid, size_t ray_idx,
    int scene_sp
) {
    int bodyid = __ldg(sc.geom_bodyid + geomid);
    if (bodyid == sc.bodyexclude) return 0;

    int w_matid = (sc.geom_matid_rows == 1) ? 0 : (worldid % sc.geom_matid_rows);
    int matid = __ldg(sc.geom_matid + (size_t)w_matid * sc.ngeom + geomid);

    if (matid < 0) {
        int w_rgba = (sc.geom_rgba_rows == 1) ? 0 : (worldid % sc.geom_rgba_rows);
        float4 gr = __ldg(sc.geom_rgba + (size_t)w_rgba * sc.ngeom + geomid);
        if (gr.w == 0.0f) return 0;
    } else if (sc.mat_rgba != nullptr) {
        int w_mrgba = (sc.mat_rgba_rows == 1) ? 0 : (worldid % sc.mat_rgba_rows);
        float4 mr = __ldg(sc.mat_rgba + (size_t)w_mrgba * sc.nmat + matid);
        if (mr.w == 0.0f) return 0;
    }

    if (!sc.flg_static && __ldg(sc.body_weldid + bodyid) == 0) return 0;

    int grp = __ldg(sc.geom_group + geomid);
    if (grp < 0) grp = 0;
    if (grp > 5) grp = 5;
    if ((sc.geomgroup_mask & (1u << grp)) == 0u) return 0;

    size_t gidx = (size_t)worldid * sc.ngeom + geomid;
    int gtype = __ldg(sc.geom_type + geomid);

    float dist = -1.0f;
    f3 normal = make_f3(0.0f, 0.0f, 0.0f);

    if constexpr (KERNEL_KIND != KERNEL_PRIM_ONLY) {
        if (gtype == GEOM_MESH || gtype == GEOM_HFIELD) {
            int w_dataid = (sc.geom_dataid_rows == 1) ? 0 : (worldid % sc.geom_dataid_rows);
            int did = __ldg(sc.geom_dataid + (size_t)w_dataid * sc.ngeom + geomid);
            if (did >= 0) {
                uint32_t root_ref = (gtype == GEOM_MESH)
                    ? ((did < sc.nmesh) ? __ldg(sc.mesh_roots + did) : BVH2_EMPTY_REF)
                    : ((did < sc.nhfield) ? __ldg(sc.hfield_roots + did) : BVH2_EMPTY_REF);
                dist = trace_packed_mesh_bvh2(
                    sc.packed_nodes, sc.packed_tris, root_ref,
                    sc.geom_xpos, sc.geom_xmat, gidx,
                    ray_origin, ray_dir, min_dist,
                    smem_stack, sc.overflow_buf, tid, ray_idx, sc.overflow_cap,
                    scene_sp, normal
                );
            }
            if (dist >= 0.0f && dist < min_dist) {
                min_dist = dist;
                min_geomid = geomid;
                min_normal = normal;
                return 1;
            }
            return 0;
        }
    }

    f3 pos = load_f3(sc.geom_xpos, gidx);
    m33 mat = load_m33(sc.geom_xmat, gidx);

    int w_size = (sc.geom_size_rows == 1) ? 0 : (worldid % sc.geom_size_rows);
    f3 sz = load_f3(sc.geom_size, (size_t)w_size * sc.ngeom + geomid);

    if constexpr (KERNEL_KIND == KERNEL_MESH_PLANE) {
        if (gtype == GEOM_PLANE) {
            dist = ray_plane_prim(pos, mat, sz, ray_origin, ray_dir, normal);
        }
    } else {
        if (gtype == GEOM_PLANE) {
            dist = ray_plane_prim(pos, mat, sz, ray_origin, ray_dir, normal);
        } else if (gtype == GEOM_SPHERE) {
            dist = ray_sphere_prim(pos, sz.x * sz.x, ray_origin, ray_dir, normal);
        } else if (gtype == GEOM_CAPSULE) {
            dist = ray_capsule_prim(pos, mat, sz, ray_origin, ray_dir, normal);
        } else if (gtype == GEOM_BOX) {
            dist = ray_box_prim(pos, mat, sz, ray_origin, ray_dir, normal);
        } else if (gtype == GEOM_CYLINDER) {
            dist = ray_cylinder_prim(pos, mat, sz, ray_origin, ray_dir, normal);
        } else if (gtype == GEOM_ELLIPSOID) {
            dist = ray_ellipsoid_prim(pos, mat, sz, ray_origin, ray_dir, normal);
        }
    }

    if (dist >= 0.0f && dist < min_dist) {
        min_dist = dist;
        min_geomid = geomid;
        min_normal = normal;
        return 1;
    }
    return 0;
}

template <int KERNEL_KIND>
__device__ __forceinline__ void trace_scene_bvh(
    const SceneParams& sc,
    int worldid,
    f3 ray_origin,
    f3 ray_dir,
    uint32_t* smem_stack,
    int tid,
    size_t ray_idx,
    float& out_dist,
    int& out_geomid,
    f3& out_normal
) {
    float min_dist = sc.max_dist;
    int min_geomid = -1;
    f3 min_normal = make_f3(0.0f, 0.0f, 0.0f);

    int root = __ldg(sc.group_root + worldid);
    if (root < 0) {
        out_dist = -1.0f;
        out_geomid = -1;
        out_normal = min_normal;
        return;
    }

    f3 inv_dir = make_inv_dir(ray_dir);
    f3 neg_orig_inv = make_f3(-ray_origin.x * inv_dir.x, -ray_origin.y * inv_dir.y, -ray_origin.z * inv_dir.z);

    float4 r_lo = __ldg(sc.scene_node_lowers + root);
    float4 r_hi = __ldg(sc.scene_node_uppers + root);
    float t_root = 0.0f;
    if (!slab_aabb_test(inv_dir, neg_orig_inv, r_lo, r_hi, min_dist, t_root)) {
        out_dist = -1.0f;
        out_geomid = -1;
        out_normal = min_normal;
        return;
    }

    int world_base = worldid * sc.bvh_ngeom;
    int sp = 0;
    uint32_t cur_lo_w = __float_as_uint(r_lo.w);
    uint32_t cur_hi_w = __float_as_uint(r_hi.w);

    for (;;) {
        if (cur_lo_w & 0x80000000u) {
            int p_start = (int)(cur_lo_w & 0x7FFFFFFFu);
            int p_end   = (int)(cur_hi_w & 0x7FFFFFFFu);
            for (int pc = p_start; pc < p_end; ++pc) {
                int bounds_nr = __ldg(sc.scene_prim_indices + pc);
                int bvh_local = bounds_nr - world_base;
                int geomid = __ldg(sc.enabled_geom_ids + bvh_local);
                trace_scene_geom<KERNEL_KIND>(
                    sc, worldid, geomid, ray_origin, ray_dir,
                    min_dist, min_geomid, min_normal,
                    smem_stack, tid, ray_idx, sp
                );
            }
        } else {
            int left_idx  = (int)(cur_lo_w & 0x7FFFFFFFu);
            int right_idx = (int)(cur_hi_w & 0x7FFFFFFFu);

            float4 l_lo = __ldg(sc.scene_node_lowers + left_idx);
            float4 l_hi = __ldg(sc.scene_node_uppers + left_idx);
            float4 ri_lo = __ldg(sc.scene_node_lowers + right_idx);
            float4 ri_hi = __ldg(sc.scene_node_uppers + right_idx);

            float t0 = 0.0f, t1 = 0.0f;
            int h0 = slab_aabb_test(inv_dir, neg_orig_inv, l_lo, l_hi, min_dist, t0);
            int h1 = slab_aabb_test(inv_dir, neg_orig_inv, ri_lo, ri_hi, min_dist, t1);

            if (h0 & h1) {
                if (t0 <= t1) {
                    smem_push(smem_stack, sc.overflow_buf, tid, ray_idx, sc.overflow_cap, sp, (uint32_t)right_idx);
                    cur_lo_w = __float_as_uint(l_lo.w);
                    cur_hi_w = __float_as_uint(l_hi.w);
                } else {
                    smem_push(smem_stack, sc.overflow_buf, tid, ray_idx, sc.overflow_cap, sp, (uint32_t)left_idx);
                    cur_lo_w = __float_as_uint(ri_lo.w);
                    cur_hi_w = __float_as_uint(ri_hi.w);
                }
                continue;
            } else if (h0) {
                cur_lo_w = __float_as_uint(l_lo.w);
                cur_hi_w = __float_as_uint(l_hi.w);
                continue;
            } else if (h1) {
                cur_lo_w = __float_as_uint(ri_lo.w);
                cur_hi_w = __float_as_uint(ri_hi.w);
                continue;
            }
        }

        // Pop next pending scene node and re-test its AABB against updated min_dist!
        int found = 0;
        while (sp > 0) {
            uint32_t nxt = smem_pop(smem_stack, sc.overflow_buf, tid, ray_idx, sc.overflow_cap, sp);
            float4 n_lo = __ldg(sc.scene_node_lowers + nxt);
            float4 n_hi = __ldg(sc.scene_node_uppers + nxt);
            float tn = 0.0f;
            if (slab_aabb_test(inv_dir, neg_orig_inv, n_lo, n_hi, min_dist, tn)) {
                cur_lo_w = __float_as_uint(n_lo.w);
                cur_hi_w = __float_as_uint(n_hi.w);
                found = 1;
                break;
            }
        }
        if (!found) break;
    }

    if (min_geomid >= 0) {
        out_dist = min_dist;
        out_geomid = min_geomid;
        out_normal = f3_normalize_exact(min_normal);
    } else {
        out_dist = -1.0f;
        out_geomid = -1;
        out_normal = make_f3(0.0f, 0.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// Camera Pose + Physically Grounded Shading (exact match to musa_batch_camera.py)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void compute_camera_pose(
    const CameraRenderParams& p, int worldid, f3& cam_pos, m33& cam_rot
) {
    if (p.track_mode == 0 || p.body_id < 0) {
        cam_pos = p.local_pos;
        cam_rot = p.local_rot;
        return;
    }
    size_t bidx = (size_t)worldid * p.scene.nbody + p.body_id;
    f3 bpos = load_f3(p.scene.body_xpos, bidx);
    if (p.track_mode == 1) {
        m33 bmat = load_m33(p.scene.body_xmat, bidx);
        cam_pos = f3_add(bpos, mat_mul_vec(bmat, p.local_pos));
        cam_rot = mat_mul_mat(bmat, p.local_rot);
        return;
    }
    // track_mode == 2: chase camera
    cam_pos = f3_add(bpos, p.local_pos);
    f3 target = f3_add(bpos, p.target_offset);
    f3 fwd = f3_sub(target, cam_pos);
    float flen = sqrtf(f3_dot(fwd, fwd));
    if (flen < 1.0e-8f) {
        cam_rot = p.local_rot;
        return;
    }
    fwd = f3_mul(fwd, 1.0f / flen);
    f3 right = f3_cross(fwd, make_f3(0.0f, 0.0f, 1.0f));
    float rlen = sqrtf(f3_dot(right, right));
    if (rlen < 1.0e-6f) {
        right = f3_cross(fwd, make_f3(0.0f, 1.0f, 0.0f));
        rlen = sqrtf(f3_dot(right, right));
    }
    right = f3_mul(right, 1.0f / rlen);
    f3 cam_up = f3_normalize_exact(f3_cross(right, fwd));
    cam_rot.m00 = right.x; cam_rot.m01 = cam_up.x; cam_rot.m02 = -fwd.x;
    cam_rot.m10 = right.y; cam_rot.m11 = cam_up.y; cam_rot.m12 = -fwd.y;
    cam_rot.m20 = right.z; cam_rot.m21 = cam_up.z; cam_rot.m22 = -fwd.z;
}

__device__ __forceinline__ float clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

__device__ __forceinline__ f3 shade_hit_rgb(
    const CameraRenderParams& p,
    int worldid, int geomid, float hit_dist, f3 hit_pt, f3 normal, f3 ray_dir
) {
    const SceneParams& sc = p.scene;
    int w_matid = (sc.geom_matid_rows == 1) ? 0 : (worldid % sc.geom_matid_rows);
    int matid = __ldg(sc.geom_matid + (size_t)w_matid * sc.ngeom + geomid);
    float4 rgba;
    if (matid >= 0 && sc.mat_rgba != nullptr) {
        int w_mrgba = (sc.mat_rgba_rows == 1) ? 0 : (worldid % sc.mat_rgba_rows);
        rgba = __ldg(sc.mat_rgba + (size_t)w_mrgba * sc.nmat + matid);
    } else {
        int w_rgba = (sc.geom_rgba_rows == 1) ? 0 : (worldid % sc.geom_rgba_rows);
        rgba = __ldg(sc.geom_rgba + (size_t)w_rgba * sc.ngeom + geomid);
    }
    f3 albedo = make_f3(rgba.x, rgba.y, rgba.z);

    if (p.checkerboard_ground && __ldg(sc.geom_type + geomid) == GEOM_PLANE) {
        size_t gidx = (size_t)worldid * sc.ngeom + geomid;
        f3 gpos = load_f3(sc.geom_xpos, gidx);
        m33 grot = load_m33(sc.geom_xmat, gidx);
        f3 lp = matT_mul_vec(grot, f3_sub(hit_pt, gpos));
        int ix = (int)floorf(lp.x * p.inv_checker_tile_size);
        int iy = (int)floorf(lp.y * p.inv_checker_tile_size);
        int parity = (ix + iy) & 1;
        float fade = expf(-0.045f * hit_dist);
        f3 tile_col = (parity == 0) ? make_f3(0.76f, 0.80f, 0.85f) : make_f3(0.50f, 0.56f, 0.63f);
        float omf = 1.0f - fade;
        albedo = make_f3(
            fmaf(0.63f, omf, tile_col.x * fade),
            fmaf(0.68f, omf, tile_col.y * fade),
            fmaf(0.74f, omf, tile_col.z * fade)
        );
    }

    f3 n = normal;
    if (f3_dot(n, ray_dir) > 0.0f) {
        n = make_f3(-n.x, -n.y, -n.z);
    }
    f3 view_dir = make_f3(-ray_dir.x, -ray_dir.y, -ray_dir.z);

    float up_factor = 0.5f * (n.z + 1.0f);
    float om_up = 1.0f - up_factor;
    f3 ambient = make_f3(
        fmaf(0.20f, om_up, 0.32f * up_factor),
        fmaf(0.23f, om_up, 0.36f * up_factor),
        fmaf(0.28f, om_up, 0.42f * up_factor)
    );

    float ndotl = fmaxf(f3_dot(n, p.light_dir), 0.0f);
    f3 half_vec = f3_normalize_exact(f3_add(p.light_dir, view_dir));
    float nh = fmaxf(f3_dot(n, half_vec), 0.0f);
    // Exact nh^32 via 5 squarings (zero powf overhead!)
    float nh2 = nh * nh;
    float nh4 = nh2 * nh2;
    float nh8 = nh4 * nh4;
    float nh16 = nh8 * nh8;
    float spec = (nh16 * nh16) * 0.24f;

    float fill_ndotl = fmaxf(f3_dot(n, p.fill_dir), 0.0f) * 0.22f;
    float ao = fmaf(0.14f, clamp01(hit_pt.z * 2.5f), 0.86f);

    f3 diff = make_f3(
        ambient.x + fmaf(0.74f, ndotl, 0.55f * fill_ndotl),
        ambient.y + fmaf(0.73f, ndotl, 0.62f * fill_ndotl),
        ambient.z + fmaf(0.70f, ndotl, 0.72f * fill_ndotl)
    );
    f3 col = make_f3(
        fmaf(albedo.x * diff.x, ao, spec),
        fmaf(albedo.y * diff.y, ao, spec),
        fmaf(albedo.z * diff.z, ao, spec)
    );

    float fog = 1.0f - expf(-0.018f * hit_dist);
    float om_fog = 1.0f - fog;
    col = make_f3(
        clamp01(fmaf(col.x, om_fog, 0.72f * fog)),
        clamp01(fmaf(col.y, om_fog, 0.80f * fog)),
        clamp01(fmaf(col.z, om_fog, 0.90f * fog))
    );
    return col;
}

__device__ __forceinline__ f3 sky_color_rgb(f3 ray_dir) {
    float t = clamp01(fmaf(ray_dir.z, 1.4f, 0.12f));
    float omt = 1.0f - t;
    return make_f3(
        fmaf(0.76f, omt, 0.28f * t),
        fmaf(0.83f, omt, 0.46f * t),
        fmaf(0.92f, omt, 0.74f * t)
    );
}

// ---------------------------------------------------------------------------
// __global__ Kernels (blockDim.x = 128, transposed SMEM stack, priv = 0 B)
// ---------------------------------------------------------------------------

template <int KERNEL_KIND>
__global__ void __launch_bounds__(BLOCK_DIM)
render_camera_smem_bvh_kernel(const CameraRenderParams p) {
    __shared__ uint32_t smem_stack[SMEM_STACK_DEPTH * BLOCK_DIM];

    const int worldid = (int)blockIdx.y;
    const int tile_id = (int)blockIdx.x;
    const int tile_y = tile_id / p.tiles_x;
    const int tile_x = tile_id - tile_y * p.tiles_x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 16x8 block tile composed of four 8x4 warp tiles
    const int px = tile_x * 16 + ((warp_id & 1) << 3) + (lane & 7);
    const int py = tile_y * 8  + ((warp_id >> 1) << 2) + (lane >> 3);
    if (px >= p.width || py >= p.height) return;

    f3 cam_pos;
    m33 cam_rot;
    compute_camera_pose(p, worldid, cam_pos, cam_rot);

    float u = ((float)px + 0.5f) / (float)p.width;
    float v = ((float)py + 0.5f) / (float)p.height;
    float cx = (2.0f * u - 1.0f) * p.half_w;
    float cy = (1.0f - 2.0f * v) * p.half_h;
    f3 ray_cam = f3_normalize_exact(make_f3(cx, cy, -1.0f));
    f3 ray_dir = f3_normalize_exact(mat_mul_vec(cam_rot, ray_cam));

    size_t hw = (size_t)p.height * (size_t)p.width;
    size_t pix_off = (size_t)py * (size_t)p.width + (size_t)px;
    size_t out_idx = (size_t)worldid * hw + pix_off;

    float hit_dist = -1.0f;
    int hit_gid = -1;
    f3 hit_normal = make_f3(0.0f, 0.0f, 0.0f);

    trace_scene_bvh<KERNEL_KIND>(
        p.scene, worldid, cam_pos, ray_dir,
        smem_stack, tid, out_idx,
        hit_dist, hit_gid, hit_normal
    );

    if (hit_gid >= 0) {
        float out_d = p.z_depth ? (hit_dist * (-ray_cam.z)) : hit_dist;
        p.depth_out[out_idx] = out_d;
        p.normal_out[out_idx * 3 + 0] = hit_normal.x;
        p.normal_out[out_idx * 3 + 1] = hit_normal.y;
        p.normal_out[out_idx * 3 + 2] = hit_normal.z;
        p.seg_out[out_idx] = hit_gid;

        if (p.render_rgb) {
            f3 hit_pt = f3_fma(ray_dir, hit_dist, cam_pos);
            f3 col = shade_hit_rgb(p, worldid, hit_gid, hit_dist, hit_pt, hit_normal, ray_dir);
            p.rgb_out[out_idx * 3 + 0] = col.x;
            p.rgb_out[out_idx * 3 + 1] = col.y;
            p.rgb_out[out_idx * 3 + 2] = col.z;
            if (p.write_rgbd_chw) {
                float norm_d = clamp01(out_d / p.scene.max_dist);
                size_t chw_base = (size_t)worldid * (4u * hw) + pix_off;
                p.rgbd_chw_out[chw_base + 0u * hw] = col.x;
                p.rgbd_chw_out[chw_base + 1u * hw] = col.y;
                p.rgbd_chw_out[chw_base + 2u * hw] = col.z;
                p.rgbd_chw_out[chw_base + 3u * hw] = norm_d;
            }
        }
    } else {
        p.depth_out[out_idx] = p.miss_depth;
        p.normal_out[out_idx * 3 + 0] = 0.0f;
        p.normal_out[out_idx * 3 + 1] = 0.0f;
        p.normal_out[out_idx * 3 + 2] = 0.0f;
        p.seg_out[out_idx] = -1;

        if (p.render_rgb) {
            f3 col = sky_color_rgb(ray_dir);
            p.rgb_out[out_idx * 3 + 0] = col.x;
            p.rgb_out[out_idx * 3 + 1] = col.y;
            p.rgb_out[out_idx * 3 + 2] = col.z;
            if (p.write_rgbd_chw) {
                size_t chw_base = (size_t)worldid * (4u * hw) + pix_off;
                p.rgbd_chw_out[chw_base + 0u * hw] = col.x;
                p.rgbd_chw_out[chw_base + 1u * hw] = col.y;
                p.rgbd_chw_out[chw_base + 2u * hw] = col.z;
                p.rgbd_chw_out[chw_base + 3u * hw] = 1.0f;
            }
        }
    }
}

template <int KERNEL_KIND>
__global__ void __launch_bounds__(BLOCK_DIM)
lidar_scan_smem_bvh_kernel(const LidarScanParams p) {
    __shared__ uint32_t smem_stack[SMEM_STACK_DEPTH * BLOCK_DIM];

    const int worldid = (int)blockIdx.y;
    const int rayid = (int)blockIdx.x * BLOCK_DIM + (int)threadIdx.x;
    const int tid = (int)threadIdx.x;
    if (rayid >= p.num_rays) return;

    f3 base_pos = p.mount_pos;
    m33 base_rot = p.mount_rot;
    if (p.align_mode == 1 && p.body_id >= 0) {
        size_t bidx = (size_t)worldid * p.scene.nbody + p.body_id;
        f3 bpos = load_f3(p.scene.body_xpos, bidx);
        m33 bmat = load_m33(p.scene.body_xmat, bidx);
        base_pos = f3_add(bpos, mat_mul_vec(bmat, p.mount_pos));
        base_rot = mat_mul_mat(bmat, p.mount_rot);
    } else if (p.align_mode == 2 && p.body_id >= 0) {
        size_t bidx = (size_t)worldid * p.scene.nbody + p.body_id;
        f3 bpos = load_f3(p.scene.body_xpos, bidx);
        m33 bmat = load_m33(p.scene.body_xmat, bidx);
        float fx = bmat.m00;
        float fy = bmat.m10;
        float fn = sqrtf(fmaf(fx, fx, fy * fy));
        float cy = 1.0f, sy = 0.0f;
        if (fn > 1.0e-6f) {
            float inv = 1.0f / fn;
            cy = fx * inv;
            sy = fy * inv;
        }
        m33 yaw_mat;
        yaw_mat.m00 = cy;  yaw_mat.m01 = -sy; yaw_mat.m02 = 0.0f;
        yaw_mat.m10 = sy;  yaw_mat.m11 =  cy; yaw_mat.m12 = 0.0f;
        yaw_mat.m20 = 0.0f; yaw_mat.m21 = 0.0f; yaw_mat.m22 = 1.0f;
        base_pos = f3_add(bpos, mat_mul_vec(yaw_mat, p.mount_pos));
        base_rot = mat_mul_mat(yaw_mat, p.mount_rot);
    }

    f3 l_ori = load_f3(p.local_origins, (size_t)rayid);
    f3 l_dir = load_f3(p.local_dirs, (size_t)rayid);
    f3 ray_origin = f3_add(base_pos, mat_mul_vec(base_rot, l_ori));
    f3 ray_dir = f3_normalize_exact(mat_mul_vec(base_rot, l_dir));

    size_t out_idx = (size_t)worldid * (size_t)p.num_rays + (size_t)rayid;

    float hit_dist = -1.0f;
    int hit_gid = -1;
    f3 hit_normal = make_f3(0.0f, 0.0f, 0.0f);

    trace_scene_bvh<KERNEL_KIND>(
        p.scene, worldid, ray_origin, ray_dir,
        smem_stack, tid, out_idx,
        hit_dist, hit_gid, hit_normal
    );

    if (hit_gid >= 0) {
        f3 hp = f3_fma(ray_dir, hit_dist, ray_origin);
        p.ranges_out[out_idx] = hit_dist;
        p.hit_points_out[out_idx * 3 + 0] = hp.x;
        p.hit_points_out[out_idx * 3 + 1] = hp.y;
        p.hit_points_out[out_idx * 3 + 2] = hp.z;
        p.normals_out[out_idx * 3 + 0] = hit_normal.x;
        p.normals_out[out_idx * 3 + 1] = hit_normal.y;
        p.normals_out[out_idx * 3 + 2] = hit_normal.z;
        p.geomids_out[out_idx] = hit_gid;
    } else {
        f3 hp = f3_fma(ray_dir, p.scene.max_dist, ray_origin);
        p.ranges_out[out_idx] = p.miss_range;
        p.hit_points_out[out_idx * 3 + 0] = hp.x;
        p.hit_points_out[out_idx * 3 + 1] = hp.y;
        p.hit_points_out[out_idx * 3 + 2] = hp.z;
        p.normals_out[out_idx * 3 + 0] = 0.0f;
        p.normals_out[out_idx * 3 + 1] = 0.0f;
        p.normals_out[out_idx * 3 + 2] = 0.0f;
        p.geomids_out[out_idx] = -1;
    }
}

// ---------------------------------------------------------------------------
// Host-Side Packed Mesh BVH2 Builder (DFS Preorder, Runs Once at Init)
// ---------------------------------------------------------------------------

struct AABBHost {
    float lx, ly, lz;
    float hx, hy, hz;
};

static inline uint32_t encode_leaf_ref(uint32_t start, uint32_t count) {
    return BVH2_LEAF_BIT | ((count & BVH2_COUNT_MASK) << BVH2_COUNT_SHIFT) | (start & BVH2_START_MASK);
}

static inline float uint_as_float_host(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline AABBHost tri_aabb_host(const float* pts, const int32_t* indices, int prim_idx) {
    int i0 = indices[prim_idx * 3 + 0];
    int i1 = indices[prim_idx * 3 + 1];
    int i2 = indices[prim_idx * 3 + 2];
    const float* p0 = pts + i0 * 3;
    const float* p1 = pts + i1 * 3;
    const float* p2 = pts + i2 * 3;
    AABBHost b;
    b.lx = std::min(p0[0], std::min(p1[0], p2[0]));
    b.ly = std::min(p0[1], std::min(p1[1], p2[1]));
    b.lz = std::min(p0[2], std::min(p1[2], p2[2]));
    b.hx = std::max(p0[0], std::max(p1[0], p2[0]));
    b.hy = std::max(p0[1], std::max(p1[1], p2[1]));
    b.hz = std::max(p0[2], std::max(p1[2], p2[2]));
    return b;
}

static inline AABBHost union_aabb_host(const AABBHost& a, const AABBHost& b) {
    AABBHost r;
    r.lx = std::min(a.lx, b.lx); r.ly = std::min(a.ly, b.ly); r.lz = std::min(a.lz, b.lz);
    r.hx = std::max(a.hx, b.hx); r.hy = std::max(a.hy, b.hy); r.hz = std::max(a.hz, b.hz);
    return r;
}

static uint32_t emit_leaf_range_host(
    const int32_t* prim_indices,
    const int32_t* tri_indices,
    const float* points,
    int p_start,
    int p_end,
    std::vector<PackedBVH2Node>& out_nodes,
    std::vector<PackedTri>& out_tris,
    AABBHost& out_aabb,
    int depth,
    int& max_depth_out
) {
    if (depth > max_depth_out) max_depth_out = depth;
    int count = p_end - p_start;
    if (count <= 0) {
        out_aabb = {0, 0, 0, 0, 0, 0};
        return BVH2_EMPTY_REF;
    }
    if (count <= BVH2_MAX_LEAF) {
        uint32_t tri_start = (uint32_t)out_tris.size();
        AABBHost b = tri_aabb_host(points, tri_indices, prim_indices[p_start]);
        for (int pc = p_start; pc < p_end; ++pc) {
            int pidx = prim_indices[pc];
            int i0 = tri_indices[pidx * 3 + 0];
            int i1 = tri_indices[pidx * 3 + 1];
            int i2 = tri_indices[pidx * 3 + 2];
            PackedTri pt;
            float v0x = points[i0 * 3 + 0], v0y = points[i0 * 3 + 1], v0z = points[i0 * 3 + 2];
            float v1x = points[i1 * 3 + 0], v1y = points[i1 * 3 + 1], v1z = points[i1 * 3 + 2];
            float v2x = points[i2 * 3 + 0], v2y = points[i2 * 3 + 1], v2z = points[i2 * 3 + 2];
            pt.v0 = make_float4(v0x, v0y, v0z, 0.0f);
            pt.v1 = make_float4(v1x - v0x, v1y - v0y, v1z - v0z, 0.0f);  // e1 = v1 - v0
            pt.v2 = make_float4(v2x - v0x, v2y - v0y, v2z - v0z, 0.0f);  // e2 = v2 - v0
            out_tris.push_back(pt);
            if (pc > p_start) {
                b = union_aabb_host(b, tri_aabb_host(points, tri_indices, pidx));
            }
        }
        out_aabb = b;
        return encode_leaf_ref(tri_start, (uint32_t)count);
    }

    // Split large leaf cleanly so every leaf has <= 31 tris
    int mid = p_start + count / 2;
    uint32_t node_idx = (uint32_t)out_nodes.size();
    out_nodes.emplace_back();
    AABBHost b0, b1;
    uint32_t r0 = emit_leaf_range_host(prim_indices, tri_indices, points, p_start, mid, out_nodes, out_tris, b0, depth + 1, max_depth_out);
    uint32_t r1 = emit_leaf_range_host(prim_indices, tri_indices, points, mid, p_end, out_nodes, out_tris, b1, depth + 1, max_depth_out);
    PackedBVH2Node& nd = out_nodes[node_idx];
    nd.c0_lo = make_float4(b0.lx, b0.ly, b0.lz, uint_as_float_host(r0));
    nd.c0_hi = make_float4(b0.hx, b0.hy, b0.hz, uint_as_float_host(r1));
    nd.c1_lo = make_float4(b1.lx, b1.ly, b1.lz, 0.0f);
    nd.c1_hi = make_float4(b1.hx, b1.hy, b1.hz, 0.0f);
    out_aabb = union_aabb_host(b0, b1);
    return node_idx;
}

static uint32_t convert_wp_bvh_dfs_host(
    const WpBVHPackedNodeHalf* nl,
    const WpBVHPackedNodeHalf* nu,
    const int32_t* prim_indices,
    const int32_t* tri_indices,
    const float* points,
    int wp_node_idx,
    std::vector<PackedBVH2Node>& out_nodes,
    std::vector<PackedTri>& out_tris,
    AABBHost& out_aabb,
    int depth,
    int& max_depth_out
) {
    if (depth > max_depth_out) max_depth_out = depth;
    const WpBVHPackedNodeHalf& lo = nl[wp_node_idx];
    const WpBVHPackedNodeHalf& hi = nu[wp_node_idx];
    bool is_leaf = (lo.i_b >> 31) != 0u;
    int left_i  = (int)(lo.i_b & 0x7FFFFFFFu);
    int right_i = (int)(hi.i_b & 0x7FFFFFFFu);

    if (is_leaf) {
        uint32_t ref = emit_leaf_range_host(
            prim_indices, tri_indices, points, left_i, right_i,
            out_nodes, out_tris, out_aabb, depth, max_depth_out
        );
        // Preserve Warp's exact leaf AABB (already tight around triangles)
        out_aabb.lx = std::min(out_aabb.lx, lo.x);
        out_aabb.ly = std::min(out_aabb.ly, lo.y);
        out_aabb.lz = std::min(out_aabb.lz, lo.z);
        out_aabb.hx = std::max(out_aabb.hx, hi.x);
        out_aabb.hy = std::max(out_aabb.hy, hi.y);
        out_aabb.hz = std::max(out_aabb.hz, hi.z);
        return ref;
    }

    uint32_t node_idx = (uint32_t)out_nodes.size();
    out_nodes.emplace_back();

    AABBHost b0, b1;
    uint32_t r0 = convert_wp_bvh_dfs_host(nl, nu, prim_indices, tri_indices, points, left_i, out_nodes, out_tris, b0, depth + 1, max_depth_out);
    uint32_t r1 = convert_wp_bvh_dfs_host(nl, nu, prim_indices, tri_indices, points, right_i, out_nodes, out_tris, b1, depth + 1, max_depth_out);

    PackedBVH2Node& nd = out_nodes[node_idx];
    nd.c0_lo = make_float4(b0.lx, b0.ly, b0.lz, uint_as_float_host(r0));
    nd.c0_hi = make_float4(b0.hx, b0.hy, b0.hz, uint_as_float_host(r1));
    nd.c1_lo = make_float4(b1.lx, b1.ly, b1.lz, 0.0f);
    nd.c1_hi = make_float4(b1.hx, b1.hy, b1.hz, 0.0f);
    out_aabb = union_aabb_host(b0, b1);
    return node_idx;
}

static bool pack_one_wp_mesh_host(
    uint64_t mesh_id,
    uint64_t expected_pts_ptr,
    uint64_t expected_idx_ptr,
    int32_t expected_ntris,
    std::vector<PackedBVH2Node>& out_nodes,
    std::vector<PackedTri>& out_tris,
    uint32_t& out_root,
    int& max_depth_out
) {
    if (mesh_id == 0u || expected_ntris <= 0) {
        out_root = BVH2_EMPTY_REF;
        return true;
    }
    WpMesh mh;
    if (musaMemcpy(&mh, (const void*)mesh_id, sizeof(WpMesh), musaMemcpyDeviceToHost) != musaSuccess) {
        return false;
    }
    // Strict ABI self-verification against Warp pointers!
    if (mh.points.data != expected_pts_ptr || mh.indices.data != expected_idx_ptr || mh.num_tris != expected_ntris) {
        return false;
    }
    int node_count = (mh.bvh.num_nodes > 0) ? mh.bvh.num_nodes : mh.bvh.max_nodes;
    if (node_count <= 0 || mh.bvh.root == nullptr || mh.bvh.num_items <= 0) {
        // Non-empty mesh with unreadable/uninitialized BVH descriptor -> fall back cleanly.
        return false;
    }

    int root_idx = 0;
    if (musaMemcpy(&root_idx, mh.bvh.root, sizeof(int), musaMemcpyDeviceToHost) != musaSuccess) {
        return false;
    }
    if (root_idx < 0 || root_idx >= node_count) {
        return false;
    }

    std::vector<WpBVHPackedNodeHalf> nl((size_t)node_count);
    std::vector<WpBVHPackedNodeHalf> nu((size_t)node_count);
    std::vector<int32_t> prim_indices(mh.bvh.num_items);
    std::vector<int32_t> tri_indices((size_t)mh.num_tris * 3);
    std::vector<float> points((size_t)mh.num_points * 3);

    if (musaMemcpy(nl.data(), mh.bvh.node_lowers, nl.size() * sizeof(WpBVHPackedNodeHalf), musaMemcpyDeviceToHost) != musaSuccess) return false;
    if (musaMemcpy(nu.data(), mh.bvh.node_uppers, nu.size() * sizeof(WpBVHPackedNodeHalf), musaMemcpyDeviceToHost) != musaSuccess) return false;
    if (musaMemcpy(prim_indices.data(), mh.bvh.primitive_indices, prim_indices.size() * sizeof(int32_t), musaMemcpyDeviceToHost) != musaSuccess) return false;
    if (musaMemcpy(tri_indices.data(), (const void*)mh.indices.data, tri_indices.size() * sizeof(int32_t), musaMemcpyDeviceToHost) != musaSuccess) return false;
    if (musaMemcpy(points.data(), (const void*)mh.points.data, points.size() * sizeof(float), musaMemcpyDeviceToHost) != musaSuccess) return false;

    AABBHost root_aabb;
    out_root = convert_wp_bvh_dfs_host(
        nl.data(), nu.data(), prim_indices.data(), tri_indices.data(), points.data(),
        root_idx, out_nodes, out_tris, root_aabb, 1, max_depth_out
    );
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// extern "C" C API for Python ctypes integration
// ---------------------------------------------------------------------------

extern "C" {

// Validate and extract raw pointers from a Warp scene wp::BVH handle.
int musa_vision_extract_scene_bvh(
    uint64_t bvh_id,
    uint64_t expected_item_lowers,
    uint64_t expected_item_uppers,
    int32_t  expected_num_items,
    uint64_t* out_node_lowers,
    uint64_t* out_node_uppers,
    uint64_t* out_prim_indices,
    int32_t*  out_max_depth
) {
    if (bvh_id == 0u) return -1;
    WpBVH bh;
    if (musaMemcpy(&bh, (const void*)bvh_id, sizeof(WpBVH), musaMemcpyDeviceToHost) != musaSuccess) {
        return -2;
    }
    if ((uint64_t)bh.item_lowers != expected_item_lowers ||
        (uint64_t)bh.item_uppers != expected_item_uppers ||
        bh.num_items != expected_num_items) {
        return -3;  // ABI mismatch -> caller falls back to Warp
    }
    *out_node_lowers  = (uint64_t)bh.node_lowers;
    *out_node_uppers  = (uint64_t)bh.node_uppers;
    *out_prim_indices = (uint64_t)bh.primitive_indices;
    *out_max_depth    = bh.max_depth;
    return 0;
}

// Build GPU-resident packed BVH2 + leaf-ordered triangle atlas for all meshes & hfields.
void* musa_vision_build_mesh_atlas(
    int32_t nmesh,
    const uint64_t* mesh_ids,
    const uint64_t* mesh_pts_ptrs,
    const uint64_t* mesh_idx_ptrs,
    const int32_t*  mesh_ntris,
    int32_t nhfield,
    const uint64_t* hfield_ids,
    const uint64_t* hfield_pts_ptrs,
    const uint64_t* hfield_idx_ptrs,
    const int32_t*  hfield_ntris,
    int32_t* out_max_depth,
    int32_t* out_total_nodes,
    int32_t* out_total_tris
) {
    std::vector<PackedBVH2Node> h_nodes;
    std::vector<PackedTri> h_tris;
    std::vector<uint32_t> h_mesh_roots((size_t)std::max(nmesh, 1), BVH2_EMPTY_REF);
    std::vector<uint32_t> h_hf_roots((size_t)std::max(nhfield, 1), BVH2_EMPTY_REF);
    int max_depth = 0;

    for (int i = 0; i < nmesh; ++i) {
        if (!pack_one_wp_mesh_host(
                mesh_ids[i], mesh_pts_ptrs[i], mesh_idx_ptrs[i], mesh_ntris[i],
                h_nodes, h_tris, h_mesh_roots[i], max_depth)) {
            return nullptr;
        }
    }
    for (int i = 0; i < nhfield; ++i) {
        if (!pack_one_wp_mesh_host(
                hfield_ids[i], hfield_pts_ptrs[i], hfield_idx_ptrs[i], hfield_ntris[i],
                h_nodes, h_tris, h_hf_roots[i], max_depth)) {
            return nullptr;
        }
    }

    if (h_tris.size() > (size_t)BVH2_START_MASK) {
        return nullptr;  // Exceeds 26-bit triangle index encoding -> fallback
    }

    PackedMeshAtlas* atlas = new PackedMeshAtlas();
    memset(atlas, 0, sizeof(PackedMeshAtlas));
    atlas->num_nodes = (int)h_nodes.size();
    atlas->num_tris  = (int)h_tris.size();
    atlas->nmesh     = nmesh;
    atlas->nhfield   = nhfield;
    atlas->max_depth = max_depth;

    size_t nodes_bytes = std::max<size_t>(h_nodes.size(), 1) * sizeof(PackedBVH2Node);
    size_t tris_bytes  = std::max<size_t>(h_tris.size(), 1) * sizeof(PackedTri);
    size_t mroot_bytes = h_mesh_roots.size() * sizeof(uint32_t);
    size_t hroot_bytes = h_hf_roots.size() * sizeof(uint32_t);

    bool ok = true;
    if (musaMalloc(&atlas->d_nodes, nodes_bytes) != musaSuccess) ok = false;
    if (ok && musaMalloc(&atlas->d_tris, tris_bytes) != musaSuccess) ok = false;
    if (ok && musaMalloc(&atlas->d_mesh_roots, mroot_bytes) != musaSuccess) ok = false;
    if (ok && musaMalloc(&atlas->d_hfield_roots, hroot_bytes) != musaSuccess) ok = false;

    if (ok && !h_nodes.empty()) {
        if (musaMemcpy(atlas->d_nodes, h_nodes.data(), h_nodes.size() * sizeof(PackedBVH2Node), musaMemcpyHostToDevice) != musaSuccess) ok = false;
    }
    if (ok && !h_tris.empty()) {
        if (musaMemcpy(atlas->d_tris, h_tris.data(), h_tris.size() * sizeof(PackedTri), musaMemcpyHostToDevice) != musaSuccess) ok = false;
    }
    if (ok) {
        if (musaMemcpy(atlas->d_mesh_roots, h_mesh_roots.data(), mroot_bytes, musaMemcpyHostToDevice) != musaSuccess) ok = false;
        if (musaMemcpy(atlas->d_hfield_roots, h_hf_roots.data(), hroot_bytes, musaMemcpyHostToDevice) != musaSuccess) ok = false;
    }

    if (!ok) {
        if (atlas->d_nodes) musaFree(atlas->d_nodes);
        if (atlas->d_tris) musaFree(atlas->d_tris);
        if (atlas->d_mesh_roots) musaFree(atlas->d_mesh_roots);
        if (atlas->d_hfield_roots) musaFree(atlas->d_hfield_roots);
        delete atlas;
        return nullptr;
    }

    if (out_max_depth)   *out_max_depth   = max_depth;
    if (out_total_nodes) *out_total_nodes = atlas->num_nodes;
    if (out_total_tris)  *out_total_tris  = atlas->num_tris;
    return (void*)atlas;
}

void musa_vision_destroy_mesh_atlas(void* handle) {
    if (!handle) return;
    PackedMeshAtlas* atlas = reinterpret_cast<PackedMeshAtlas*>(handle);
    if (atlas->d_nodes) musaFree(atlas->d_nodes);
    if (atlas->d_tris) musaFree(atlas->d_tris);
    if (atlas->d_mesh_roots) musaFree(atlas->d_mesh_roots);
    if (atlas->d_hfield_roots) musaFree(atlas->d_hfield_roots);
    delete atlas;
}

// Launch batched camera raycast + shade kernel on the shared MUSA stream (zero sync).
int musa_vision_launch_camera(
    void* stream_ptr,
    void* atlas_handle,
    int has_meshes,
    // Model dimensions
    int ngeom, int nmat, int nbody, int bvh_ngeom,
    int geom_dataid_rows, int geom_matid_rows, int geom_size_rows, int geom_rgba_rows, int mat_rgba_rows,
    // Model & data device pointers
    uint64_t body_weldid, uint64_t geom_type, uint64_t geom_bodyid,
    uint64_t geom_dataid, uint64_t geom_matid, uint64_t geom_group,
    uint64_t geom_size, uint64_t geom_rgba, uint64_t mat_rgba,
    uint64_t geom_xpos, uint64_t geom_xmat, uint64_t body_xpos, uint64_t body_xmat,
    // Scene BVH pointers
    uint64_t scene_node_lowers, uint64_t scene_node_uppers, uint64_t scene_prim_indices,
    uint64_t group_root, uint64_t enabled_geom_ids,
    // Overflow buffer (0 if unused)
    uint64_t overflow_buf, int overflow_cap,
    // Filter & camera config
    uint32_t geomgroup_mask, int flg_static, int bodyexclude, float max_dist,
    int nworld, int width, int height, float half_w, float half_h,
    int track_mode, int body_id,
    const float* local_pos3, const float* local_rot9, const float* target_offset3,
    float miss_depth, int z_depth, int render_rgb, int write_rgbd_chw,
    int checkerboard_ground, float checker_tile_size, const float* light_dir3,
    // Outputs
    uint64_t depth_out, uint64_t normal_out, uint64_t seg_out, uint64_t rgb_out, uint64_t rgbd_chw_out
) {
    CameraRenderParams p;
    memset(&p, 0, sizeof(p));

    p.scene.ngeom = ngeom;
    p.scene.nmat = nmat;
    p.scene.nbody = nbody;
    p.scene.bvh_ngeom = bvh_ngeom;
    p.scene.geom_dataid_rows = geom_dataid_rows;
    p.scene.geom_matid_rows = geom_matid_rows;
    p.scene.geom_size_rows = geom_size_rows;
    p.scene.geom_rgba_rows = geom_rgba_rows;
    p.scene.mat_rgba_rows = mat_rgba_rows;

    p.scene.body_weldid = reinterpret_cast<const int*>(body_weldid);
    p.scene.geom_type   = reinterpret_cast<const int*>(geom_type);
    p.scene.geom_bodyid = reinterpret_cast<const int*>(geom_bodyid);
    p.scene.geom_dataid = reinterpret_cast<const int*>(geom_dataid);
    p.scene.geom_matid  = reinterpret_cast<const int*>(geom_matid);
    p.scene.geom_group  = reinterpret_cast<const int*>(geom_group);
    p.scene.geom_size   = reinterpret_cast<const float*>(geom_size);
    p.scene.geom_rgba   = reinterpret_cast<const float4*>(geom_rgba);
    p.scene.mat_rgba    = reinterpret_cast<const float4*>(mat_rgba);

    p.scene.geom_xpos = reinterpret_cast<const float*>(geom_xpos);
    p.scene.geom_xmat = reinterpret_cast<const float*>(geom_xmat);
    p.scene.body_xpos = reinterpret_cast<const float*>(body_xpos);
    p.scene.body_xmat = reinterpret_cast<const float*>(body_xmat);

    p.scene.scene_node_lowers  = reinterpret_cast<const float4*>(scene_node_lowers);
    p.scene.scene_node_uppers  = reinterpret_cast<const float4*>(scene_node_uppers);
    p.scene.scene_prim_indices = reinterpret_cast<const int*>(scene_prim_indices);
    p.scene.group_root         = reinterpret_cast<const int*>(group_root);
    p.scene.enabled_geom_ids   = reinterpret_cast<const int*>(enabled_geom_ids);

    if (atlas_handle != nullptr) {
        const PackedMeshAtlas* atlas = reinterpret_cast<const PackedMeshAtlas*>(atlas_handle);
        p.scene.packed_nodes = atlas->d_nodes;
        p.scene.packed_tris  = atlas->d_tris;
        p.scene.mesh_roots   = atlas->d_mesh_roots;
        p.scene.hfield_roots = atlas->d_hfield_roots;
        p.scene.nmesh        = atlas->nmesh;
        p.scene.nhfield      = atlas->nhfield;
    }

    p.scene.overflow_buf = reinterpret_cast<uint32_t*>(overflow_buf);
    p.scene.overflow_cap = overflow_cap;
    p.scene.geomgroup_mask = geomgroup_mask;
    p.scene.flg_static = flg_static;
    p.scene.bodyexclude = bodyexclude;
    p.scene.max_dist = max_dist;

    p.nworld = nworld;
    p.width = width;
    p.height = height;
    int tiles_x = (width + 15) / 16;
    int tiles_y = (height + 7) / 8;
    p.tiles_x = tiles_x;
    p.half_w = half_w;
    p.half_h = half_h;
    p.inv_width = 1.0f / (float)width;
    p.inv_height = 1.0f / (float)height;

    p.track_mode = track_mode;
    p.body_id = body_id;
    p.local_pos = {local_pos3[0], local_pos3[1], local_pos3[2]};
    p.local_rot = {
        local_rot9[0], local_rot9[1], local_rot9[2],
        local_rot9[3], local_rot9[4], local_rot9[5],
        local_rot9[6], local_rot9[7], local_rot9[8]
    };
    p.target_offset = {target_offset3[0], target_offset3[1], target_offset3[2]};

    p.miss_depth = miss_depth;
    p.z_depth = z_depth;
    p.render_rgb = render_rgb;
    p.write_rgbd_chw = write_rgbd_chw;
    p.checkerboard_ground = checkerboard_ground;
    p.inv_checker_tile_size = 1.0f / checker_tile_size;
    p.light_dir = {light_dir3[0], light_dir3[1], light_dir3[2]};
    float fx = -light_dir3[0], fy = -light_dir3[1], fz = 0.35f;
    float fn = sqrtf(fx * fx + fy * fy + fz * fz);
    p.fill_dir = {fx / fn, fy / fn, fz / fn};

    p.depth_out    = reinterpret_cast<float*>(depth_out);
    p.normal_out   = reinterpret_cast<float*>(normal_out);
    p.seg_out      = reinterpret_cast<int*>(seg_out);
    p.rgb_out      = reinterpret_cast<float*>(rgb_out);
    p.rgbd_chw_out = reinterpret_cast<float*>(rgbd_chw_out);

    dim3 grid((unsigned int)(tiles_x * tiles_y), (unsigned int)nworld, 1u);
    dim3 block((unsigned int)BLOCK_DIM, 1u, 1u);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);

    if (has_meshes == KERNEL_MESH_PLANE) {
        render_camera_smem_bvh_kernel<KERNEL_MESH_PLANE><<<grid, block, 0, stream>>>(p);
    } else if (has_meshes == KERNEL_FULL_MIXED) {
        render_camera_smem_bvh_kernel<KERNEL_FULL_MIXED><<<grid, block, 0, stream>>>(p);
    } else {
        render_camera_smem_bvh_kernel<KERNEL_PRIM_ONLY><<<grid, block, 0, stream>>>(p);
    }
    musaError_t err = musaGetLastError();
    return (int)err;
}

// Launch batched LiDAR / height-scan kernel on the shared MUSA stream (zero sync).
int musa_vision_launch_lidar(
    void* stream_ptr,
    void* atlas_handle,
    int has_meshes,
    int ngeom, int nmat, int nbody, int bvh_ngeom,
    int geom_dataid_rows, int geom_matid_rows, int geom_size_rows, int geom_rgba_rows, int mat_rgba_rows,
    uint64_t body_weldid, uint64_t geom_type, uint64_t geom_bodyid,
    uint64_t geom_dataid, uint64_t geom_matid, uint64_t geom_group,
    uint64_t geom_size, uint64_t geom_rgba, uint64_t mat_rgba,
    uint64_t geom_xpos, uint64_t geom_xmat, uint64_t body_xpos, uint64_t body_xmat,
    uint64_t scene_node_lowers, uint64_t scene_node_uppers, uint64_t scene_prim_indices,
    uint64_t group_root, uint64_t enabled_geom_ids,
    uint64_t overflow_buf, int overflow_cap,
    uint32_t geomgroup_mask, int flg_static, int bodyexclude, float max_dist,
    int nworld, int num_rays, int align_mode, int body_id,
    const float* mount_pos3, const float* mount_rot9, float miss_range,
    uint64_t local_origins, uint64_t local_dirs,
    uint64_t ranges_out, uint64_t hit_points_out, uint64_t normals_out, uint64_t geomids_out
) {
    LidarScanParams p;
    memset(&p, 0, sizeof(p));

    p.scene.ngeom = ngeom;
    p.scene.nmat = nmat;
    p.scene.nbody = nbody;
    p.scene.bvh_ngeom = bvh_ngeom;
    p.scene.geom_dataid_rows = geom_dataid_rows;
    p.scene.geom_matid_rows = geom_matid_rows;
    p.scene.geom_size_rows = geom_size_rows;
    p.scene.geom_rgba_rows = geom_rgba_rows;
    p.scene.mat_rgba_rows = mat_rgba_rows;

    p.scene.body_weldid = reinterpret_cast<const int*>(body_weldid);
    p.scene.geom_type   = reinterpret_cast<const int*>(geom_type);
    p.scene.geom_bodyid = reinterpret_cast<const int*>(geom_bodyid);
    p.scene.geom_dataid = reinterpret_cast<const int*>(geom_dataid);
    p.scene.geom_matid  = reinterpret_cast<const int*>(geom_matid);
    p.scene.geom_group  = reinterpret_cast<const int*>(geom_group);
    p.scene.geom_size   = reinterpret_cast<const float*>(geom_size);
    p.scene.geom_rgba   = reinterpret_cast<const float4*>(geom_rgba);
    p.scene.mat_rgba    = reinterpret_cast<const float4*>(mat_rgba);

    p.scene.geom_xpos = reinterpret_cast<const float*>(geom_xpos);
    p.scene.geom_xmat = reinterpret_cast<const float*>(geom_xmat);
    p.scene.body_xpos = reinterpret_cast<const float*>(body_xpos);
    p.scene.body_xmat = reinterpret_cast<const float*>(body_xmat);

    p.scene.scene_node_lowers  = reinterpret_cast<const float4*>(scene_node_lowers);
    p.scene.scene_node_uppers  = reinterpret_cast<const float4*>(scene_node_uppers);
    p.scene.scene_prim_indices = reinterpret_cast<const int*>(scene_prim_indices);
    p.scene.group_root         = reinterpret_cast<const int*>(group_root);
    p.scene.enabled_geom_ids   = reinterpret_cast<const int*>(enabled_geom_ids);

    if (atlas_handle != nullptr) {
        const PackedMeshAtlas* atlas = reinterpret_cast<const PackedMeshAtlas*>(atlas_handle);
        p.scene.packed_nodes = atlas->d_nodes;
        p.scene.packed_tris  = atlas->d_tris;
        p.scene.mesh_roots   = atlas->d_mesh_roots;
        p.scene.hfield_roots = atlas->d_hfield_roots;
        p.scene.nmesh        = atlas->nmesh;
        p.scene.nhfield      = atlas->nhfield;
    }

    p.scene.overflow_buf = reinterpret_cast<uint32_t*>(overflow_buf);
    p.scene.overflow_cap = overflow_cap;
    p.scene.geomgroup_mask = geomgroup_mask;
    p.scene.flg_static = flg_static;
    p.scene.bodyexclude = bodyexclude;
    p.scene.max_dist = max_dist;

    p.nworld = nworld;
    p.num_rays = num_rays;
    p.align_mode = align_mode;
    p.body_id = body_id;
    p.mount_pos = {mount_pos3[0], mount_pos3[1], mount_pos3[2]};
    p.mount_rot = {
        mount_rot9[0], mount_rot9[1], mount_rot9[2],
        mount_rot9[3], mount_rot9[4], mount_rot9[5],
        mount_rot9[6], mount_rot9[7], mount_rot9[8]
    };
    p.miss_range = miss_range;
    p.local_origins = reinterpret_cast<const float*>(local_origins);
    p.local_dirs    = reinterpret_cast<const float*>(local_dirs);
    p.ranges_out     = reinterpret_cast<float*>(ranges_out);
    p.hit_points_out = reinterpret_cast<float*>(hit_points_out);
    p.normals_out    = reinterpret_cast<float*>(normals_out);
    p.geomids_out    = reinterpret_cast<int*>(geomids_out);

    dim3 grid((unsigned int)((num_rays + BLOCK_DIM - 1) / BLOCK_DIM), (unsigned int)nworld, 1u);
    dim3 block((unsigned int)BLOCK_DIM, 1u, 1u);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);

    if (has_meshes == KERNEL_MESH_PLANE) {
        lidar_scan_smem_bvh_kernel<KERNEL_MESH_PLANE><<<grid, block, 0, stream>>>(p);
    } else if (has_meshes == KERNEL_FULL_MIXED) {
        lidar_scan_smem_bvh_kernel<KERNEL_FULL_MIXED><<<grid, block, 0, stream>>>(p);
    } else {
        lidar_scan_smem_bvh_kernel<KERNEL_PRIM_ONLY><<<grid, block, 0, stream>>>(p);
    }
    musaError_t err = musaGetLastError();
    return (int)err;
}

// Query hardware kernel resource usage and occupancy on MTT S5000 (mp_31).
int musa_vision_query_kernel_stats(
    int kernel_id,  // 0=cam_mesh_plane, 1=cam_prim, 2=cam_mixed, 3=lidar_mesh_plane, 4=lidar_prim, 5=lidar_mixed
    int* out_regs,
    int* out_local_bytes,
    int* out_shared_bytes,
    int* out_max_blocks_per_sm,
    int* out_max_threads_per_sm
) {
    const void* fn = nullptr;
    switch (kernel_id) {
        case 0: fn = (const void*)render_camera_smem_bvh_kernel<KERNEL_MESH_PLANE>; break;
        case 1: fn = (const void*)render_camera_smem_bvh_kernel<KERNEL_PRIM_ONLY>; break;
        case 2: fn = (const void*)render_camera_smem_bvh_kernel<KERNEL_FULL_MIXED>; break;
        case 3: fn = (const void*)lidar_scan_smem_bvh_kernel<KERNEL_MESH_PLANE>; break;
        case 4: fn = (const void*)lidar_scan_smem_bvh_kernel<KERNEL_PRIM_ONLY>; break;
        case 5: fn = (const void*)lidar_scan_smem_bvh_kernel<KERNEL_FULL_MIXED>; break;
        default: return -1;
    }
    musaFuncAttributes attr;
    musaError_t err = musaFuncGetAttributes(&attr, fn);
    if (err != musaSuccess) return (int)err;

    int active_blocks = 0;
    musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&active_blocks, fn, BLOCK_DIM, 0, musaOccupancyDefault);
    int max_threads_sm = 0;
    musaDeviceGetAttribute(&max_threads_sm, musaDevAttrMaxThreadsPerMultiProcessor, 0);

    if (out_regs) *out_regs = attr.numRegs;
    if (out_local_bytes) *out_local_bytes = (int)attr.localSizeBytes;
    if (out_shared_bytes) *out_shared_bytes = (int)attr.sharedSizeBytes;
    if (out_max_blocks_per_sm) *out_max_blocks_per_sm = active_blocks;
    if (out_max_threads_per_sm) *out_max_threads_per_sm = max_threads_sm;
    return 0;
}

}  // extern "C"
