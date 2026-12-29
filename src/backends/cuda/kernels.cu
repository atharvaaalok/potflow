// CUDA kernels: the shared kernel headers on NVIDIA GPUs. Compiled to PTX at build time and
// embedded in the library; the driver compiles the PTX for the GPU at hand when it is first loaded
// and caches the result.
//
// The structure follows the Metal kernels: one thread per target point and split of the source
// panels, tiles of source panels staged through shared memory so that all threads of a block read
// each one from there (a broadcast), and float partial sums per tile. Tiles are added in double:
// one double add per 256 interactions costs little even where double precision is slow.
//
// Thin sheets' targets (Neumann rows) take each kernel's derivative along their scaled normal q
// instead of its value. The operator kernels come in two versions: without that code, for meshes
// without sheets, and with it (the _sheets entry points).
#include "kernels/expansion.hpp"
#include "kernels/fastmath.hpp"
#include "kernels/panel.hpp"

using pf::make_v3;
using pf::V3;

// Layouts shared with the host (src/backends/panel_data.hpp, cuda_backend.cpp).
struct PanelRecord {
    float c[3];
    float far2;
    float o0[3], o1[3], o2[3];  // vertices relative to c
    float area[3];
};

struct StripRecord {
    float a[3], a_lo[3], l[3], l_lo[3], inv_l2;
};

struct Params {
    unsigned n;            // source panels
    unsigned npad;         // targets (padded)
    unsigned strips;       // wake strips
    unsigned m;            // field points (velocity)
    float dir[3];          // wake direction
    unsigned first;        // the launch's first target (operators)
    const float4* tlo;     // the targets' rounding errors (npad)
    unsigned rows;         // the launch's targets (operators: their splits' slots' stride)
};

// The treecode's clusters and interaction lists (src/backends/treecode.hpp).
struct TreeArgs {
    const float4* centre;  // per cluster: centre, radius
    const unsigned* far_offset;
    const unsigned* far;
    const unsigned* near_offset;
    const unsigned* near;    // panel ranges (begin, end)
    const float* moments;    // (vector, cluster, term)
    unsigned nodes;
    // The wake strips' clusters, in the frame whose rows u1, u2, e frame holds, and for the groups
    // their lists as one array: far offsets (groups + 1), near offsets (groups + 1), then the
    // lists, the offsets counting from its start.
    const float4* strip_centre;
    const unsigned* strip_lists;
    const float* strip_moments;  // (vector, cluster, term)
    unsigned strip_nodes, groups;
    float frame[9];
};

namespace {

constexpr unsigned kGroup = 256;  // threads per block, and panels per tile
constexpr float kTwoPi = 6.283185307179586f;

__device__ __forceinline__ V3<float> v3(const float* p) { return make_v3(p[0], p[1], p[2]); }

// Panels [jb, je) of split p of P.
__device__ __forceinline__ void split_range(unsigned n, unsigned p, unsigned P, unsigned& jb,
                                            unsigned& je) {
    const unsigned chunk = (n + P - 1) / P;
    jb = min(n, p * chunk);
    je = min(n, jb + chunk);
}

// Target i's sums acc (K vectors) from this block's split (grid y), into the split's slots:
// pf_finish adds a target's splits' sums in split order, so that results repeat bit for bit.
template <unsigned K>
__device__ __forceinline__ void store_split(double* __restrict__ slots, const double (&acc)[K],
                                            const Params& prm, unsigned i) {
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        slots[(static_cast<size_t>(blockIdx.y) * K + c) * prm.rows + (i - prm.first)] = acc[c];
    }
}

// 1 / sqrt(x) for the point forms, whose own error is O((size / distance)^2): the hardware
// approximation, without the denormal handling rsqrtf adds (x is a squared distance beyond the
// near field, never tiny).
__device__ __forceinline__ float rsqrt_far(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// A target: its point (x + xl, ..., two floats each) and, for a thin sheet's (a Neumann row), its
// scaled normal q and the factor on panels' far2 within which it takes their exact kernels
// (src/backends/panel_data.hpp).
struct Target {
    float x, y, z;
    float xl, yl, zl;
    V3<float> q;
    bool neumann;
    float far_scale;
};


template <bool Sheets>
__device__ __forceinline__ Target target(const float* __restrict__ tx,
                                         const float* __restrict__ ty,
                                         const float* __restrict__ tz, const Params& prm,
                                         const float4* __restrict__ qn, unsigned i) {
    const float4 lo = prm.tlo[i];
    Target t{tx[i], ty[i], tz[i], lo.x, lo.y, lo.z, make_v3(0.0f, 0.0f, 0.0f), false, 1.0f};
    if constexpr (Sheets) {
        const float4 q = qn[i];
        t.q = make_v3(q.x, q.y, q.z);
        t.neumann = q.x != 0.0f || q.y != 0.0f || q.z != 0.0f;
        t.far_scale = t.neumann ? q.w : 1.0f;  // kSheetFar2 at thin sheets' targets
    }
    return t;
}

// Panel p's vertices relative to target t: from t's offset from the panel's reference point, so
// that float keeps its relative precision at the panel's scale wherever the panel is.
struct Corners {
    V3<float> d0, d1, d2;
};

__device__ __forceinline__ Corners corners(const PanelRecord& p, float x, float y, float z,
                                           float xl, float yl, float zl) {
    const V3<float> dd = make_v3((x - p.c[0]) + xl, (y - p.c[1]) + yl, (z - p.c[2]) + zl);
    return {v3(p.o0) - dd, v3(p.o1) - dd, v3(p.o2) - dd};
}

__device__ __forceinline__ Corners corners(const PanelRecord& p, const Target& t) {
    return corners(p, t.x, t.y, t.z, t.xl, t.yl, t.zl);
}

// The exact kernels, for the few pairs in the near field. Kept out of line so that the far-field
// loop stays small and needs no registers for them; the target comes by value, in registers.
//
// The doublet's has no precise path (pf::solid_angle_r): in place, its doubles took registers
// from every thread of the operator's kernels and made them 20% slower, for fewer than 0.1 pairs
// per target on a wing. The host corrects those pairs instead (pf_finish). near_doublet is one
// function for every kernel, so pf_pair_omega gives each pair the float value the operator uses,
// and the correction cancels it exactly.
__device__ __noinline__ float near_doublet(const PanelRecord* __restrict__ panels, unsigned j,
                                           unsigned i, float x, float y, float z, float xl,
                                           float yl, float zl) {
    if (j == i) {
        return -kTwoPi;
    }
    const PanelRecord& p = panels[j];
    const Corners k = corners(p, x, y, z, xl, yl, zl);
    return pf::solid_angle_r(k.d0, k.d1, k.d2, sqrtf(pf::dot(k.d0, k.d0)),
                             sqrtf(pf::dot(k.d1, k.d1)), sqrtf(pf::dot(k.d2, k.d2)), v3(p.area));
}

__device__ __noinline__ float near_source(const PanelRecord* __restrict__ panels, unsigned j,
                                          float x, float y, float z, float xl, float yl,
                                          float zl) {
    const PanelRecord& p = panels[j];
    const V3<float> area = v3(p.area);
    const V3<float> normal = area * (1.0f / sqrtf(pf::dot(area, area)));
    const Corners k = corners(p, x, y, z, xl, yl, zl);
    return pf::source_doublet_d(k.d0, k.d1, k.d2, normal, area).source;
}

// The exact kernels' derivatives along q. A panel's own vortex ring has a finite velocity at its
// centroid, so the doublet needs no special case.
__device__ __noinline__ float near_doublet_q(const PanelRecord* __restrict__ panels, unsigned j,
                                             const Target& t) {
    const Corners k = corners(panels[j], t);
    return pf::dot(t.q, pf::solid_angle_grad_d(k.d0, k.d1, k.d2));
}

// A target's own source takes its limit from inside, 2 pi q.n: in float its centroid lies on
// either side of the panel.
__device__ __noinline__ float near_source_q(const PanelRecord* __restrict__ panels, unsigned j,
                                            unsigned i, const Target& t) {
    const PanelRecord& p = panels[j];
    const V3<float> area = v3(p.area);
    const V3<float> normal = area * (1.0f / sqrtf(pf::dot(area, area)));
    if (j == i) {
        return kTwoPi * pf::dot(t.q, normal);
    }
    const Corners k = corners(p, t);
    return pf::dot(t.q, pf::source_doublet_d(k.d0, k.d1, k.d2, normal, area).source_grad);
}

// The point dipole (area vector a) at r = target - centroid, or at a Neumann target its
// derivative along q.
template <bool Sheets>
__device__ __forceinline__ float dipole(const Target& t, float ax, float ay, float az, float rx,
                                        float ry, float rz, float inv) {
    const float inv3 = inv * inv * inv;
    const float ar = fmaf(ax, rx, fmaf(ay, ry, az * rz));
    if constexpr (Sheets) {
        if (t.neumann) {
            const float qa = fmaf(t.q.x, ax, fmaf(t.q.y, ay, t.q.z * az));
            const float qr = fmaf(t.q.x, rx, fmaf(t.q.y, ry, t.q.z * rz));
            return (qa - 3.0f * ar * qr * (inv * inv)) * inv3;
        }
    }
    return ar * inv3;
}

// The point source of area a likewise.
template <bool Sheets>
__device__ __forceinline__ float point_source(const Target& t, float a, float rx, float ry,
                                              float rz, float inv) {
    if constexpr (Sheets) {
        if (t.neumann) {
            const float qr = fmaf(t.q.x, rx, fmaf(t.q.y, ry, t.q.z * rz));
            return -a * qr * (inv * inv * inv);
        }
    }
    return a * inv;
}

// The exact kernels at a target.
template <bool Sheets>
__device__ __forceinline__ float near_doublet_at(const PanelRecord* __restrict__ panels,
                                                 unsigned j, unsigned i, const Target& t) {
    if constexpr (Sheets) {
        if (t.neumann) {
            return near_doublet_q(panels, j, t);
        }
    }
    return near_doublet(panels, j, i, t.x, t.y, t.z, t.xl, t.yl, t.zl);
}

template <bool Sheets>
__device__ __forceinline__ float near_source_at(const PanelRecord* __restrict__ panels,
                                                unsigned j, unsigned i, const Target& t) {
    if constexpr (Sheets) {
        if (t.neumann) {
            return near_source_q(panels, j, i, t);
        }
    }
    return near_source(panels, j, t.x, t.y, t.z, t.xl, t.yl, t.zl);
}

// A wake strip's kernel at a target.
template <bool Sheets>
__device__ __forceinline__ float strip_at(const Target& t, const StripRecord& s, V3<float> e) {
    const V3<float> l = v3(s.l);
    if constexpr (Sheets) {
        if (t.neumann) {
            const V3<float> da = make_v3((s.a[0] - t.x) + (s.a_lo[0] - t.xl),
                                         (s.a[1] - t.y) + (s.a_lo[1] - t.yl),
                                         (s.a[2] - t.z) + (s.a_lo[2] - t.zl));
            return pf::dot(t.q, pf::solid_angle_strip_grad_r(da, l, e));
        }
    }
    return pf::solid_angle_strip_r(v3(s.a), v3(s.a_lo), l, v3(s.l_lo), s.inv_l2,
                                   make_v3(t.x, t.y, t.z), make_v3(t.xl, t.yl, t.zl), e);
}

// The treecode's expansion coefficients at r from a cluster centre: for the potential, or at a
// Neumann target for its derivative along q.
template <bool Sheets>
__device__ __forceinline__ pf::Taylor<float> expansion(const Target& t, float rx, float ry,
                                                       float rz) {
    const V3<float> r = make_v3(rx, ry, rz);
    const float inv_r = rsqrtf(fmaf(rx, rx, fmaf(ry, ry, rz * rz)));
    if constexpr (Sheets) {
        if (t.neumann) {
            return pf::taylor_derivative(r, inv_r, t.q);
        }
    }
    return pf::taylor(r, inv_r);
}

// Runs body(q) for the q < cnt panels of a tile; full tiles have a fixed trip count and unroll.
template <class Body>
__device__ __forceinline__ void for_tile(unsigned cnt, Body&& body) {
    if (cnt == kGroup) {
#pragma unroll 8
        for (unsigned q = 0; q < kGroup; ++q) {
            body(q);
        }
    } else {
        for (unsigned q = 0; q < cnt; ++q) {
            body(q);
        }
    }
}

// The sums over source panels [jb, je) of a kernel times K strengths, for one target per thread:
// tiles of panels are staged in shared memory as (centroid, far2), (w, strength 0) and the other
// strengths, and each pair evaluates far(r2, r, w) or, in the near field (r2 at most far2 times
// far_scale), near(j).
template <unsigned K, class Stage, class Far, class Near>
__device__ __forceinline__ void tile_sums(unsigned jb, unsigned je, unsigned n,
                                          const PanelRecord* __restrict__ panels,
                                          const float* __restrict__ s, float x, float y, float z,
                                          float far_scale, double* acc, Stage&& stage, Far&& far,
                                          Near&& near) {
    __shared__ float4 tile_c[kGroup];                     // centroid, far2
    __shared__ float4 tile_w[kGroup];                     // per-panel vector (stage), strength 0
    constexpr unsigned kQuads = K > 1 ? (K + 2) / 4 : 1;  // strengths 1..K-1, four at a time
    __shared__ float4 tile_s[kQuads][kGroup];
    const unsigned lid = threadIdx.x;
    for (unsigned j0 = jb; j0 < je; j0 += kGroup) {
        const unsigned cnt = min(kGroup, je - j0);
        if (lid < cnt) {
            const PanelRecord& q = panels[j0 + lid];
            tile_c[lid] = make_float4(q.c[0], q.c[1], q.c[2], q.far2);
            const float3 w = stage(q);
            tile_w[lid] = make_float4(w.x, w.y, w.z, s[j0 + lid]);
#pragma unroll
            for (unsigned g = 0; g < kQuads && 4 * g + 1 < K; ++g) {
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (unsigned u = 0; u < 4; ++u) {
                    if (4 * g + 1 + u < K) {
                        v[u] = s[(4 * g + 1 + u) * n + j0 + lid];
                    }
                }
                tile_s[g][lid] = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
        __syncthreads();
        float part[K];
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        for_tile(cnt, [&](unsigned q) {
            const float4 cf = tile_c[q];
            const float4 w = tile_w[q];
            const float rx = x - cf.x, ry = y - cf.y, rz = z - cf.z;
            const float r2 = fmaf(rx, rx, fmaf(ry, ry, rz * rz));
            float k = far(r2, rx, ry, rz, w);
            // The vote keeps the common, all-far case free of divergence bookkeeping.
            const bool is_near = r2 <= cf.w * far_scale;
            if (__any_sync(0xffffffffu, is_near)) {
                if (is_near) {
                    k = near(j0 + q);
                }
            }
            part[0] = fmaf(k, w.w, part[0]);
#pragma unroll
            for (unsigned g = 0; g < kQuads && 4 * g + 1 < K; ++g) {
                const float4 sq = tile_s[g][q];
                const float v[4] = {sq.x, sq.y, sq.z, sq.w};
#pragma unroll
                for (unsigned u = 0; u < 4; ++u) {
                    if (4 * g + 1 + u < K) {
                        part[4 * g + 1 + u] = fmaf(k, v[u], part[4 * g + 1 + u]);
                    }
                }
            }
        });
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            acc[c] += part[c];
        }
        __syncthreads();
    }
}

// The wake strips' terms for K vectors of strengths sw (K x strips), added into acc.
template <unsigned K, bool Sheets>
__device__ __forceinline__ void strip_sums(const Target& t, const StripRecord* __restrict__ strips,
                                           const float* __restrict__ sw, const Params& prm,
                                           double* acc) {
    const V3<float> e = v3(prm.dir);
    float part[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        part[c] = 0.0f;
    }
    for (unsigned w = 0; w < prm.strips; ++w) {
        const float om = strip_at<Sheets>(t, strips[w], e);
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            part[c] = fmaf(om, sw[c * prm.strips + w], part[c]);
        }
    }
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] += part[c];
    }
}

// v in the strips' frame (rows f), where the wake streams along z.
__device__ __forceinline__ V3<float> to_frame(const float* f, float x, float y, float z) {
    return make_v3(fmaf(f[0], x, fmaf(f[1], y, f[2] * z)), fmaf(f[3], x, fmaf(f[4], y, f[5] * z)),
                   fmaf(f[6], x, fmaf(f[7], y, f[8] * z)));
}

// Group g's wake strips by the treecode, added into acc: its strip clusters' expansions, values or
// at Neumann rows derivatives along q, and its near strips directly.
template <unsigned K, bool Sheets>
__device__ __forceinline__ void strip_tree_sums(const Target& t,
                                                const StripRecord* __restrict__ strips,
                                                const float* __restrict__ sw, const Params& prm,
                                                const TreeArgs& ta, unsigned g, double* acc) {
    const unsigned* __restrict__ sl = ta.strip_lists;
    float part[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        part[c] = 0.0f;
    }
    const V3<float> q = to_frame(ta.frame, t.q.x, t.q.y, t.q.z);
    for (unsigned k = sl[g]; k < sl[g + 1]; ++k) {
        const unsigned a = sl[k];
        const float4 cc = __ldg(&ta.strip_centre[a]);
        const float rx = t.x - cc.x, ry = t.y - cc.y, rz = t.z - cc.z;
        const V3<float> r = to_frame(ta.frame, rx, ry, rz);
        const float inv_r = rsqrtf(fmaf(rx, rx, fmaf(ry, ry, rz * rz)));
        pf::Taylor<float> ak;
        if (Sheets && t.neumann) {
            ak = pf::strip_taylor_derivative(r, inv_r, q);
        } else {
            ak = pf::strip_taylor(r, inv_r);
        }
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            const float* m = ta.strip_moments + (c * ta.strip_nodes + a) * pf::kExpansionTerms;
            float v = 0.0f;
#pragma unroll
            for (unsigned i = 1; i < pf::kExpansionTerms; ++i) {  // no monopole moment
                v = fmaf(ak.a[i], __ldg(&m[i]), v);
            }
            part[c] += v;
        }
    }
    const V3<float> e = v3(prm.dir);
    for (unsigned k = sl[ta.groups + 1 + g]; k < sl[ta.groups + 2 + g]; k += 2) {
        for (unsigned w = sl[k]; w < sl[k + 1]; ++w) {
            const float om = strip_at<Sheets>(t, strips[w], e);
#pragma unroll
            for (unsigned c = 0; c < K; ++c) {
                part[c] = fmaf(om, __ldg(&sw[c * prm.strips + w]), part[c]);
            }
        }
    }
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] += part[c];
    }
}

// Split p's (grid y) share of A mu for K vectors s (K x n, float), into its slots of y
// (store_split), which pf_finish adds.
template <unsigned K, bool Sheets>
__device__ __forceinline__ void
apply(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
      const float* __restrict__ ty, const float* __restrict__ tz, const float* __restrict__ s,
      const StripRecord* __restrict__ strips, const float* __restrict__ sw, double* __restrict__ y,
      const Params& prm, const float4* __restrict__ qn) {
    const unsigned i = prm.first + blockIdx.x * kGroup + threadIdx.x, p = blockIdx.y;
    const Target t = target<Sheets>(tx, ty, tz, prm, qn, i);
    unsigned jb, je;
    split_range(prm.n, p, gridDim.y, jb, je);
    double acc[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    tile_sums<K>(
        jb, je, prm.n, panels, s, t.x, t.y, t.z, t.far_scale, acc,
        [](const PanelRecord& q) { return make_float3(q.area[0], q.area[1], q.area[2]); },
        [&](float r2, float rx, float ry, float rz, float4 a) {
            return dipole<Sheets>(t, a.x, a.y, a.z, rx, ry, rz, rsqrt_far(r2));
        },
        [&](unsigned j) { return near_doublet_at<Sheets>(panels, j, i, t); });
    if (p == 0 && prm.strips > 0) {
        strip_sums<K, Sheets>(t, strips, sw, prm, acc);
    }
    store_split<K>(y, acc, prm, i);
}

// Split p's share of S sigma for K vectors (K x n, float), into its slots of b, as apply's.
template <unsigned K, bool Sheets>
__device__ __forceinline__ void
source(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
       const float* __restrict__ ty, const float* __restrict__ tz, const float* __restrict__ sigma,
       double* __restrict__ b, const Params& prm, const float4* __restrict__ qn) {
    const unsigned i = prm.first + blockIdx.x * kGroup + threadIdx.x, p = blockIdx.y;
    const Target t = target<Sheets>(tx, ty, tz, prm, qn, i);
    unsigned jb, je;
    split_range(prm.n, p, gridDim.y, jb, je);
    double acc[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    tile_sums<K>(
        jb, je, prm.n, panels, sigma, t.x, t.y, t.z, t.far_scale, acc,
        [](const PanelRecord& q) {
            const float a =
                sqrtf(q.area[0] * q.area[0] + q.area[1] * q.area[1] + q.area[2] * q.area[2]);
            return make_float3(a, 0.0f, 0.0f);
        },
        [&](float r2, float rx, float ry, float rz, float4 a) {
            return point_source<Sheets>(t, a.x, rx, ry, rz, rsqrt_far(r2));
        },
        [&](unsigned j) { return near_source_at<Sheets>(panels, j, i, t); });
    store_split<K>(b, acc, prm, i);
}

// ---- Treecode (see src/backends/treecode.hpp).
//
// One thread per target; the 32 targets of a warp form one group of the treecode and share its
// interaction lists, so every lane walks the same clusters and panels in step: the loads broadcast
// and the loops do not diverge.
constexpr unsigned kTreeGroup = 32;

// The sums for K vectors s (K x n), added into acc: split p of P (grid y) of group g's far clusters
// by their expansions (moments: vector, cluster, term), and of its near panels by
// far(j, r2, rx, ry, rz) or, in the near field, near(j). Splits keep the GPU full when there are
// few groups.
template <unsigned K, bool Sheets, class Far, class Near>
__device__ __forceinline__ void tree_sums(const TreeArgs& ta,
                                          const PanelRecord* __restrict__ panels,
                                          const float* __restrict__ s, unsigned n, const Target& t,
                                          unsigned g, double* acc, Far&& far, Near&& near) {
    const float x = t.x, y = t.y, z = t.z;
    const unsigned p = blockIdx.y, P = gridDim.y;
    float part[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        part[c] = 0.0f;
    }
    unsigned count = 0;
    auto flush = [&] {
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            acc[c] += part[c];
            part[c] = 0.0f;
        }
        count = 0;
    };
    unsigned fb, fe;
    split_range(ta.far_offset[g + 1] - ta.far_offset[g], p, P, fb, fe);
    for (unsigned f = ta.far_offset[g] + fb; f < ta.far_offset[g] + fe; ++f) {
        const unsigned a = ta.far[f];
        const float4 cc = __ldg(&ta.centre[a]);
        const pf::Taylor<float> ak = expansion<Sheets>(t, x - cc.x, y - cc.y, z - cc.z);
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            const float* m = ta.moments + (c * ta.nodes + a) * pf::kExpansionTerms;
            float v = 0.0f;
#pragma unroll
            for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
                v = fmaf(ak.a[i], __ldg(&m[i]), v);
            }
            part[c] += v;
        }
        if (++count == kGroup) {
            flush();
        }
    }
    flush();
    // This split's share of the near panels, counted along the group's ranges.
    unsigned total = 0;
    for (unsigned q = ta.near_offset[g]; q < ta.near_offset[g + 1]; q += 2) {
        total += ta.near[q + 1] - ta.near[q];
    }
    unsigned wb, we, seen = 0;
    split_range(total, p, P, wb, we);
    for (unsigned q = ta.near_offset[g]; q < ta.near_offset[g + 1] && seen < we; q += 2) {
        const unsigned len = ta.near[q + 1] - ta.near[q];
        const unsigned jb = ta.near[q] + (wb > seen ? min(len, wb - seen) : 0u);
        const unsigned je = ta.near[q] + min(len, we - seen);
        seen += len;
        for (unsigned j = jb; j < je; ++j) {
            const PanelRecord& p = panels[j];
            const float rx = x - p.c[0], ry = y - p.c[1], rz = z - p.c[2];
            const float r2 = fmaf(rx, rx, fmaf(ry, ry, rz * rz));
            float k = far(j, r2, rx, ry, rz);
            const bool is_near = r2 <= p.far2 * t.far_scale;
            if (__any_sync(0xffffffffu, is_near)) {
                if (is_near) {
                    k = near(j);
                }
            }
#pragma unroll
            for (unsigned c = 0; c < K; ++c) {
                part[c] = fmaf(k, __ldg(&s[c * n + j]), part[c]);
            }
            if (++count == kGroup) {
                flush();
            }
        }
    }
    flush();
}

template <unsigned K, bool Sheets>
__device__ __forceinline__ void
apply_tree(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
           const float* __restrict__ ty, const float* __restrict__ tz, const float* __restrict__ s,
           const StripRecord* __restrict__ strips, const float* __restrict__ sw,
           double* __restrict__ y, const Params& prm, const TreeArgs& ta,
           const float4* __restrict__ qn) {
    const unsigned i = prm.first + blockIdx.x * kGroup + threadIdx.x;
    const Target t = target<Sheets>(tx, ty, tz, prm, qn, i);
    double acc[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    tree_sums<K, Sheets>(
        ta, panels, s, prm.n, t, i / kTreeGroup, acc,
        [&](unsigned j, float r2, float rx, float ry, float rz) {
            const PanelRecord& p = panels[j];
            return dipole<Sheets>(t, p.area[0], p.area[1], p.area[2], rx, ry, rz, rsqrt_far(r2));
        },
        [&](unsigned j) { return near_doublet_at<Sheets>(panels, j, i, t); });
    if (blockIdx.y == 0 && prm.strips > 0) {
        strip_tree_sums<K, Sheets>(t, strips, sw, prm, ta, i / kTreeGroup, acc);
    }
    store_split<K>(y, acc, prm, i);
}

template <unsigned K, bool Sheets>
__device__ __forceinline__ void
source_tree(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
            const float* __restrict__ ty, const float* __restrict__ tz,
            const float* __restrict__ sigma, const float* __restrict__ area,
            double* __restrict__ b, const Params& prm, const TreeArgs& ta,
            const float4* __restrict__ qn) {
    const unsigned i = prm.first + blockIdx.x * kGroup + threadIdx.x;
    const Target t = target<Sheets>(tx, ty, tz, prm, qn, i);
    double acc[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    tree_sums<K, Sheets>(
        ta, panels, sigma, prm.n, t, i / kTreeGroup, acc,
        [&](unsigned j, float r2, float rx, float ry, float rz) {
            return point_source<Sheets>(t, __ldg(&area[j]), rx, ry, rz, rsqrt_far(r2));
        },
        [&](unsigned j) { return near_source_at<Sheets>(panels, j, i, t); });
    store_split<K>(b, acc, prm, i);
}

}  // namespace

// Entry points, one per number of right-hand sides and version (Sheets; NAME empty or _sheets),
// with C names for the driver API. qn: the targets' Neumann vectors, null without sheets.
#define PF_ENTRY_POINTS(K, Sheets, NAME)                                                          \
    extern "C" __global__ void __launch_bounds__(kGroup) pf_apply##NAME##K(                       \
        const PanelRecord* panels, const float* tx, const float* ty, const float* tz,             \
        const float* s, const StripRecord* strips, const float* sw, double* y, Params prm,        \
        const float4* qn) {                                                                       \
        apply<K, Sheets>(panels, tx, ty, tz, s, strips, sw, y, prm, qn);                          \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup) pf_source##NAME##K(                      \
        const PanelRecord* panels, const float* tx, const float* ty, const float* tz,             \
        const float* sigma, double* b, Params prm, const float4* qn) {                            \
        source<K, Sheets>(panels, tx, ty, tz, sigma, b, prm, qn);                                 \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup) pf_apply_tree##NAME##K(                  \
        const PanelRecord* panels, const float* tx, const float* ty, const float* tz,             \
        const float* s, const StripRecord* strips, const float* sw, double* y, Params prm,        \
        TreeArgs ta, const float4* qn) {                                                          \
        apply_tree<K, Sheets>(panels, tx, ty, tz, s, strips, sw, y, prm, ta, qn);                 \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup) pf_source_tree##NAME##K(                 \
        const PanelRecord* panels, const float* tx, const float* ty, const float* tz,             \
        const float* sigma, const float* area, double* b, Params prm, TreeArgs ta,                \
        const float4* qn) {                                                                       \
        source_tree<K, Sheets>(panels, tx, ty, tz, sigma, area, b, prm, ta, qn);                  \
    }

#define PF_BOTH_VERSIONS(K) PF_ENTRY_POINTS(K, false, ) PF_ENTRY_POINTS(K, true, _sheets)

PF_BOTH_VERSIONS(1)
PF_BOTH_VERSIONS(2)
PF_BOTH_VERSIONS(3)
PF_BOTH_VERSIONS(4)
PF_BOTH_VERSIONS(5)
PF_BOTH_VERSIONS(6)


// The strip clusters' moments (vector, cluster, term) for k strength vectors sw (k x strips): per
// cluster, one weighted sum of its strips' rows of unit moments (table, from its table_offset).
// Grid: (clusters, vectors); the cluster's strips in kGroup / terms chunks, a thread per term of
// each, summed in double.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_strip_moments(const uint2* __restrict__ range, const unsigned* __restrict__ table_offset,
                     const float* __restrict__ table, const float* __restrict__ sw,
                     float* __restrict__ moments, unsigned strips, unsigned nodes) {
    constexpr unsigned T = pf::kExpansionTerms, C = kGroup / T;
    const unsigned a = blockIdx.x, c = blockIdx.y, i = threadIdx.x % T, q = threadIdx.x / T;
    __shared__ double part[C][T];
    if (q < C) {
        const uint2 rg = range[a];
        const float* __restrict__ rows = table + static_cast<size_t>(table_offset[a]) * T;
        const float* __restrict__ w = sw + static_cast<size_t>(c) * strips;
        double acc = 0.0;
        for (unsigned j = rg.x + q; j < rg.y; j += C) {
            acc += static_cast<double>(__ldg(&w[j])) * __ldg(&rows[(j - rg.x) * T + i]);
        }
        part[q][i] = acc;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        double sum = 0.0;
        for (unsigned p = 0; p < C; ++p) {
            sum += part[p][threadIdx.x];
        }
        moments[(static_cast<size_t>(c) * nodes + a) * T + threadIdx.x] = static_cast<float>(sum);
    }
}

// ---- The treecode's upward pass: moments (vector, cluster, term) of k strength vectors s (k x n).

__device__ __forceinline__ pf::Moments<float> load_moments(const float* __restrict__ p) {
    pf::Moments<float> m;
#pragma unroll
    for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
        m.m[i] = p[i];
    }
    return m;
}

// The leaves' moments from their panels' integrals of h^k about the leaf's centre
// (pf::panel_integrals), of sources (doublet 0), doublets (1), or for the flow field doublets of s
// less sources of sigma (2, k = 1): one thread per leaf and vector.
extern "C" __global__ void pf_leaf_moments(const unsigned* __restrict__ leaves,
                                           const uint2* __restrict__ range,
                                           const float4* __restrict__ centre,
                                           const PanelRecord* __restrict__ panels,
                                           const float* __restrict__ area,
                                           const float* __restrict__ s, float* __restrict__ moments,
                                           unsigned count, unsigned n, unsigned nodes, unsigned k,
                                           unsigned doublet, const float* __restrict__ sigma) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * k) {
        return;
    }
    const unsigned q = idx / k, c = idx % k, a = leaves[q];
    const uint2 r = range[q];
    const float4 cc = centre[a];
    pf::Moments<float> acc;
#pragma unroll
    for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
        acc.m[i] = 0.0f;
    }
    for (unsigned j = r.x; j < r.y; ++j) {
        const PanelRecord& p = panels[j];
        const float aj = area[j];
        const pf::Moments<float> b = pf::panel_integrals(
            make_v3(p.c[0] - cc.x, p.c[1] - cc.y, p.c[2] - cc.z), v3(p.o0), v3(p.o1), v3(p.o2), aj);
        const float sj = s[c * n + j];
        if (doublet == 0) {
#pragma unroll
            for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
                acc.m[i] = fmaf(sj, b.m[i], acc.m[i]);
            }
        } else {
            const float inv = 1.0f / aj;
            const pf::Moments<float> layer =
                pf::doublet_moments(make_v3(p.area[0] * inv, p.area[1] * inv, p.area[2] * inv), b);
            const float sg = doublet == 2 ? sigma[j] : 0.0f;
#pragma unroll
            for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
                acc.m[i] = fmaf(sj, layer.m[i], fmaf(-sg, b.m[i], acc.m[i]));
            }
        }
    }
    float* out = moments + (c * nodes + a) * pf::kExpansionTerms;
#pragma unroll
    for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
        out[i] = acc.m[i];
    }
}

// One level of internal nodes from their children's moments: one thread per node and vector.
extern "C" __global__ void pf_shift_moments(const unsigned* __restrict__ level,
                                            const int* __restrict__ left,
                                            const int* __restrict__ right,
                                            const float4* __restrict__ centre,
                                            float* __restrict__ moments, unsigned count,
                                            unsigned nodes, unsigned k) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * k) {
        return;
    }
    const unsigned q = idx / k, c = idx % k, a = level[q];
    const float4 ca = centre[a];
    pf::Moments<float> sum;
#pragma unroll
    for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
        sum.m[i] = 0.0f;
    }
    for (const int child : {left[a], right[a]}) {
        const float4 cc = centre[child];
        const unsigned b = static_cast<unsigned>(child);
        const float* mc = moments + (c * nodes + b) * pf::kExpansionTerms;
        const pf::Moments<float> r =
            pf::shift_moments(make_v3(cc.x - ca.x, cc.y - ca.y, cc.z - ca.z), load_moments(mc));
#pragma unroll
        for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
            sum.m[i] += r.m[i];
        }
    }
    float* out = moments + (c * nodes + a) * pf::kExpansionTerms;
#pragma unroll
    for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
        out[i] = sum.m[i];
    }
}

// Gradient of the perturbation potential (times 4 pi) at m field points (two floats each: hi xyz,
// lo xyz), for one solution.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_velocity(const PanelRecord* __restrict__ panels, const float* __restrict__ points,
                const float* __restrict__ mu, const float* __restrict__ sigma,
                const float* __restrict__ sw, const StripRecord* __restrict__ strips,
                double* __restrict__ g, Params prm) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= prm.m) {
        return;
    }
    Target tg{};
    tg.x = points[6 * i], tg.y = points[6 * i + 1], tg.z = points[6 * i + 2];
    tg.xl = points[6 * i + 3], tg.yl = points[6 * i + 4], tg.zl = points[6 * i + 5];
    const V3<float> t = make_v3(tg.x, tg.y, tg.z);
    double acc[3] = {0.0, 0.0, 0.0};
    for (unsigned j0 = 0; j0 < prm.n; j0 += kGroup) {
        V3<float> part = make_v3(0.0f, 0.0f, 0.0f);
        const unsigned j1 = min(prm.n, j0 + kGroup);
        for (unsigned j = j0; j < j1; ++j) {
            const PanelRecord& p = panels[j];
            const V3<float> area = v3(p.area);
            const float a = sqrtf(pf::dot(area, area));
            const V3<float> c = v3(p.c);
            const V3<float> r = t - c;
            V3<float> gr;
            if (pf::dot(r, r) <= p.far2) {
                const Corners cn = corners(p, tg);
                const V3<float> normal = area * (1.0f / a);
                const pf::SourceDoublet<float> k =
                    pf::source_doublet_d(cn.d0, cn.d1, cn.d2, normal, area);
                gr = pf::solid_angle_grad_d(cn.d0, cn.d1, cn.d2) * mu[j] - k.source_grad * sigma[j];
            } else {
                gr = pf::solid_angle_grad_far(t, c, area) * mu[j] -
                     pf::source_grad_far(t, c, a) * sigma[j];
            }
            part = part + gr;
        }
        acc[0] += part.x;
        acc[1] += part.y;
        acc[2] += part.z;
    }
    const V3<float> e = v3(prm.dir);
    V3<float> part = make_v3(0.0f, 0.0f, 0.0f);
    for (unsigned w = 0; w < prm.strips; ++w) {
        const StripRecord& s = strips[w];
        const V3<float> da = make_v3((s.a[0] - tg.x) + (s.a_lo[0] - tg.xl),
                                     (s.a[1] - tg.y) + (s.a_lo[1] - tg.yl),
                                     (s.a[2] - tg.z) + (s.a_lo[2] - tg.zl));
        part = part + pf::solid_angle_strip_grad_r(da, v3(s.l), e) * sw[w];
    }
    g[3 * i] = acc[0] + part.x;
    g[3 * i + 1] = acc[1] + part.y;
    g[3 * i + 2] = acc[2] + part.z;
}

// ---- Field points sorted on the GPU as sort_points (src/backends/treecode.cpp) sorts them on the
// host: Morton keys across the points' bounding box, each above its point's index in one word,
// sorted by least-significant-digit radix sort a byte at a time; then the sorted points as float
// pairs, their order, and their parts of their groups.

namespace {

constexpr unsigned kBoxBlocks = 64;          // blocks of the bounding box's first pass
constexpr unsigned kDigits = 256;            // a pass's buckets: kGroup, a thread each
constexpr unsigned kSortTile = 8 * kGroup;   // keys a block counts and scatters in a pass
static_assert(kDigits == kGroup);

// x's lowest 21 bits spread to every third bit.
__device__ __forceinline__ unsigned long long spread(unsigned long long x) {
    x &= 0x1fffffull;
    x = (x | x << 32) & 0x1f00000000ffffull;
    x = (x | x << 16) & 0x1f0000ff0000ffull;
    x = (x | x << 8) & 0x100f00f00f00f00full;
    x = (x | x << 4) & 0x10c30c30c30c30c3ull;
    x = (x | x << 2) & 0x1249249249249249ull;
    return x;
}

// The exclusive prefix sum of x over the block's kGroup threads, and in total their sum.
__device__ __forceinline__ unsigned block_scan(unsigned x, unsigned& total) {
    __shared__ unsigned warps[kGroup / 32];
    const unsigned lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned v = x;
    for (unsigned o = 1; o < 32; o <<= 1) {
        const unsigned y = __shfl_up_sync(0xffffffffu, v, o);
        v += lane >= o ? y : 0u;
    }
    if (lane == 31) {
        warps[w] = v;
    }
    __syncthreads();
    unsigned before = 0;
    total = 0;
    for (unsigned q = 0; q < kGroup / 32; ++q) {
        const unsigned s = warps[q];
        before += q < w ? s : 0u;
        total += s;
    }
    __syncthreads();  // warps may be written again
    return before + v - x;
}

}  // namespace

// The flow field's maps, as src/core/backend.hpp's FieldMap: a point p at q = a p + b in the
// problem solved, its velocity c q + d + e g there.
struct FieldMap {
    double a[9], b[3], c[9], d[3], e[9];
};

namespace {

// Point i of p (x, y, z) at map.a p + map.b, as FieldMap::to_solved.
__device__ __forceinline__ void to_solved(const FieldMap& map, const double* __restrict__ p,
                                          unsigned i, double q[3]) {
    const double x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
#pragma unroll
    for (unsigned k = 0; k < 3; ++k) {
        q[k] = map.a[3 * k] * x + map.a[3 * k + 1] * y + map.a[3 * k + 2] * z + map.b[k];
    }
}

}  // namespace

// The bounding boxes of shares of the m points p (x, y, z) at map.to_solved(p): block b's low and
// high corners at box[6 b ..]. Grid: kBoxBlocks.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_points_box(const double* __restrict__ p, unsigned m, FieldMap map,
                  double* __restrict__ box) {
    double v[6] = {INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) {
        double q[3];
        to_solved(map, p, i, q);
#pragma unroll
        for (unsigned k = 0; k < 3; ++k) {
            v[k] = fmin(v[k], q[k]);
            v[k + 3] = fmax(v[k + 3], q[k]);
        }
    }
    __shared__ double part[kGroup / 32][6];
#pragma unroll
    for (unsigned k = 0; k < 6; ++k) {
        for (int o = 16; o > 0; o >>= 1) {
            const double x = __shfl_xor_sync(0xffffffffu, v[k], o);
            v[k] = k < 3 ? fmin(v[k], x) : fmax(v[k], x);
        }
        if ((threadIdx.x & 31) == 0) {
            part[threadIdx.x >> 5][k] = v[k];
        }
    }
    __syncthreads();
    if (threadIdx.x < 6) {
        const unsigned k = threadIdx.x;
        double x = part[0][k];
        for (unsigned w = 1; w < kGroup / 32; ++w) {
            x = k < 3 ? fmin(x, part[w][k]) : fmax(x, part[w][k]);
        }
        box[6 * blockIdx.x + k] = x;
    }
}

// Each point's key: its Morton code at `bits` bits an axis across the box (box's kBoxBlocks
// shares'), above its index's index_bits bits; and in its place in p, map.to_solved(p).
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_points_keys(double* __restrict__ p, unsigned m, FieldMap map, const double* __restrict__ box,
                   unsigned bits, unsigned index_bits, unsigned long long* __restrict__ key) {
    static_assert(kBoxBlocks == 64);
    __shared__ double b[6];
    if (threadIdx.x < 32) {  // a warp: two of the shares a lane
#pragma unroll
        for (unsigned k = 0; k < 6; ++k) {
            const double x0 = box[6 * threadIdx.x + k], x1 = box[6 * (threadIdx.x + 32) + k];
            double x = k < 3 ? fmin(x0, x1) : fmax(x0, x1);
            for (int o = 16; o > 0; o >>= 1) {
                const double y = __shfl_xor_sync(0xffffffffu, x, o);
                x = k < 3 ? fmin(x, y) : fmax(x, y);
            }
            b[k] = x;
        }
    }
    __syncthreads();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) {
        return;
    }
    const double span = fmax(fmax(b[3] - b[0], b[4] - b[1]), fmax(b[5] - b[2], 1e-300));
    const double scale = ldexp(1.0, static_cast<int>(bits)) / span * (1 - 1e-12);
    double q[3];
    to_solved(map, p, i, q);
    const auto c = [&](unsigned k) {
        return spread(static_cast<unsigned long long>((q[k] - b[k]) * scale));
    };
    key[i] = (c(0) << 2 | c(1) << 1 | c(2)) << index_bits | i;
    p[3 * i] = q[0], p[3 * i + 1] = q[1], p[3 * i + 2] = q[2];
}

// Each tile of kSortTile keys' count of each digit, (key >> shift) & 255, at
// count[digit * tiles + tile]. Grid: the tiles.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_sort_count(const unsigned long long* __restrict__ key, unsigned m, unsigned shift,
                  unsigned* __restrict__ count) {
    __shared__ unsigned h[kDigits];
    h[threadIdx.x] = 0;
    __syncthreads();
    const unsigned b = blockIdx.x * kSortTile, e = min(b + kSortTile, m);
    for (unsigned i = b + threadIdx.x; i < e; i += kGroup) {
        atomicAdd(&h[static_cast<unsigned>(key[i] >> shift) & (kDigits - 1)], 1u);
    }
    __syncthreads();
    count[threadIdx.x * gridDim.x + blockIdx.x] = h[threadIdx.x];
}

// Each digit's row of count (tiles long) <- its exclusive prefix sums, and total[digit] <- its
// sum. Grid: kDigits.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_sort_scan(unsigned* __restrict__ count, unsigned tiles, unsigned* __restrict__ total) {
    unsigned* __restrict__ row = count + blockIdx.x * tiles;
    unsigned carry = 0;
    for (unsigned c = 0; c < tiles; c += kGroup) {
        const unsigned i = c + threadIdx.x;
        const unsigned x = i < tiles ? row[i] : 0u;
        unsigned sum;
        const unsigned before = block_scan(x, sum);
        if (i < tiles) {
            row[i] = carry + before;
        }
        carry += sum;
    }
    if (threadIdx.x == 0) {
        total[blockIdx.x] = carry;
    }
}

// The keys of each tile to their places (the keys of lower digits, then of the digit in earlier
// tiles: pf_sort_scan's total and offset), in their order: each warp ranks its keys among those
// of its digit (__match_any_sync), after the earlier warps' and chunks' of the tile. Grid: the
// tiles.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_sort_scatter(const unsigned long long* __restrict__ key, unsigned m, unsigned shift,
                    const unsigned* __restrict__ offset, const unsigned* __restrict__ total,
                    unsigned long long* __restrict__ out) {
    constexpr unsigned W = kGroup / 32;
    __shared__ unsigned run[kDigits];        // where the tile's next key of each digit goes
    __shared__ unsigned count[W][kDigits];  // the chunk's keys of each digit, by warp
    const unsigned lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned all;
    run[threadIdx.x] =
        block_scan(total[threadIdx.x], all) + offset[threadIdx.x * gridDim.x + blockIdx.x];
    for (unsigned q = 0; q < W; ++q) {
        count[q][threadIdx.x] = 0;
    }
    __syncthreads();
    const unsigned b = blockIdx.x * kSortTile;
    for (unsigned c = b; c < min(b + kSortTile, m); c += kGroup) {
        const unsigned i = c + threadIdx.x;
        const bool in = i < m;
        const unsigned long long k = in ? key[i] : 0;
        const unsigned d = in ? static_cast<unsigned>(k >> shift) & (kDigits - 1) : kDigits;
        const unsigned peers = __match_any_sync(0xffffffffu, d);
        const auto rank = static_cast<unsigned>(__popc(peers & ((1u << lane) - 1)));
        if (in && rank == 0) {
            count[w][d] = static_cast<unsigned>(__popc(peers));
        }
        __syncthreads();
        if (in) {
            unsigned at = run[d] + rank;
            for (unsigned q = 0; q < w; ++q) {
                at += count[q][d];
            }
            out[at] = k;
        }
        __syncthreads();
        unsigned t = 0;
        for (unsigned q = 0; q < W; ++q) {
            t += count[q][threadIdx.x];
            count[q][threadIdx.x] = 0;
        }
        run[threadIdx.x] += t;
        __syncthreads();
    }
}

// From the sorted keys: the S (a multiple of 32) sorted points, the last repeated, as six float
// arrays (x, y, z, then their rounding errors); the order (sorted position -> point) of the m;
// and each one's part of its group of 32: the runs in the same child of the smallest octree cell
// that holds the group.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_points_finish(const double* __restrict__ p, const unsigned long long* __restrict__ key,
                     unsigned m, unsigned S, unsigned index_bits, float* __restrict__ xyz,
                     unsigned* __restrict__ order, unsigned char* __restrict__ part) {
    const unsigned s = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    if (s >= S) {
        return;  // whole warps
    }
    const unsigned long long k = key[min(s, m - 1)];
    const auto o = static_cast<unsigned>(k & ((1ull << index_bits) - 1));
    if (s < m) {
        order[s] = o;
    }
#pragma unroll
    for (unsigned a = 0; a < 3; ++a) {
        const double x = p[3 * o + a];
        const float hi = static_cast<float>(x);
        xyz[a * S + s] = hi;
        xyz[(a + 3) * S + s] = static_cast<float>(x - hi);
    }
    const unsigned long long z = k >> index_bits;
    const unsigned last = min(s - lane + 32, m) - 1 - (s - lane);
    const unsigned long long diff =
        __shfl_sync(0xffffffffu, z, 0) ^ __shfl_sync(0xffffffffu, z, static_cast<int>(last));
    unsigned q = 0;
    if (diff != 0) {
        const unsigned shift = static_cast<unsigned>(63 - __clzll(static_cast<long long>(diff)))
                               / 3 * 3;
        const unsigned long long prev = __shfl_up_sync(0xffffffffu, z, 1);
        const bool step = lane > 0 && s < m && (z >> shift) != (prev >> shift);
        q = static_cast<unsigned>(__popc(__ballot_sync(0xffffffffu, step) & ((2u << lane) - 1)));
    }
    part[s] = static_cast<unsigned char>(q);
}

// ---- The velocity at field points by the treecode, as Metal's pf_velocity_tree: one thread per
// point, the points sorted in Morton order so that the 32 of a warp lie close together. The warp
// walks the tree itself, with no interaction lists, and takes the same path in every lane: a
// cluster acts through the gradient of its expansion (the doublet layer's moments less the source
// layer's) when it is far from the ball about the warp's points, or from each of the balls about
// its parts' (as group_lists decides); a leaf that is not, panel by panel with a warp vote for the
// exact kernels; and the wake strips' tree likewise. Results, the velocities (map.velocity), go to
// the points' own order.

// The field points and the tree, as cuda_backend.cpp passes them.
struct FieldArgs {
    const float* points;        // sorted: x, y, z, then their rounding errors, stride floats each
    const unsigned* order;      // sorted position -> the caller's
    const unsigned char* part;  // each sorted point's part of its group
    const float4* centre;       // per cluster: centre, radius
    const int* left;            // children; -1 for leaves
    const int* right;
    const uint2* range;         // per cluster: its panels
    const float* moments;       // (cluster, term): the doublet layer's less the source layer's
    const float* area;          // per panel
    unsigned stride;            // sorted points, padded to a multiple of 32
    float theta;
    // The wake strips' clusters (strip_nodes; children and strip ranges as the panels') in the
    // frame whose rows u1, u2, e frame holds, with their moments and opening angle.
    const float4* strip_centre;
    const int2* strip_child;
    const uint2* strip_range;
    const float* strip_moments;
    unsigned strip_nodes;
    float strip_theta;
    float frame[9];
};

namespace {

__device__ __forceinline__ float warp_min(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// The exact velocity kernels of panel j at a field point.
__device__ __noinline__ V3<float> near_velocity(const PanelRecord* __restrict__ panels, unsigned j,
                                                float mu, float sigma, const Target& t) {
    const PanelRecord& p = panels[j];
    const V3<float> area = v3(p.area);
    const V3<float> normal = area * (1.0f / sqrtf(pf::dot(area, area)));
    const Corners cn = corners(p, t);
    const pf::SourceDoublet<float> k = pf::source_doublet_d(cn.d0, cn.d1, cn.d2, normal, area);
    return pf::solid_angle_grad_d(cn.d0, cn.d1, cn.d2) * mu - k.source_grad * sigma;
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kGroup)
    pf_velocity_tree(const PanelRecord* __restrict__ panels, const float* __restrict__ mu,
                     const float* __restrict__ sigma, const float* __restrict__ sw,
                     const StripRecord* __restrict__ strips, double* __restrict__ v, Params prm,
                     FieldArgs fa, FieldMap map) {
    // Warp w of block b takes group w * blocks + b: neighbouring groups, often alike in their work
    // (points about the body, near many panels, take a hundred times the mean), go to different
    // blocks, so no block's warps take them all (aircraft, a million points: 6.5 -> 6.0 ms).
    const unsigned group = threadIdx.x / 32 * gridDim.x + blockIdx.x;
    const unsigned i = group * 32 + threadIdx.x % 32, S = fa.stride;
    if (i >= S) {
        return;  // S is a multiple of 32: whole warps return
    }
    Target tg{};
    tg.x = fa.points[i], tg.y = fa.points[S + i], tg.z = fa.points[2 * S + i];
    tg.xl = fa.points[3 * S + i], tg.yl = fa.points[4 * S + i], tg.zl = fa.points[5 * S + i];
    tg.far_scale = 1.0f;
    const V3<float> t = make_v3(tg.x, tg.y, tg.z);
    // The balls about the warp's points, b, and about the part of them this lane's is in, p.
    float4 b{}, p{};
    const unsigned mine = fa.part[i];
    const unsigned parts = static_cast<unsigned>(warp_max(static_cast<float>(mine))) + 1;
    for (unsigned q = 0; q <= parts; ++q) {
        const bool in = q == parts || q == mine;
        const float cx = 0.5f * (warp_min(in ? tg.x : INFINITY) + warp_max(in ? tg.x : -INFINITY));
        const float cy = 0.5f * (warp_min(in ? tg.y : INFINITY) + warp_max(in ? tg.y : -INFINITY));
        const float cz = 0.5f * (warp_min(in ? tg.z : INFINITY) + warp_max(in ? tg.z : -INFINITY));
        const float dx = tg.x - cx, dy = tg.y - cy, dz = tg.z - cz;
        const float r = sqrtf(warp_max(in ? fmaf(dx, dx, fmaf(dy, dy, dz * dz)) : 0.0f));
        if (q == parts) {
            b = make_float4(cx, cy, cz, r);
        } else if (q == mine) {
            p = make_float4(cx, cy, cz, r);
        }
    }
    double acc[3] = {0.0, 0.0, 0.0};
    V3<float> part = make_v3(0.0f, 0.0f, 0.0f);
    unsigned count = 0;
    auto add = [&](V3<float> v) {
        part = part + v;
        if (++count == kGroup) {
            acc[0] += part.x, acc[1] += part.y, acc[2] += part.z;
            part = make_v3(0.0f, 0.0f, 0.0f);
            count = 0;
        }
    };
    // The exact kernels a warp at a time: the (panel, lane) pairs that need them queue here, and
    // each 32 of them go one to a lane, so that the few lanes near a panel do not hold their warp
    // panel by panel (aircraft, a million points: 6.0 -> 4.9 ms). Their sums: exact, per lane,
    // each lane's pairs added in the order they queued, by the first lane holding one of them.
    const unsigned wq = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ unsigned queue[kGroup / 32][64];
    __shared__ double exact[kGroup / 32][3][32];
    __shared__ float terms[kGroup / 32][3][32];
    exact[wq][0][lane] = exact[wq][1][lane] = exact[wq][2][lane] = 0.0;
    unsigned queued = 0;
    const auto flush = [&](unsigned n) {  // the first n (at most 32) pairs queued
        const unsigned e = queue[wq][min(lane, n - 1)], owner = e & 31u, j = e >> 5;
        Target to{};
        to.x = __shfl_sync(0xffffffffu, tg.x, owner), to.y = __shfl_sync(0xffffffffu, tg.y, owner);
        to.z = __shfl_sync(0xffffffffu, tg.z, owner);
        to.xl = __shfl_sync(0xffffffffu, tg.xl, owner);
        to.yl = __shfl_sync(0xffffffffu, tg.yl, owner);
        to.zl = __shfl_sync(0xffffffffu, tg.zl, owner);
        to.far_scale = 1.0f;
        if (lane < n) {
            const V3<float> v = near_velocity(panels, j, __ldg(&mu[j]), __ldg(&sigma[j]), to);
            terms[wq][0][lane] = v.x, terms[wq][1][lane] = v.y, terms[wq][2][lane] = v.z;
        }
        const unsigned alike = __match_any_sync(0xffffffffu, lane < n ? owner : 32u + lane);
        __syncwarp();
        if (lane < n && lane == static_cast<unsigned>(__ffs(alike)) - 1) {
            double sx = 0.0, sy = 0.0, sz = 0.0;
            for (unsigned q = alike; q != 0; q &= q - 1) {
                const unsigned l = static_cast<unsigned>(__ffs(q)) - 1;
                sx += terms[wq][0][l], sy += terms[wq][1][l], sz += terms[wq][2][l];
            }
            exact[wq][0][owner] += sx, exact[wq][1][owner] += sy, exact[wq][2][owner] += sz;
        }
        __syncwarp();
    };
    int stack[64];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = __ldg(&fa.centre[a]);
        const float bx = cr.x - b.x, by = cr.y - b.y, bz = cr.z - b.z;
        const float px = cr.x - p.x, py = cr.y - p.y, pz = cr.z - p.z;
        const bool far_all =
            cr.w <= fa.theta * (sqrtf(fmaf(bx, bx, fmaf(by, by, bz * bz))) - b.w);
        const bool far_part =
            cr.w <= fa.theta * (sqrtf(fmaf(px, px, fmaf(py, py, pz * pz))) - p.w);
        if (far_all || __all_sync(0xffffffffu, far_part)) {
            const V3<float> r = make_v3(tg.x - cr.x, tg.y - cr.y, tg.z - cr.z);
            const unsigned off = static_cast<unsigned>(a) * pf::kExpansionTerms;
            add(pf::expansion_gradient(r, rsqrtf(pf::dot(r, r)),
                                       fa.moments + off));
        } else if (__ldg(&fa.left[a]) < 0) {
            const uint2 rg = __ldg(&fa.range[a]);
            for (unsigned j = rg.x; j < rg.y; ++j) {
                const PanelRecord& pj = panels[j];
                const V3<float> area = v3(pj.area);
                const V3<float> c = v3(pj.c);
                const V3<float> r = t - c;
                const float m = __ldg(&mu[j]), sg = __ldg(&sigma[j]);
                V3<float> v = pf::solid_angle_grad_far(t, c, area) * m -
                              pf::source_grad_far(t, c, __ldg(&fa.area[j])) * sg;
                const bool is_near = pf::dot(r, r) <= pj.far2;
                if (const unsigned near = __ballot_sync(0xffffffffu, is_near); near != 0) {
                    if (is_near) {
                        queue[wq][queued + __popc(near & ((1u << lane) - 1u))] = j << 5 | lane;
                        v = make_v3(0.0f, 0.0f, 0.0f);
                    }
                    queued += static_cast<unsigned>(__popc(near));
                    __syncwarp();
                    if (queued >= 32) {
                        flush(32);
                        queued -= 32;
                        if (lane < queued) {
                            queue[wq][lane] = queue[wq][32 + lane];
                        }
                        __syncwarp();
                    }
                }
                add(v);
            }
        } else {
            stack[top++] = __ldg(&fa.right[a]);
            stack[top++] = __ldg(&fa.left[a]);
        }
    }
    if (queued > 0) {
        flush(queued);
    }
    acc[0] += exact[wq][0][lane], acc[1] += exact[wq][1][lane], acc[2] += exact[wq][2][lane];
    // The strips' tree likewise, far from the ray from a cluster's centre along the wake.
    const V3<float> e = v3(prm.dir);
    const float* f = fa.frame;
    const auto ray = [&](float vx, float vy, float vz) {
        const float u = fmaf(f[6], vx, fmaf(f[7], vy, f[8] * vz));
        if (u > 0.0f) {
            vx -= u * f[6], vy -= u * f[7], vz -= u * f[8];
        }
        return sqrtf(fmaf(vx, vx, fmaf(vy, vy, vz * vz)));
    };
    top = fa.strip_nodes > 0 ? 1 : 0;
    stack[0] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = __ldg(&fa.strip_centre[a]);
        const bool far_all =
            cr.w <= fa.strip_theta * (ray(b.x - cr.x, b.y - cr.y, b.z - cr.z) - b.w);
        const bool far_part =
            cr.w <= fa.strip_theta * (ray(p.x - cr.x, p.y - cr.y, p.z - cr.z) - p.w);
        if (far_all || __all_sync(0xffffffffu, far_part)) {
            const float rx = tg.x - cr.x, ry = tg.y - cr.y, rz = tg.z - cr.z;
            const V3<float> gr = pf::strip_expansion_gradient(
                to_frame(f, rx, ry, rz), rsqrtf(fmaf(rx, rx, fmaf(ry, ry, rz * rz))),
                fa.strip_moments + static_cast<unsigned>(a) * pf::kExpansionTerms);
            add(make_v3(fmaf(f[0], gr.x, fmaf(f[3], gr.y, f[6] * gr.z)),
                        fmaf(f[1], gr.x, fmaf(f[4], gr.y, f[7] * gr.z)),
                        fmaf(f[2], gr.x, fmaf(f[5], gr.y, f[8] * gr.z))));
        } else if (__ldg(&fa.strip_child[a]).x < 0) {
            const uint2 rg = __ldg(&fa.strip_range[a]);
            for (unsigned w = rg.x; w < rg.y; ++w) {
                const StripRecord& s = strips[w];
                const V3<float> da = make_v3((s.a[0] - tg.x) + (s.a_lo[0] - tg.xl),
                                             (s.a[1] - tg.y) + (s.a_lo[1] - tg.yl),
                                             (s.a[2] - tg.z) + (s.a_lo[2] - tg.zl));
                add(pf::solid_angle_strip_grad_r(da, v3(s.l), e) * __ldg(&sw[w]));
            }
        } else {
            const int2 ch = __ldg(&fa.strip_child[a]);
            stack[top++] = ch.y;
            stack[top++] = ch.x;
        }
    }
    if (i < prm.m) {  // map.velocity(q, g), as FieldMap's
        const double g[3] = {acc[0] + part.x, acc[1] + part.y, acc[2] + part.z};
        const double q[3] = {static_cast<double>(tg.x) + tg.xl, static_cast<double>(tg.y) + tg.yl,
                             static_cast<double>(tg.z) + tg.zl};
        const unsigned o = fa.order[i];
#pragma unroll
        for (unsigned k = 0; k < 3; ++k) {
            v[3 * o + k] = map.c[3 * k] * q[0] + map.c[3 * k + 1] * q[1] + map.c[3 * k + 2] * q[2] +
                           map.d[k] + map.e[3 * k] * g[0] + map.e[3 * k + 1] * g[1] +
                           map.e[3 * k + 2] * g[2];
        }
    }
}

// ---- The operators' interaction lists, as group_lists (src/backends/treecode.cpp) makes them on
// the host but in float: a warp per group of 32 targets walks the tree and takes a cluster as far
// when it is far from the ball about the group's targets or from each of the balls about its parts'
// (its runs of targets in one leaf), a leaf that is not as a range of panels near (adjacent ranges
// merged), and the strips' tree likewise, far from the ray from a cluster's centre along the wake.
// A first pass counts each group's lists; the second, from their offsets, writes them.

// The targets, the trees and the lists, as cuda_backend.cpp passes them.
struct ListArgs {
    const float* tx;
    const float* ty;
    const float* tz;
    const float* reach;          // per target, or null: above 1, a sheet's (theta * sheet_theta)
    const unsigned char* start;  // per target: 1 where a leaf begins
    const float4* centre;        // per cluster: centre, radius
    const int* left;
    const int* right;
    const uint2* range;
    const float4* strip_centre;
    const int2* strip_child;
    const uint2* strip_range;
    unsigned* count;  // the first pass's: per group, its far, near, strip far and strip near
    const unsigned* far_offset;  // the second's: as TreeArgs'
    unsigned* far;
    const unsigned* near_offset;
    unsigned* near;
    unsigned* strip_lists;  // its offsets filled
    unsigned targets, groups, strip_nodes, fill;
    float theta, sheet_theta, strip_theta;
    float e[3];
};

extern "C" __global__ void __launch_bounds__(kGroup) pf_group_lists(ListArgs la) {
    const unsigned g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const unsigned begin = g * 32, end = min(begin + 32, la.targets);
    if (g >= la.groups || begin >= end) {  // whole warps: no targets, no lists
        if (g < la.groups && !la.fill && lane < 4) {
            la.count[4 * g + lane] = 0;
        }
        return;
    }
    const unsigned s = begin + lane;
    const bool in = s < end;
    const float x = in ? la.tx[s] : 0.0f, y = in ? la.ty[s] : 0.0f, z = in ? la.tz[s] : 0.0f;
    const bool sheet = __any_sync(0xffffffffu, in && la.reach != nullptr && la.reach[s] > 1.0f);
    const float th = sheet ? la.theta * la.sheet_theta : la.theta;
    const float inv = 1.0f / th, inv_strip = 1.0f / (th * la.strip_theta);
    // The balls about the group's targets, b, and about the part of them this lane's is in, p.
    const unsigned starts = __ballot_sync(0xffffffffu, in && lane > 0 && la.start[s] != 0);
    const auto mine = static_cast<unsigned>(__popc(starts & ((2u << lane) - 1u)));
    const auto parts = static_cast<unsigned>(__popc(starts)) + 1;
    float4 b{}, p{};
    for (unsigned q = 0; q <= parts; ++q) {
        const bool at = in && (q == parts || q == mine);
        const float cx = 0.5f * (warp_min(at ? x : INFINITY) + warp_max(at ? x : -INFINITY));
        const float cy = 0.5f * (warp_min(at ? y : INFINITY) + warp_max(at ? y : -INFINITY));
        const float cz = 0.5f * (warp_min(at ? z : INFINITY) + warp_max(at ? z : -INFINITY));
        const float dx = x - cx, dy = y - cy, dz = z - cz;
        const float r = sqrtf(warp_max(at ? fmaf(dx, dx, fmaf(dy, dy, dz * dz)) : 0.0f));
        if (q == parts) {
            b = make_float4(cx, cy, cz, r);
        } else if (q == mine) {
            p = make_float4(cx, cy, cz, r);
        }
    }
    // As group_lists' far tests: r <= theta (|v| - ball's r) as (r / theta + ball's r)^2 <= |v|^2.
    const auto far = [](float4 c, float4 ball, float i, float vx, float vy, float vz) {
        const float reach = fmaf(c.w, i, ball.w);
        return reach * reach <= fmaf(vx, vx, fmaf(vy, vy, vz * vz));
    };
    unsigned n[4] = {0, 0, 0, 0};
    unsigned* const out[4] = {
        la.fill ? la.far + la.far_offset[g] : nullptr,
        la.fill ? la.near + la.near_offset[g] : nullptr,
        la.fill ? la.strip_lists + la.strip_lists[g] : nullptr,
        la.fill ? la.strip_lists + la.strip_lists[la.groups + 1 + g] : nullptr};
    const bool write = la.fill && lane == 0;
    const auto add_far = [&](unsigned k, int a) {
        if (write) {
            out[k][n[k]] = static_cast<unsigned>(a);
        }
        ++n[k];
    };
    unsigned last = 0;  // where list k's last near range ends
    const auto add_near = [&](unsigned k, uint2 r) {
        if (n[k] > 0 && last == r.x) {  // continues it
            if (write) {
                out[k][n[k] - 1] = r.y;
            }
        } else {
            if (write) {
                out[k][n[k]] = r.x, out[k][n[k] + 1] = r.y;
            }
            n[k] += 2;
        }
        last = r.y;
    };
    int stack[64];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = __ldg(&la.centre[a]);
        if (far(cr, b, inv, cr.x - b.x, cr.y - b.y, cr.z - b.z) ||
            __all_sync(0xffffffffu, !in || far(cr, p, inv, cr.x - p.x, cr.y - p.y, cr.z - p.z))) {
            add_far(0, a);
        } else if (__ldg(&la.left[a]) < 0) {
            add_near(1, __ldg(&la.range[a]));
        } else {
            stack[top++] = __ldg(&la.right[a]);
            stack[top++] = __ldg(&la.left[a]);
        }
    }
    // The strips' tree: the distance from the ray from a cluster's centre along e.
    const auto ray = [&](float4 c, float4 ball, float& vx, float& vy, float& vz) {
        vx = ball.x - c.x, vy = ball.y - c.y, vz = ball.z - c.z;
        const float u = fmaf(la.e[0], vx, fmaf(la.e[1], vy, la.e[2] * vz));
        if (u > 0.0f) {
            vx -= u * la.e[0], vy -= u * la.e[1], vz -= u * la.e[2];
        }
    };
    top = la.strip_nodes > 0 ? 1 : 0;
    stack[0] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = __ldg(&la.strip_centre[a]);
        float bx, by, bz, px, py, pz;
        ray(cr, b, bx, by, bz);
        ray(cr, p, px, py, pz);
        if (far(cr, b, inv_strip, bx, by, bz) ||
            __all_sync(0xffffffffu, !in || far(cr, p, inv_strip, px, py, pz))) {
            add_far(2, a);
        } else if (__ldg(&la.strip_child[a]).x < 0) {
            add_near(3, __ldg(&la.strip_range[a]));
        } else {
            const int2 ch = __ldg(&la.strip_child[a]);
            stack[top++] = ch.y;
            stack[top++] = ch.x;
        }
    }
    if (!la.fill && lane == 0) {
        la.count[4 * g] = n[0], la.count[4 * g + 1] = n[1];
        la.count[4 * g + 2] = n[2], la.count[4 * g + 3] = n[3];
    }
}

// ---- The block preconditioner (src/backends/blocks.hpp): restricted additive Schwarz.

namespace {

constexpr unsigned kMaxK = 6;          // right-hand sides at a time, as in cuda_backend.cpp
constexpr unsigned kPanelWidth = 16;   // columns the LU factors at a time
constexpr unsigned kMaxBasis = 64;     // GMRES's restart + 1, at most

}  // namespace

// The blocks, as cuda_backend.cpp passes them.
struct BlockArgs {
    const unsigned* offset;             // block b's panels are panel[offset[b] .. offset[b + 1])
    const unsigned* panel;              // sorted positions, each block's core first
    const unsigned long long* matrix;   // where block b's factors start
    float* factors;                     // each block's matrix, then its LU factors, column-major
    unsigned* perm;                     // row r of block b's factors is its row perm[offset[b] + r]
};

// One vector of each active system (GMRES's systems still iterating).
struct Vectors {
    double* p[kMaxK];
};
struct ConstVectors {
    const double* p[kMaxK];
};

namespace {

// What a trailing edge's row adds of the potentials of both panels at each edge it counts
// (geometry.hpp's).
constexpr double kEdgePotential = 0.5;
constexpr unsigned kNoPanel = 0xffffffffu;

// Panel j's doublet at panel i's centroid, or its derivative along qi there (Neumann), with the
// wake strips its strength feeds.
__device__ __forceinline__ float block_entry(const PanelRecord* __restrict__ panels,
                                             const StripRecord* __restrict__ strips,
                                             const unsigned* __restrict__ strip_offset,
                                             const int* __restrict__ strip_of, const Params& prm,
                                             unsigned i, unsigned j, float4 qi) {
    const float4 lo = prm.tlo[i];
    const Target t{panels[i].c[0], panels[i].c[1], panels[i].c[2], lo.x, lo.y, lo.z,
                   make_v3(qi.x, qi.y, qi.z), qi.x != 0.0f || qi.y != 0.0f || qi.z != 0.0f, 1.0f};
    float a = near_doublet_at<true>(panels, j, i, t);
    for (unsigned w = strip_offset[j]; w < strip_offset[j + 1]; ++w) {
        const int id = strip_of[w];
        const float om = strip_at<true>(t, strips[abs(id) - 1], v3(prm.dir));
        a += id > 0 ? om : -om;
    }
    return a;
}

}  // namespace

// Each block's dense matrix: the operator restricted to the block's panels. Trailing edges' rows,
// the sorted panels [trailing, trailing_end), add their own potential and those of the panels
// beside them (PanelData::beside) to their derivatives. Grid: (blocks, tiles of entries).
// qn: the targets' Neumann vectors, or null.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_block_assemble(const PanelRecord* __restrict__ panels,
                      const StripRecord* __restrict__ strips,
                      const unsigned* __restrict__ strip_offset, const int* __restrict__ strip_of,
                      BlockArgs b, Params prm, const float4* __restrict__ qn,
                      const unsigned* __restrict__ beside, unsigned trailing,
                      unsigned trailing_end) {
    const unsigned blk = blockIdx.x, first = b.offset[blk], s = b.offset[blk + 1] - first;
    const unsigned* __restrict__ P = b.panel + first;
    float* __restrict__ A = b.factors + b.matrix[blk];
    const float4 none = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (unsigned q = blockIdx.y * kGroup + threadIdx.x; q < s * s; q += gridDim.y * kGroup) {
        const unsigned i = P[q % s], j = P[q / s];
        float a = block_entry(panels, strips, strip_offset, strip_of, prm, i, j,
                              qn != nullptr ? qn[i] : none);
        if (i >= trailing && i < trailing_end) {
            const unsigned* row = beside + 4 * (i - trailing);
            for (unsigned k = 0; k < 4; ++k) {
                const unsigned p = k == 0 ? i : row[k - 1];
                if (p != kNoPanel) {
                    a += static_cast<float>(kEdgePotential * (k == 0 ? row[3] : 1u)) *
                         block_entry(panels, strips, strip_offset, strip_of, prm, p, j, none);
                }
            }
        }
        A[q] = a;
    }
}

// Each block's LU factorization with partial pivoting, in place: one thread block per block,
// right-looking, kPanelWidth columns at a time. The panel being factored (its columns padded to a
// multiple of 4 rows) and the rows of U it yields (transposed, likewise) are staged in shared
// memory (dynamic: see the host), from where the trailing update reads them, 4 x 4 entries a
// thread: two 16-byte loads for 16 products, where an entry a thread took 32 loads for 16 (A10G,
// the 12k- to 329k-panel wings' blocks: 2.3, 5.0, 17.8 and 36.7 ms against 1.7, 4.1, 15.4, 31.0).
extern "C" __global__ void __launch_bounds__(kGroup) pf_block_lu(BlockArgs b) {
    extern __shared__ float stage[];
    __shared__ float best_v[kGroup / 32];
    __shared__ unsigned best_i[kGroup / 32];
    __shared__ unsigned piv[kPanelWidth];
    const unsigned blk = blockIdx.x, first = b.offset[blk], s = b.offset[blk + 1] - first;
    float* __restrict__ A = b.factors + b.matrix[blk];
    unsigned* __restrict__ perm = b.perm + first;
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (unsigned r = tid; r < s; r += kGroup) {
        perm[r] = r;
    }
    for (unsigned c0 = 0; c0 < s; c0 += kPanelWidth) {
        const unsigned w = min(kPanelWidth, s - c0), rows = s - c0, rest = rows - w;
        const unsigned ld = (rows + 3) & ~3u, ldu = (rest + 3) & ~3u;
        float* __restrict__ L = stage;                     // the panel: L[r + c * ld]
        float* __restrict__ U = stage + ld * kPanelWidth;  // U's new rows: U[c + k * ldu]
        __syncthreads();  // the previous step is done with the stage and with A
        for (unsigned q = tid; q < rows * w; q += kGroup) {
            L[q % rows + q / rows * ld] = A[c0 + q % rows + (c0 + q / rows) * s];
        }
        __syncthreads();
        for (unsigned c = 0; c < w; ++c) {
            // The pivot: the largest entry of column c on or below the diagonal, the first if tied.
            float bv = -1.0f;
            unsigned bi = c;
            for (unsigned r = c + tid; r < rows; r += kGroup) {
                const float v = fabsf(L[r + c * ld]);
                if (v > bv) {
                    bv = v;
                    bi = r;
                }
            }
            for (unsigned off = 16; off > 0; off /= 2) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                best_v[warp] = bv;
                best_i[warp] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                for (unsigned q = 1; q < kGroup / 32; ++q) {
                    if (best_v[q] > bv || (best_v[q] == bv && best_i[q] < bi)) {
                        bv = best_v[q];
                        bi = best_i[q];
                    }
                }
                piv[c] = bi;
                if (bi != c) {
                    for (unsigned k = 0; k < w; ++k) {
                        const float t = L[c + k * ld];
                        L[c + k * ld] = L[bi + k * ld];
                        L[bi + k * ld] = t;
                    }
                    const unsigned t = perm[c0 + c];
                    perm[c0 + c] = perm[c0 + bi];
                    perm[c0 + bi] = t;
                }
                if (L[c + c * ld] == 0.0f) {
                    L[c + c * ld] = -kTwoPi;  // keep the factors invertible
                }
            }
            __syncthreads();
            const float inv = 1.0f / L[c + c * ld];
            for (unsigned r = c + 1 + tid; r < rows; r += kGroup) {
                const float l = L[r + c * ld] * inv;
                L[r + c * ld] = l;
                for (unsigned k = c + 1; k < w; ++k) {
                    L[r + k * ld] = fmaf(-l, L[c + k * ld], L[r + k * ld]);
                }
            }
            __syncthreads();
        }
        // The panel back into A, and its row swaps applied to A's other columns.
        for (unsigned q = tid; q < rows * w; q += kGroup) {
            A[c0 + q % rows + (c0 + q / rows) * s] = L[q % rows + q / rows * ld];
        }
        for (unsigned col = tid; col < s; col += kGroup) {
            if (col >= c0 && col < c0 + w) {
                continue;
            }
            float* a = A + col * s + c0;
            for (unsigned c = 0; c < w; ++c) {
                const unsigned p = piv[c];
                if (p != c) {
                    const float t = a[c];
                    a[c] = a[p];
                    a[p] = t;
                }
            }
        }
        __syncthreads();
        // U's rows c0 .. c0 + w: the panel's unit lower triangle solved for each later column.
        for (unsigned q = tid; q < rest; q += kGroup) {
            float* a = A + (c0 + w + q) * s + c0;
            float u[kPanelWidth];
#pragma unroll
            for (unsigned k = 0; k < kPanelWidth; ++k) {
                if (k < w) {
                    float t = a[k];
#pragma unroll
                    for (unsigned l = 0; l < k; ++l) {
                        t = fmaf(-L[k + l * ld], u[l], t);
                    }
                    u[k] = t;
                    a[k] = t;
                    U[q + k * ldu] = t;
                }
            }
        }
        __syncthreads();
        // The trailing matrix minus the panel's L times U's new rows, 4 rows by 4 columns a thread
        // (with rest > 0 the panel is whole, w = kPanelWidth, so the rows' loads are aligned; the
        // stage's pad rows and columns feed only entries not written).
        const unsigned tiles = (rest + 3) / 4;
        for (unsigned q = tid; q < tiles * tiles; q += kGroup) {
            const unsigned r = w + 4 * (q % tiles), c = 4 * (q / tiles);
            float4 acc[4] = {};
#pragma unroll
            for (unsigned k = 0; k < kPanelWidth; ++k) {
                const float4 l = *reinterpret_cast<const float4*>(L + r + k * ld);
                const float4 u = *reinterpret_cast<const float4*>(U + c + k * ldu);
                const float uk[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    acc[j].x = fmaf(l.x, uk[j], acc[j].x);
                    acc[j].y = fmaf(l.y, uk[j], acc[j].y);
                    acc[j].z = fmaf(l.z, uk[j], acc[j].z);
                    acc[j].w = fmaf(l.w, uk[j], acc[j].w);
                }
            }
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if (c + j < rest) {
                    float* a = A + c0 + (c0 + w + c + j) * s;
                    const float v[4] = {acc[j].x, acc[j].y, acc[j].z, acc[j].w};
#pragma unroll
                    for (unsigned e = 0; e < 4; ++e) {
                        if (r + e < rows) {
                            a[r + e] -= v[e];
                        }
                    }
                }
            }
        }
    }
}

// z = M^-1 v for the active systems' vectors (k of them, sorted order): each block solves its
// factors for v restricted to its panels and keeps the solution on its core. One thread block per
// block, the unknowns in shared memory (k s floats, dynamic). The triangular solves go 32 columns
// at a time: warp 0 solves the diagonal triangle, holding a row of it per lane, then all threads
// update the rows beyond it, whose loads do not wait on one another.
// unknown: with mirror images, the unknown each sorted panel's strength is (PanelData::unknown);
// null without.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_block_solve(BlockArgs b, const unsigned* __restrict__ core_size,
                   const unsigned* __restrict__ unknown, ConstVectors v, Vectors z, unsigned k) {
    extern __shared__ float x[];
    const unsigned blk = blockIdx.x, first = b.offset[blk], s = b.offset[blk + 1] - first;
    const unsigned tid = threadIdx.x, lane = tid % 32;
    const float* __restrict__ A = b.factors + b.matrix[blk];
    const unsigned* __restrict__ P = b.panel + first;
    const unsigned* __restrict__ perm = b.perm + first;
    for (unsigned q = tid; q < k * s; q += kGroup) {
        const unsigned p = P[perm[q % s]];
        x[q] = static_cast<float>(v.p[q / s][unknown != nullptr ? unknown[p] : p]);
    }
    __syncthreads();
    // L, unit lower triangular, from the top.
    for (unsigned c0 = 0; c0 < s; c0 += 32) {
        const unsigned w = min(32u, s - c0);
        if (tid < 32) {
            const unsigned r = c0 + min(lane, w - 1);
            float row[32];
#pragma unroll
            for (unsigned c = 0; c < 32; ++c) {
                row[c] = c < lane && lane < w ? A[r + (c0 + c) * s] : 0.0f;
            }
            for (unsigned q = 0; q < k; ++q) {
                // Lanes past w (r clamped) take no part: they leave the row to its own lane.
                float xr = lane < w ? x[q * s + r] : 0.0f;
#pragma unroll
                for (unsigned c = 0; c < 32; ++c) {
                    xr = fmaf(-row[c], __shfl_sync(0xffffffffu, xr, c), xr);
                }
                if (lane < w) {
                    x[q * s + r] = xr;
                }
            }
        }
        __syncthreads();
        for (unsigned r = c0 + w + tid; r < s; r += kGroup) {
            float l[32];
#pragma unroll
            for (unsigned c = 0; c < 32; ++c) {
                l[c] = c < w ? A[r + (c0 + c) * s] : 0.0f;
            }
            for (unsigned q = 0; q < k; ++q) {
                float acc = x[q * s + r];
#pragma unroll
                for (unsigned c = 0; c < 32; ++c) {
                    acc = fmaf(-l[c], x[q * s + c0 + min(c, w - 1)], acc);
                }
                x[q * s + r] = acc;
            }
        }
        __syncthreads();
    }
    // U, from the bottom.
    for (unsigned c0 = (s - 1) / 32 * 32;; c0 -= 32) {
        const unsigned w = min(32u, s - c0);
        if (tid < 32) {
            const unsigned r = c0 + min(lane, w - 1);
            float row[32];
#pragma unroll
            for (unsigned c = 0; c < 32; ++c) {
                row[c] = c > lane && c < w ? A[r + (c0 + c) * s] : 0.0f;
            }
            // Lanes past the panel's last row hold zeros throughout.
            const float inv = lane < w ? 1.0f / A[r + r * s] : 0.0f;
            for (unsigned q = 0; q < k; ++q) {
                float xr = lane < w ? x[q * s + r] : 0.0f;
#pragma unroll
                for (int c = 31; c >= 0; --c) {
                    if (lane == static_cast<unsigned>(c)) {
                        xr *= inv;
                    }
                    const float xc = __shfl_sync(0xffffffffu, xr, c);
                    if (lane < static_cast<unsigned>(c)) {
                        xr = fmaf(-row[c], xc, xr);
                    }
                }
                if (lane < w) {
                    x[q * s + r] = xr;
                }
            }
        }
        __syncthreads();
        for (unsigned r = tid; r < c0; r += kGroup) {
            float u[32];
#pragma unroll
            for (unsigned c = 0; c < 32; ++c) {
                u[c] = c < w ? A[r + (c0 + c) * s] : 0.0f;
            }
            for (unsigned q = 0; q < k; ++q) {
                float acc = x[q * s + r];
#pragma unroll
                for (unsigned c = 0; c < 32; ++c) {
                    acc = fmaf(-u[c], x[q * s + c0 + min(c, w - 1)], acc);
                }
                x[q * s + r] = acc;
            }
        }
        __syncthreads();
        if (c0 == 0) {
            break;
        }
    }
    const unsigned cs = core_size[blk];  // the core: the block's first panels
    for (unsigned q = tid; q < k * cs; q += kGroup) {
        z.p[q / cs][P[q % cs]] = x[(q / cs) * s + q % cs];
    }
}

// ---- GMRES's vector operations (src/core/gmres.hpp) on the active systems' vectors, in double.
// Reductions add fixed chunks in a fixed order, so their results do not depend on timing.

namespace {

constexpr unsigned kChunk = 8 * kGroup;  // elements per thread block in the reductions

// The sum of v over the thread block, in thread 0.
__device__ __forceinline__ double block_sum(double v) {
    __shared__ double part[kGroup / 32];
    for (unsigned off = 16; off > 0; off /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (threadIdx.x % 32 == 0) {
        part[threadIdx.x / 32] = v;
    }
    __syncthreads();
    double sum = 0.0;
    if (threadIdx.x == 0) {
        for (unsigned w = 0; w < kGroup / 32; ++w) {
            sum += part[w];
        }
    }
    __syncthreads();
    return sum;
}

// The parts (one per chunk) of the dot products of w (8 elements per thread) with count vectors
// of length n, one after another from v: part[l * gridDim.x + chunk].
__device__ __forceinline__ void chunk_dots(const double* __restrict__ v, unsigned count,
                                           const double (&w)[8], unsigned base, unsigned n,
                                           double* __restrict__ part) {
    for (unsigned l = 0; l < count; ++l) {
        const double* vl = v + static_cast<size_t>(l) * n;
        double acc = 0.0;
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            const unsigned i = base + k * kGroup;
            if (i < n) {
                acc = fma(vl[i], w[k], acc);
            }
        }
        acc = block_sum(acc);
        if (threadIdx.x == 0) {
            part[l * gridDim.x + blockIdx.x] = acc;
        }
    }
}

}  // namespace

// s (k x n, float) <- the vectors v, the operator's input: each panel's unknown's value (unknown as
// in pf_block_solve). Grid: (elements, systems).
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_to_float(ConstVectors v, const unsigned* __restrict__ unknown, float* __restrict__ s,
                unsigned n) {
    const unsigned i = blockIdx.x * kGroup + threadIdx.x, c = blockIdx.y;
    if (i < n) {
        s[c * n + i] = static_cast<float>(v.p[c][unknown != nullptr ? unknown[i] : i]);
    }
}

// The solid angle near_doublet gives each of count (target, panel) pairs: the operator's value,
// which the precise path's corrections cancel.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_pair_omega(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
                  const float* __restrict__ ty, const float* __restrict__ tz,
                  const uint2* __restrict__ pairs, unsigned count, float* __restrict__ omega,
                  Params prm) {
    const unsigned e = blockIdx.x * kGroup + threadIdx.x;
    if (e < count) {
        const unsigned i = pairs[e].x, j = pairs[e].y;
        const float4 lo = prm.tlo[i];
        omega[e] = near_doublet(panels, j, i, tx[i], ty[i], tz[i], lo.x, lo.y, lo.z);
    }
}

// The operators' results for the targets [first, first + rows), K vectors (grid y): out (K x
// stride) at target i the sum of its splits' slots (store_split), plus the precise path's
// corrections (pf_pair_omega), val[e] s[col[e]] for e from offset[i] to offset[i + 1] (offset
// null: none). `lanes` (a power of 2, at most 32) take each target, so that many splits' slots
// load together: lane l adds splits l, l + lanes, ... in order, and the lanes' sums combine in a
// fixed pattern, so that results repeat bit for bit.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_finish(const double* __restrict__ slots, unsigned splits, unsigned lanes, unsigned rows,
              unsigned first, const unsigned* __restrict__ offset,
              const unsigned* __restrict__ col, const double* __restrict__ val,
              const float* __restrict__ s, unsigned n, unsigned stride, double* __restrict__ out) {
    const unsigned t = blockIdx.x * kGroup + threadIdx.x, r = t / lanes, l = t % lanes;
    const unsigned c = blockIdx.y, k = gridDim.y;
    double sum = 0.0;
    if (r < rows) {
        for (unsigned p = l; p < splits; p += lanes) {
            sum += slots[(static_cast<size_t>(p) * k + c) * rows + r];
        }
    }
    for (unsigned o = lanes / 2; o > 0; o >>= 1) {  // a target's lanes share a warp
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    if (r >= rows || l != 0) {
        return;
    }
    const unsigned i = first + r;
    if (offset != nullptr) {
        double acc = 0.0;
        for (unsigned e = offset[i]; e < offset[i + 1]; ++e) {
            acc = fma(val[e], static_cast<double>(s[c * n + col[e]]), acc);
        }
        sum += acc;
    }
    out[static_cast<size_t>(c) * stride + i] = sum;
}

// Trailing edges' rows, targets [first, m), of out's vectors (grid y; `rows` each) gain the
// potentials, `extra` rows past their targets, that they add: their own and those of the panels
// beside them (PanelData::beside: three and the edges counted, a row), weighted; or with beside
// null, their own as it is.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_add_potentials(double* __restrict__ out, const unsigned* __restrict__ beside, unsigned first,
                      unsigned m, unsigned rows, unsigned extra) {
    const unsigned r = blockIdx.x * kGroup + threadIdx.x, i = first + r;
    if (i >= m) {
        return;
    }
    double* y = out + static_cast<size_t>(blockIdx.y) * rows;
    const double* potential = y + extra;
    if (beside == nullptr) {
        y[i] += potential[i];
        return;
    }
    double sum = y[i] + kEdgePotential * beside[4 * r + 3] * potential[i];
    for (unsigned k = 0; k < 3; ++k) {
        const unsigned j = beside[4 * r + k];
        if (j != kNoPanel) {
            sum += kEdgePotential * potential[j];
        }
    }
    y[i] = sum;
}

// sw (k x strips) <- s[upper] - s[lower]: the wake strips' strengths.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_strip_strengths(const float* __restrict__ s, const unsigned* __restrict__ upper,
                       const unsigned* __restrict__ lower, float* __restrict__ sw, unsigned n,
                       unsigned strips) {
    const unsigned w = blockIdx.x * kGroup + threadIdx.x, c = blockIdx.y;
    if (w < strips) {
        const unsigned lo = lower[w];  // 0xffffffff: none (a thin sheet's strip)
        sw[c * strips + w] = s[c * n + upper[w]] - (lo != 0xffffffffu ? s[c * n + lo] : 0.0f);
    }
}

// r = b - y (y: the operator's output, stride apart), and parts of |r|^2: part[c * chunks + chunk].
// Grid: (chunks, systems).
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_gm_residual(ConstVectors b, const double* __restrict__ y, unsigned stride, Vectors r,
                   unsigned n, double* __restrict__ part) {
    const unsigned c = blockIdx.y, base = blockIdx.x * kChunk + threadIdx.x;
    double acc = 0.0;
#pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        const unsigned i = base + k * kGroup;
        if (i < n) {
            const double v = b.p[c][i] - y[static_cast<size_t>(c) * stride + i];
            r.p[c][i] = v;
            acc = fma(v, v, acc);
        }
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) {
        part[c * gridDim.x + blockIdx.x] = acc;
    }
}

// Parts of the dot products of w with each system's count basis vectors (one after another from
// basis): part[(c * count + l) * chunks + chunk]. Grid: (chunks, systems).
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_gm_dots(ConstVectors basis, unsigned count, ConstVectors w, unsigned n,
               double* __restrict__ part) {
    const unsigned c = blockIdx.y, base = blockIdx.x * kChunk + threadIdx.x;
    double wi[8];
#pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        const unsigned i = base + k * kGroup;
        wi[k] = i < n ? w.p[c][i] : 0.0;
    }
    chunk_dots(basis.p[c], count, wi, base, n, part + c * count * gridDim.x);
}

// w_out = w_in - sum_l h_l V_l over each system's count basis vectors (its h at h + c * hstride),
// then parts of either w_out's dot products with them (as pf_gm_dots) or, if norm, of |w_out|^2.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_gm_subtract(ConstVectors basis, unsigned count, const double* __restrict__ h,
                   unsigned hstride, ConstVectors w_in, Vectors w_out, unsigned n,
                   double* __restrict__ part, unsigned norm) {
    __shared__ double hs[kMaxBasis];
    const unsigned c = blockIdx.y, base = blockIdx.x * kChunk + threadIdx.x;
    for (unsigned l = threadIdx.x; l < count; l += kGroup) {
        hs[l] = h[c * hstride + l];
    }
    __syncthreads();
    double wi[8];
#pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        const unsigned i = base + k * kGroup;
        wi[k] = i < n ? w_in.p[c][i] : 0.0;
    }
    const double* v = basis.p[c];
    for (unsigned l = 0; l < count; ++l) {
        const double* vl = v + static_cast<size_t>(l) * n;
        const double hl = hs[l];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            const unsigned i = base + k * kGroup;
            if (i < n) {
                wi[k] = fma(-hl, vl[i], wi[k]);
            }
        }
    }
#pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        const unsigned i = base + k * kGroup;
        if (i < n) {
            w_out.p[c][i] = wi[k];
        }
    }
    if (norm != 0) {
        double acc = 0.0;
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            acc = fma(wi[k], wi[k], acc);
        }
        acc = block_sum(acc);
        if (threadIdx.x == 0) {
            part[c * gridDim.x + blockIdx.x] = acc;
        }
    } else {
        chunk_dots(v, count, wi, base, n, part + c * count * gridDim.x);
    }
}

// out[c * ostride + l] = the sum of item (c, l)'s chunks parts, in order: part[(c * count + l) *
// chunks + chunk]. One thread per item.
extern "C" __global__ void pf_gm_sum(const double* __restrict__ part, unsigned count,
                                     unsigned chunks, unsigned items, double* __restrict__ out,
                                     unsigned ostride) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= items) {
        return;
    }
    const double* p = part + static_cast<size_t>(t) * chunks;
    double sum = 0.0;
    for (unsigned q = 0; q < chunks; ++q) {
        sum += p[q];
    }
    out[(t / count) * ostride + t % count] = sum;
}

// v /= sqrt(norm2[c * stride]) for each system c, unless that is 0.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_gm_scale(Vectors v, const double* __restrict__ norm2, unsigned stride, unsigned n) {
    const unsigned i = blockIdx.x * kGroup + threadIdx.x, c = blockIdx.y;
    const double s2 = norm2[c * stride];
    if (i < n && s2 > 0.0) {
        v.p[c][i] /= sqrt(s2);
    }
}

// x += sum_l y_l Z_l for one system (count vectors Z_l one after another).
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_gm_update(double* __restrict__ x, const double* __restrict__ z,
                 const double* __restrict__ y, unsigned count, unsigned n) {
    const unsigned i = blockIdx.x * kGroup + threadIdx.x;
    if (i >= n) {
        return;
    }
    double acc = 0.0;
    for (unsigned l = 0; l < count; ++l) {
        acc = fma(y[l], z[static_cast<size_t>(l) * n + i], acc);
    }
    x[i] += acc;
}

// Gradients (Solver::gradient): the operators' transposes and shape derivatives.
#include "backends/cuda/adjoint.cu"
#include "backends/cuda/shape.cu"
#include "backends/cuda/field.cu"
