// CUDA kernels: the shared kernel headers on NVIDIA GPUs. Compiled to PTX at build time and
// embedded in the library; the driver compiles the PTX for the GPU at hand when it is first loaded
// and caches the result.
//
// The structure follows the Metal kernels: one thread per target point and split of the source
// panels, tiles of source panels staged through shared memory so that all threads of a block read
// each one from there (a broadcast), and float partial sums per tile. Tiles are added in double:
// one double add per 256 interactions costs little even where double precision is slow.
#include "kernels/expansion.hpp"
#include "kernels/fastmath.hpp"
#include "kernels/panel.hpp"

using pf::make_v3;
using pf::V3;

// Layouts shared with the host (src/backends/panel_data.hpp, cuda_backend.cpp).
struct PanelRecord {
    float v0[3], v1[3], v2[3];
    float area[3];
    float c[3];
    float far2;
};

struct StripRecord {
    float a[3], b[3];
};

struct Params {
    unsigned n;       // source panels
    unsigned npad;    // targets (padded)
    unsigned strips;  // wake strips
    unsigned m;       // field points (velocity)
    float dir[3];     // wake direction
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

// 1 / sqrt(x) for the point forms, whose own error is O((size / distance)^2): the hardware
// approximation, without the denormal handling rsqrtf adds (x is a squared distance beyond the
// near field, never tiny).
__device__ __forceinline__ float rsqrt_far(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// The exact kernels, for the few pairs in the near field. Kept out of line so that the far-field
// loop stays small and needs no registers for them.
__device__ __noinline__ float near_doublet(const PanelRecord* __restrict__ panels, unsigned j,
                                           unsigned i, float x, float y, float z) {
    if (j == i) {
        return -kTwoPi;
    }
    const PanelRecord& p = panels[j];
    return pf::solid_angle(make_v3(x, y, z), v3(p.v0), v3(p.v1), v3(p.v2), v3(p.area));
}

__device__ __noinline__ float near_source(const PanelRecord* __restrict__ panels, unsigned j,
                                          float x, float y, float z) {
    const PanelRecord& p = panels[j];
    const V3<float> area = v3(p.area);
    const V3<float> normal = area * (1.0f / sqrtf(pf::dot(area, area)));
    return pf::source_doublet(make_v3(x, y, z), v3(p.v0), v3(p.v1), v3(p.v2), normal, area).source;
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
// strengths, and each pair evaluates far(r2, r, w) or, in the near field, near(j).
template <unsigned K, class Stage, class Far, class Near>
__device__ __forceinline__ void tile_sums(unsigned jb, unsigned je, unsigned n,
                                          const PanelRecord* __restrict__ panels,
                                          const float* __restrict__ s, float x, float y, float z,
                                          double* acc, Stage&& stage, Far&& far, Near&& near) {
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
            const bool is_near = r2 <= cf.w;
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

// y (K x npad, double, zeroed) += A mu for K vectors s (K x n, float); the splits add atomically.
template <unsigned K>
__device__ __forceinline__ void
apply(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
      const float* __restrict__ ty, const float* __restrict__ tz, const float* __restrict__ s,
      const StripRecord* __restrict__ strips, const float* __restrict__ sw, double* __restrict__ y,
      const Params& prm) {
    const unsigned i = blockIdx.x * kGroup + threadIdx.x, p = blockIdx.y;
    const float x = tx[i], yy = ty[i], z = tz[i];
    unsigned jb, je;
    split_range(prm.n, p, gridDim.y, jb, je);
    double acc[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    tile_sums<K>(
        jb, je, prm.n, panels, s, x, yy, z, acc,
        [](const PanelRecord& q) { return make_float3(q.area[0], q.area[1], q.area[2]); },
        [](float r2, float rx, float ry, float rz, float4 a) {
            const float inv = rsqrt_far(r2);  // point dipole
            return fmaf(a.x, rx, fmaf(a.y, ry, a.z * rz)) * (inv * inv * inv);
        },
        [&](unsigned j) { return near_doublet(panels, j, i, x, yy, z); });
    if (p == 0 && prm.strips > 0) {
        const V3<float> t = make_v3(x, yy, z), e = v3(prm.dir);
        float part[K];
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        for (unsigned w = 0; w < prm.strips; ++w) {
            const float om = pf::solid_angle_strip(t, v3(strips[w].a), v3(strips[w].b), e);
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
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        atomicAdd(&y[c * prm.npad + i], acc[c]);
    }
}

// b (K x npad, double, zeroed) += S sigma for K vectors (K x n, float); the splits add atomically.
template <unsigned K>
__device__ __forceinline__ void
source(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
       const float* __restrict__ ty, const float* __restrict__ tz, const float* __restrict__ sigma,
       double* __restrict__ b, const Params& prm) {
    const unsigned i = blockIdx.x * kGroup + threadIdx.x, p = blockIdx.y;
    const float x = tx[i], y = ty[i], z = tz[i];
    unsigned jb, je;
    split_range(prm.n, p, gridDim.y, jb, je);
    double acc[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    tile_sums<K>(
        jb, je, prm.n, panels, sigma, x, y, z, acc,
        [](const PanelRecord& q) {
            const float a =
                sqrtf(q.area[0] * q.area[0] + q.area[1] * q.area[1] + q.area[2] * q.area[2]);
            return make_float3(a, 0.0f, 0.0f);
        },
        [](float r2, float, float, float, float4 a) {
            return a.x * rsqrt_far(r2);
        },  // point source
        [&](unsigned j) { return near_source(panels, j, x, y, z); });
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        atomicAdd(&b[c * prm.npad + i], acc[c]);
    }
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
template <unsigned K, class Far, class Near>
__device__ __forceinline__ void tree_sums(const TreeArgs& ta,
                                          const PanelRecord* __restrict__ panels,
                                          const float* __restrict__ s, unsigned n, float x, float y,
                                          float z, double* acc, Far&& far, Near&& near) {
    const unsigned g = (blockIdx.x * kGroup + threadIdx.x) / kTreeGroup;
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
        const float rx = x - cc.x, ry = y - cc.y, rz = z - cc.z;
        const pf::Taylor<float> ak =
            pf::taylor(make_v3(rx, ry, rz), rsqrtf(fmaf(rx, rx, fmaf(ry, ry, rz * rz))));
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
            const bool is_near = r2 <= p.far2;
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

template <unsigned K>
__device__ __forceinline__ void
apply_tree(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
           const float* __restrict__ ty, const float* __restrict__ tz, const float* __restrict__ s,
           const StripRecord* __restrict__ strips, const float* __restrict__ sw,
           double* __restrict__ y, const Params& prm, const TreeArgs& ta) {
    const unsigned i = blockIdx.x * kGroup + threadIdx.x;
    const float x = tx[i], yy = ty[i], z = tz[i];
    double acc[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    tree_sums<K>(
        ta, panels, s, prm.n, x, yy, z, acc,
        [&](unsigned j, float r2, float rx, float ry, float rz) {
            const PanelRecord& p = panels[j];
            const float inv = rsqrt_far(r2);  // point dipole
            return fmaf(p.area[0], rx, fmaf(p.area[1], ry, p.area[2] * rz)) * (inv * inv * inv);
        },
        [&](unsigned j) { return near_doublet(panels, j, i, x, yy, z); });
    if (blockIdx.y == 0 && prm.strips > 0) {
        const V3<float> t = make_v3(x, yy, z), e = v3(prm.dir);
        float part[K];
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        for (unsigned w = 0; w < prm.strips; ++w) {
            const float om = pf::solid_angle_strip(t, v3(strips[w].a), v3(strips[w].b), e);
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
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        atomicAdd(&y[c * prm.npad + i], acc[c]);
    }
}

template <unsigned K>
__device__ __forceinline__ void
source_tree(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
            const float* __restrict__ ty, const float* __restrict__ tz,
            const float* __restrict__ sigma, const float* __restrict__ area,
            double* __restrict__ b, const Params& prm, const TreeArgs& ta) {
    const unsigned i = blockIdx.x * kGroup + threadIdx.x;
    const float x = tx[i], y = ty[i], z = tz[i];
    double acc[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    tree_sums<K>(
        ta, panels, sigma, prm.n, x, y, z, acc,
        [&](unsigned j, float r2, float, float, float) {
            return __ldg(&area[j]) * rsqrt_far(r2);  // point source
        },
        [&](unsigned j) { return near_source(panels, j, x, y, z); });
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        atomicAdd(&b[c * prm.npad + i], acc[c]);
    }
}

}  // namespace

// Entry points, one per number of right-hand sides, with C names for the driver API.
#define PF_ENTRY_POINTS(K)                                                                         \
    extern "C" __global__ void __launch_bounds__(kGroup) pf_apply##K(                              \
        const PanelRecord* panels, const float* tx, const float* ty, const float* tz,              \
        const float* s, const StripRecord* strips, const float* sw, double* y, Params prm) {       \
        apply<K>(panels, tx, ty, tz, s, strips, sw, y, prm);                                       \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(kGroup)                                           \
        pf_source##K(const PanelRecord* panels, const float* tx, const float* ty, const float* tz, \
                     const float* sigma, double* b, Params prm) {                                  \
        source<K>(panels, tx, ty, tz, sigma, b, prm);                                              \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(kGroup) pf_apply_tree##K(                         \
        const PanelRecord* panels, const float* tx, const float* ty, const float* tz,              \
        const float* s, const StripRecord* strips, const float* sw, double* y, Params prm,         \
        TreeArgs ta) {                                                                             \
        apply_tree<K>(panels, tx, ty, tz, s, strips, sw, y, prm, ta);                              \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(kGroup) pf_source_tree##K(                        \
        const PanelRecord* panels, const float* tx, const float* ty, const float* tz,              \
        const float* sigma, const float* area, double* b, Params prm, TreeArgs ta) {               \
        source_tree<K>(panels, tx, ty, tz, sigma, area, b, prm, ta);                               \
    }

PF_ENTRY_POINTS(1)
PF_ENTRY_POINTS(2)
PF_ENTRY_POINTS(3)
PF_ENTRY_POINTS(4)
PF_ENTRY_POINTS(5)
PF_ENTRY_POINTS(6)

// ---- The treecode's upward pass: moments (vector, cluster, term) of k strength vectors s (k x n).

__device__ __forceinline__ pf::Moments<float> load_moments(const float* __restrict__ p) {
    pf::Moments<float> m;
#pragma unroll
    for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
        m.m[i] = p[i];
    }
    return m;
}

// The leaves' moments from their panels' integrals of h^k (basis, n x terms): one thread per leaf
// and vector.
extern "C" __global__ void pf_leaf_moments(const unsigned* __restrict__ leaves,
                                           const uint2* __restrict__ range,
                                           const float* __restrict__ basis,
                                           const PanelRecord* __restrict__ panels,
                                           const float* __restrict__ area,
                                           const float* __restrict__ s, float* __restrict__ moments,
                                           unsigned count, unsigned n, unsigned nodes, unsigned k,
                                           unsigned doublet) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * k) {
        return;
    }
    const unsigned q = idx / k, c = idx % k, a = leaves[q];
    const uint2 r = range[q];
    pf::Moments<float> acc;
#pragma unroll
    for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
        acc.m[i] = 0.0f;
    }
    for (unsigned j = r.x; j < r.y; ++j) {
        pf::Moments<float> layer = load_moments(basis + j * pf::kExpansionTerms);
        if (doublet != 0) {
            const float inv = 1.0f / area[j];
            const PanelRecord& p = panels[j];
            layer = pf::doublet_moments(make_v3(p.area[0] * inv, p.area[1] * inv, p.area[2] * inv),
                                        layer);
        }
        const float sj = s[c * n + j];
#pragma unroll
        for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
            acc.m[i] = fmaf(sj, layer.m[i], acc.m[i]);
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

// Gradient of the perturbation potential (times 4 pi) at m field points, for one solution.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_velocity(const PanelRecord* __restrict__ panels, const float* __restrict__ points,
                const float* __restrict__ mu, const float* __restrict__ sigma,
                const float* __restrict__ sw, const StripRecord* __restrict__ strips,
                double* __restrict__ g, Params prm) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= prm.m) {
        return;
    }
    const V3<float> t = v3(points + 3 * i);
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
                const V3<float> v0 = v3(p.v0), v1 = v3(p.v1), v2 = v3(p.v2);
                const V3<float> normal = area * (1.0f / a);
                const pf::SourceDoublet<float> k = pf::source_doublet(t, v0, v1, v2, normal, area);
                gr = pf::solid_angle_grad(t, v0, v1, v2) * mu[j] - k.source_grad * sigma[j];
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
        part = part + pf::solid_angle_strip_grad(t, v3(strips[w].a), v3(strips[w].b), e) * sw[w];
    }
    g[3 * i] = acc[0] + part.x;
    g[3 * i + 1] = acc[1] + part.y;
    g[3 * i + 2] = acc[2] + part.z;
}
