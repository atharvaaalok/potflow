// CUDA kernels: the shared kernel headers on NVIDIA GPUs. Compiled to PTX at build time and
// embedded in the library; the driver compiles the PTX for the GPU at hand when it is first loaded
// and caches the result.
//
// The structure follows the Metal kernels: one thread per target point and split of the source
// panels, tiles of source panels staged through shared memory so that all threads of a block read
// each one from there (a broadcast), and float partial sums per tile. Tiles are added in double:
// one double add per 256 interactions costs little even where double precision is slow.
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
    }

PF_ENTRY_POINTS(1)
PF_ENTRY_POINTS(2)
PF_ENTRY_POINTS(3)
PF_ENTRY_POINTS(4)
PF_ENTRY_POINTS(5)
PF_ENTRY_POINTS(6)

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
