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

// y (splits x K x npad, double) <- A mu for K vectors s (K x n, float).
template <unsigned K>
__device__ __forceinline__ void
apply(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
      const float* __restrict__ ty, const float* __restrict__ tz, const float* __restrict__ s,
      const StripRecord* __restrict__ strips, const float* __restrict__ sw, double* __restrict__ y,
      const Params& prm) {
    __shared__ float4 tile_c[kGroup];  // centroid, far2
    __shared__ float4 tile_a[kGroup];  // area vector
    __shared__ float tile_s[K][kGroup];
    const unsigned lid = threadIdx.x;
    const unsigned i = blockIdx.x * kGroup + lid, p = blockIdx.y;
    const float x = tx[i], yy = ty[i], z = tz[i];
    const V3<float> t = make_v3(x, yy, z);
    unsigned jb, je;
    split_range(prm.n, p, gridDim.y, jb, je);
    double acc[K];
    float part[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    for (unsigned j0 = jb; j0 < je; j0 += kGroup) {
        const unsigned cnt = min(kGroup, je - j0);
        if (lid < cnt) {
            const PanelRecord& q = panels[j0 + lid];
            tile_c[lid] = make_float4(q.c[0], q.c[1], q.c[2], q.far2);
            tile_a[lid] = make_float4(q.area[0], q.area[1], q.area[2], 0.0f);
#pragma unroll
            for (unsigned c = 0; c < K; ++c) {
                tile_s[c][lid] = s[c * prm.n + j0 + lid];
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        for (unsigned q = 0; q < cnt; ++q) {
            const float4 cf = tile_c[q];
            const float4 a = tile_a[q];
            const float rx = x - cf.x, ry = yy - cf.y, rz = z - cf.z;
            const float r2 = fmaf(rx, rx, fmaf(ry, ry, rz * rz));
            float om;
            if (r2 <= cf.w) {
                const unsigned j = j0 + q;
                const PanelRecord& pr = panels[j];
                om = j == i ? -kTwoPi
                            : pf::solid_angle(t, v3(pr.v0), v3(pr.v1), v3(pr.v2),
                                              make_v3(a.x, a.y, a.z));
            } else {
                // The point dipole is itself an O((size / distance)^2) approximation: the
                // hardware rsqrt's few ulp do not matter.
                const float inv = rsqrtf(r2);
                om = fmaf(a.x, rx, fmaf(a.y, ry, a.z * rz)) * (inv * inv * inv);
            }
#pragma unroll
            for (unsigned c = 0; c < K; ++c) {
                part[c] = fmaf(om, tile_s[c][q], part[c]);
            }
        }
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            acc[c] += part[c];
        }
        __syncthreads();
    }
    if (p == 0 && prm.strips > 0) {
        const V3<float> e = v3(prm.dir);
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
        y[(p * K + c) * prm.npad + i] = acc[c];
    }
}

// b (splits x K x npad, double) <- S sigma for K vectors (K x n, float).
template <unsigned K>
__device__ __forceinline__ void
source(const PanelRecord* __restrict__ panels, const float* __restrict__ tx,
       const float* __restrict__ ty, const float* __restrict__ tz, const float* __restrict__ sigma,
       double* __restrict__ b, const Params& prm) {
    __shared__ float4 tile_c[kGroup];  // centroid, far2
    __shared__ float tile_a[kGroup];   // area
    __shared__ float tile_s[K][kGroup];
    const unsigned lid = threadIdx.x;
    const unsigned i = blockIdx.x * kGroup + lid, p = blockIdx.y;
    const float x = tx[i], yy = ty[i], z = tz[i];
    const V3<float> t = make_v3(x, yy, z);
    unsigned jb, je;
    split_range(prm.n, p, gridDim.y, jb, je);
    double acc[K];
    float part[K];
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        acc[c] = 0.0;
    }
    for (unsigned j0 = jb; j0 < je; j0 += kGroup) {
        const unsigned cnt = min(kGroup, je - j0);
        if (lid < cnt) {
            const PanelRecord& q = panels[j0 + lid];
            tile_c[lid] = make_float4(q.c[0], q.c[1], q.c[2], q.far2);
            tile_a[lid] =
                sqrtf(q.area[0] * q.area[0] + q.area[1] * q.area[1] + q.area[2] * q.area[2]);
#pragma unroll
            for (unsigned c = 0; c < K; ++c) {
                tile_s[c][lid] = sigma[c * prm.n + j0 + lid];
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        for (unsigned q = 0; q < cnt; ++q) {
            const float4 cf = tile_c[q];
            const float rx = x - cf.x, ry = yy - cf.y, rz = z - cf.z;
            const float r2 = fmaf(rx, rx, fmaf(ry, ry, rz * rz));
            float h;
            if (r2 <= cf.w) {
                const PanelRecord& pr = panels[j0 + q];
                const V3<float> area = v3(pr.area);
                const V3<float> normal = area * (1.0f / tile_a[q]);
                h = pf::source_doublet(t, v3(pr.v0), v3(pr.v1), v3(pr.v2), normal, area).source;
            } else {
                h = tile_a[q] * rsqrtf(r2);
            }
#pragma unroll
            for (unsigned c = 0; c < K; ++c) {
                part[c] = fmaf(h, tile_s[c][q], part[c]);
            }
        }
#pragma unroll
        for (unsigned c = 0; c < K; ++c) {
            acc[c] += part[c];
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned c = 0; c < K; ++c) {
        b[(p * K + c) * prm.npad + i] = acc[c];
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
