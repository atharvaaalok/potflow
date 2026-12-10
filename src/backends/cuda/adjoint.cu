// CUDA kernels for gradients: the operators' transposes, z = A^T lambda and S^T lambda, and M^-T.
// Included at the end of kernels.cu, whose definitions they use.
//
// Gathers over the interaction lists turned around (InverseLists, made on the host from the lists
// the GPU built): per cluster, leaf, strip and strip cluster, the groups of targets whose lists
// hold it, cut into chunks of a few groups. A warp takes a chunk, its lanes the targets of each
// group in turn as in the operators' kernels, so that every pair takes the operator's own
// decisions (near or far, exact or point form) and the sums are its transpose to rounding. Each
// chunk adds its warp's sums into the outputs in double, atomically, as the operators' splits add
// theirs. One vector at a time: the adjoint solves rarely have more.

// Entries [begin, end) of item `item`'s inverse list (its groups).
struct Chunk {
    unsigned item, begin, end;
};

// What the gathers read, as cuda_backend.cpp passes it.
struct AdjointArgs {
    const Chunk* chunks;
    const unsigned* list;  // groups
    unsigned count;        // chunks
    unsigned dense;        // the dense operators' source kernel (its area from the area vector)
    const float* lambda;   // per target (npad)
    const float* tx;
    const float* ty;
    const float* tz;
    const float4* qn;  // the targets' Neumann vectors, or null
    const PanelRecord* panels;
    const float* area;
    const uint2* range;    // the leaves' panel ranges (near items)
    const float4* centre;  // the clusters' or strip clusters' centres
    const StripRecord* strips;
    float frame[9];  // the strips' frame (TreeArgs's)
    double* out;     // per item (terms for clusters)
    // The shape derivatives' strengths (shape.cu).
    const float* mu;
    const float* sigma;
    const float* sw;
    double* top;  // the far passes' to order p + 1 (_ext): per cluster, the terms of order p + 1
};

namespace {

constexpr unsigned kWarps = kGroup / 32;
constexpr unsigned kTop = pf::kExpansionExt - pf::kExpansionTerms;  // terms of order p + 1

// The exact kernels' derivatives along q (near_doublet_q, near_source_q) with the target by value:
// the transposes' target changes from pair to pair, and by reference each call would store it to
// local memory first (L40S, a thin plate's dense transpose: 6 times as slow).
__device__ __noinline__ float near_doublet_qv(const PanelRecord* __restrict__ panels, unsigned j,
                                              float x, float y, float z, float xl, float yl,
                                              float zl, float qx, float qy, float qz) {
    const Corners k = corners(panels[j], x, y, z, xl, yl, zl);
    return pf::dot(make_v3(qx, qy, qz), pf::solid_angle_grad_d(k.d0, k.d1, k.d2));
}

__device__ __noinline__ float near_source_qv(const PanelRecord* __restrict__ panels, unsigned j,
                                             unsigned i, float x, float y, float z, float xl,
                                             float yl, float zl, float qx, float qy, float qz) {
    const PanelRecord& p = panels[j];
    const V3<float> area = v3(p.area), q = make_v3(qx, qy, qz);
    const V3<float> normal = area * (1.0f / sqrtf(pf::dot(area, area)));
    if (j == i) {
        return kTwoPi * pf::dot(q, normal);
    }
    const Corners k = corners(p, x, y, z, xl, yl, zl);
    return pf::dot(q, pf::source_doublet_d(k.d0, k.d1, k.d2, normal, area).source_grad);
}

// A copy of the thread's own panel j in shared memory, for the dense transposes' exact kernels:
// from the panel array each lane's loads take their own cache lines (L40S, a wing's dense A^T: 3
// times as slow). A 17-word stride sets the lanes' copies in different banks.
__device__ __forceinline__ const PanelRecord* own_panel(const PanelRecord* __restrict__ panels,
                                                        unsigned j) {
    struct Padded {
        PanelRecord p;
        float pad;
    };
    __shared__ Padded own[kGroup];
    own[threadIdx.x].p = panels[j];
    return &own[threadIdx.x].p;
}

// Panel j's exact doublet (Doublet) or source kernel at target i, as near_doublet_at and
// near_source_at, the target by value.
template <bool Sheets, bool Doublet>
__device__ __forceinline__ float near_at(const PanelRecord* __restrict__ panels, unsigned j,
                                         unsigned i, const Target& t) {
    if (Sheets && t.neumann) {
        return Doublet ? near_doublet_qv(panels, j, t.x, t.y, t.z, t.xl, t.yl, t.zl, t.q.x,
                                         t.q.y, t.q.z)
                       : near_source_qv(panels, j, i, t.x, t.y, t.z, t.xl, t.yl, t.zl, t.q.x,
                                        t.q.y, t.q.z);
    }
    return Doublet ? near_doublet(panels, j, i, t.x, t.y, t.z, t.xl, t.yl, t.zl)
                   : near_source(panels, j, t.x, t.y, t.z, t.xl, t.yl, t.zl);
}

// The chunk this warp takes, or false past the last.
__device__ __forceinline__ bool warp_chunk(const AdjointArgs& a, Chunk& c) {
    const unsigned w = blockIdx.x * kWarps + threadIdx.x / 32;
    if (w >= a.count) {
        return false;
    }
    c = a.chunks[w];
    return true;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (unsigned o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

// The warp's sums of 32 values each lane holds, lane l's the sum of v[l]: each step halves the
// values a lane keeps, swapping the others with the lane across (31 shuffles in all, where 32 warp
// sums take 160).
__device__ __forceinline__ float reduce_scatter(float (&v)[32], unsigned lane) {
#pragma unroll
    for (unsigned o = 16; o > 0; o >>= 1) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (unsigned i = 0; i < o; ++i) {
            const float send = upper ? v[i] : v[i + o];
            const float keep = upper ? v[i + o] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    return v[0];
}

// Cluster (strip cluster, Strips) c.item's adjoint expansion from the chunk's targets: the sum of
// lambda_i times the expansion's terms at target i (their derivatives along q at Neumann rows),
// the transposes of tree_sums' far part and strip_tree_sums'. Ext (gradients' shape pass): to
// order p + 1, those of order p + 1 into a.top, for the clusters' centres.
template <bool Sheets, bool Strips, bool Ext = false>
__device__ __forceinline__ void far_t(const AdjointArgs& a, const Params& prm) {
    Chunk c;
    if (!warp_chunk(a, c)) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const float4 cc = __ldg(&a.centre[c.item]);
    constexpr unsigned kTerms = Ext ? pf::kExpansionExt : pf::kExpansionTerms;
    constexpr unsigned kTail = kTerms - 32;
    float acc[32], tail[kTail];  // the terms past the 32nd
#pragma unroll
    for (unsigned k = 0; k < 32; ++k) {
        acc[k] = 0.0f;
    }
#pragma unroll
    for (unsigned k = 0; k < kTail; ++k) {
        tail[k] = 0.0f;
    }
    for (unsigned e = c.begin; e < c.end; ++e) {
        const unsigned i = a.list[e] * kTreeGroup + lane;
        const float lam = a.lambda[i];
        if (lam == 0.0f) {
            continue;
        }
        const Target t = target<Sheets>(a.tx, a.ty, a.tz, prm, a.qn, i);
        const float rx = t.x - cc.x, ry = t.y - cc.y, rz = t.z - cc.z;
        const auto add = [&](const auto& ak) {
#pragma unroll
            for (unsigned k = 0; k < 32; ++k) {
                acc[k] = fmaf(lam, ak.a[k], acc[k]);
            }
#pragma unroll
            for (unsigned k = 0; k < kTail; ++k) {
                tail[k] = fmaf(lam, ak.a[32 + k], tail[k]);
            }
        };
        if constexpr (Strips) {
            const V3<float> r = to_frame(a.frame, rx, ry, rz);
            const float inv_r = rsqrtf(fmaf(rx, rx, fmaf(ry, ry, rz * rz)));
            const bool q = Sheets && t.neumann;
            if constexpr (Ext) {  // each branch its own: 56 terms merged would go to the stack
                if (q) {
                    pf::TaylorExt<float> ak = pf::strip_taylor_derivative_ext(
                        r, inv_r, to_frame(a.frame, t.q.x, t.q.y, t.q.z));
                    ak.a[0] = 0.0f;  // no monopole moment
                    add(ak);
                } else {
                    pf::TaylorExt<float> ak = pf::strip_taylor_ext(r, inv_r);
                    ak.a[0] = 0.0f;
                    add(ak);
                }
            } else {
                pf::Taylor<float> ak;
                if (q) {
                    ak = pf::strip_taylor_derivative(r, inv_r,
                                                     to_frame(a.frame, t.q.x, t.q.y, t.q.z));
                } else {
                    ak = pf::strip_taylor(r, inv_r);
                }
                ak.a[0] = 0.0f;  // no monopole moment
                add(ak);
            }
        } else if constexpr (Ext) {
            const V3<float> r = make_v3(rx, ry, rz);
            const float inv_r = rsqrtf(fmaf(rx, rx, fmaf(ry, ry, rz * rz)));
            if (Sheets && t.neumann) {
                add(pf::taylor_derivative_ext(r, inv_r, t.q));
            } else {
                add(pf::taylor_ext(r, inv_r));
            }
        } else {
            add(expansion<Sheets>(t, rx, ry, rz));
        }
    }
    double* out = a.out + static_cast<size_t>(c.item) * pf::kExpansionTerms;
    const float s = reduce_scatter(acc, lane);
    if (s != 0.0f) {
        atomicAdd(&out[lane], static_cast<double>(s));
    }
    // The terms past the 32nd by warp sums (Ext's 24 padded and scattered as acc went to local
    // memory).
    double* top = Ext ? a.top + static_cast<size_t>(c.item) * kTop : nullptr;
#pragma unroll
    for (unsigned k = 0; k < kTail; ++k) {
        const float v = warp_sum(tail[k]);
        if (lane == k && v != 0.0f) {
            const unsigned term = 32 + k;
            atomicAdd(term < pf::kExpansionTerms ? &out[term] : &top[term - pf::kExpansionTerms],
                      static_cast<double>(v));
        }
    }
}

// The panels of leaf c.item: each one's sum over the chunk's targets of lambda_i times its kernel
// there, doublet (Doublet) or source, the transpose of tree_sums' near part (and of the dense
// operators', whose leaves are runs of panels every group lists).
template <bool Sheets, bool Doublet>
__device__ __forceinline__ void near_t(const AdjointArgs& a, const Params& prm) {
    Chunk c;
    if (!warp_chunk(a, c)) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const uint2 r = a.range[c.item];
    for (unsigned j = r.x; j < r.y; ++j) {
        const PanelRecord& p = a.panels[j];
        float aj = 0.0f;
        if (!Doublet) {
            aj = a.dense != 0 ? sqrtf(p.area[0] * p.area[0] + p.area[1] * p.area[1] +
                                      p.area[2] * p.area[2])
                              : a.area[j];
        }
        float acc = 0.0f;
        for (unsigned e = c.begin; e < c.end; ++e) {
            const unsigned i = a.list[e] * kTreeGroup + lane;
            const Target t = target<Sheets>(a.tx, a.ty, a.tz, prm, a.qn, i);
            const float rx = t.x - p.c[0], ry = t.y - p.c[1], rz = t.z - p.c[2];
            const float r2 = fmaf(rx, rx, fmaf(ry, ry, rz * rz));
            float k = Doublet ? dipole<Sheets>(t, p.area[0], p.area[1], p.area[2], rx, ry, rz,
                                               rsqrt_far(r2))
                              : point_source<Sheets>(t, aj, rx, ry, rz, rsqrt_far(r2));
            const bool is_near = r2 <= p.far2 * t.far_scale;
            if (__any_sync(0xffffffffu, is_near)) {
                if (is_near) {
                    k = near_at<Sheets, Doublet>(a.panels, j, i, t);
                }
            }
            acc = fmaf(k, a.lambda[i], acc);
        }
        const float s = warp_sum(acc);
        if (lane == 0 && s != 0.0f) {
            atomicAdd(&a.out[j], static_cast<double>(s));
        }
    }
}

// For each target i in [ib, ie) with lambda_i nonzero, body(t, i, lambda_i), the targets staged in
// shared memory a tile at a time; after each tile, flush(). Every lane of a warp sees the same
// target, so that the per-pair decisions vote as in the operators' kernels.
template <bool Sheets, class Body, class Flush>
__device__ __forceinline__ void target_tiles(const AdjointArgs& a, const Params& prm, unsigned ib,
                                             unsigned ie, Body&& body, Flush&& flush) {
    __shared__ float4 tile_x[kGroup];  // the target, lambda
    __shared__ float4 tile_l[kGroup];  // its rounding errors
    __shared__ float4 tile_q[kGroup];  // its Neumann vector, reach (Sheets)
    const unsigned lid = threadIdx.x;
    for (unsigned i0 = ib; i0 < ie; i0 += kGroup) {
        const unsigned cnt = min(kGroup, ie - i0);
        if (lid < cnt) {
            const unsigned i = i0 + lid;
            tile_x[lid] = make_float4(a.tx[i], a.ty[i], a.tz[i], a.lambda[i]);
            tile_l[lid] = prm.tlo[i];
            if constexpr (Sheets) {
                tile_q[lid] = a.qn[i];
            }
        }
        __syncthreads();
        for_tile(cnt, [&](unsigned q) {
            const float4 x = tile_x[q];
            if (x.w == 0.0f) {
                return;
            }
            const float4 lo = tile_l[q];
            Target t{x.x, x.y, x.z, lo.x, lo.y, lo.z, make_v3(0.0f, 0.0f, 0.0f), false, 1.0f};
            if constexpr (Sheets) {
                const float4 qq = tile_q[q];
                t.q = make_v3(qq.x, qq.y, qq.z);
                t.neumann = qq.x != 0.0f || qq.y != 0.0f || qq.z != 0.0f;
                t.far_scale = t.neumann ? qq.w : 1.0f;
            }
            body(t, i0 + q, x.w);
        });
        flush();
        __syncthreads();
    }
}

// The dense operators' transposes: panel j's (a thread's) sum over split p of P (grid y) of the
// targets [prm.first, prm.m) of lambda_i times its doublet (Doublet) or source kernel there, as the
// dense operators' kernels evaluate it; the splits add atomically. The panel's data stays in
// registers, as the operators' kernels keep their tiles' in shared memory, and the exact kernels
// read it from own_panel's copy.
template <bool Sheets, bool Doublet>
__device__ __forceinline__ void dense_t(const AdjointArgs& a, const Params& prm) {
    const unsigned jt = blockIdx.x * kGroup + threadIdx.x, j = min(jt, prm.n - 1);
    unsigned ib, ie;
    split_range(prm.m - prm.first, blockIdx.y, gridDim.y, ib, ie);
    const PanelRecord* own = own_panel(a.panels, j);
    const PanelRecord& p = *own;
    const float cx = p.c[0], cy = p.c[1], cz = p.c[2], far2 = p.far2;
    const float ax = p.area[0], ay = p.area[1], az = p.area[2];
    const float aj = Doublet ? 0.0f : sqrtf(ax * ax + ay * ay + az * az);
    double acc = 0.0;
    float part = 0.0f;
    target_tiles<Sheets>(
        a, prm, prm.first + ib, prm.first + ie,
        [&](const Target& t, unsigned i, float lam) {
            const float rx = t.x - cx, ry = t.y - cy, rz = t.z - cz;
            const float r2 = fmaf(rx, rx, fmaf(ry, ry, rz * rz));
            float k = Doublet ? dipole<Sheets>(t, ax, ay, az, rx, ry, rz, rsqrt_far(r2))
                              : point_source<Sheets>(t, aj, rx, ry, rz, rsqrt_far(r2));
            const bool is_near = r2 <= far2 * t.far_scale;
            if (__any_sync(0xffffffffu, is_near)) {
                if (is_near) {
                    // The copy is panel 0, and target 0 its own (i == j).
                    k = near_at<Sheets, Doublet>(own, 0, i == j ? 0u : 1u, t);
                }
            }
            part = fmaf(k, lam, part);
        },
        [&] {
            acc += part;
            part = 0.0f;
        });
    if (jt < prm.n && acc != 0.0) {
        atomicAdd(&a.out[j], acc);
    }
}

// Strip c.item's sum over the chunk's targets of lambda_i times its kernel there.
template <bool Sheets>
__device__ __forceinline__ void strip_near_t(const AdjointArgs& a, const Params& prm) {
    Chunk c;
    if (!warp_chunk(a, c)) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const StripRecord& s = a.strips[c.item];
    const V3<float> e = v3(prm.dir);
    float acc = 0.0f;
    for (unsigned q = c.begin; q < c.end; ++q) {
        const unsigned i = a.list[q] * kTreeGroup + lane;
        const float lam = a.lambda[i];
        if (lam != 0.0f) {
            acc = fmaf(strip_at<Sheets>(target<Sheets>(a.tx, a.ty, a.tz, prm, a.qn, i), s, e),
                       lam, acc);
        }
    }
    const float v = warp_sum(acc);
    if (lane == 0 && v != 0.0f) {
        atomicAdd(&a.out[c.item], static_cast<double>(v));
    }
}

}  // namespace

// Entry points, with C names for the driver API: the plain targets' chunks and (_sheets) the
// Neumann rows'.
#define PF_ADJOINT_ENTRY_POINTS(Sheets, NAME)                                                     \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_far_t##NAME(AdjointArgs a, Params prm) {                                               \
        far_t<Sheets, false>(a, prm);                                                             \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_strip_far_t##NAME(AdjointArgs a, Params prm) {                                         \
        far_t<Sheets, true>(a, prm);                                                              \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_far_ext_t##NAME(AdjointArgs a, Params prm) {                                           \
        far_t<Sheets, false, true>(a, prm);                                                       \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_strip_far_ext_t##NAME(AdjointArgs a, Params prm) {                                     \
        far_t<Sheets, true, true>(a, prm);                                                        \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_near_t##NAME(AdjointArgs a, Params prm) {                                              \
        near_t<Sheets, true>(a, prm);                                                             \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_near_source_t##NAME(AdjointArgs a, Params prm) {                                       \
        near_t<Sheets, false>(a, prm);                                                            \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_strip_near_t##NAME(AdjointArgs a, Params prm) {                                        \
        strip_near_t<Sheets>(a, prm);                                                             \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_dense_t##NAME(AdjointArgs a, Params prm) {                                             \
        dense_t<Sheets, true>(a, prm);                                                            \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_dense_source_t##NAME(AdjointArgs a, Params prm) {                                      \
        dense_t<Sheets, false>(a, prm);                                                           \
    }

PF_ADJOINT_ENTRY_POINTS(false, )
PF_ADJOINT_ENTRY_POINTS(true, _sheets)

// One level of the downward pass, the transpose of pf_shift_moments: each node's L (cluster,
// term) pushed into its children's, moved to their centres, in float as the upward pass shifts.
// One thread per node.
extern "C" __global__ void pf_push_t(const unsigned* __restrict__ level,
                                     const int* __restrict__ left, const int* __restrict__ right,
                                     const float4* __restrict__ centre, double* __restrict__ L,
                                     unsigned count) {
    const unsigned q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) {
        return;
    }
    const unsigned a = level[q];
    const float4 ca = centre[a];
    pf::Moments<float> la;
#pragma unroll
    for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
        la.m[i] = static_cast<float>(L[static_cast<size_t>(a) * pf::kExpansionTerms + i]);
    }
    for (const int child : {left[a], right[a]}) {
        const float4 cb = centre[child];
        double* lb = L + static_cast<size_t>(child) * pf::kExpansionTerms;
        const pf::Moments<float> r =
            pf::shift_moments_transposed(make_v3(cb.x - ca.x, cb.y - ca.y, cb.z - ca.z), la);
#pragma unroll
        for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
            lb[i] += r.m[i];
        }
    }
}

// The leaves' panels' shares of their leaf's L, the transpose of pf_leaf_moments: z (panel) +=
// L_leaf . the panel's doublet layer's moments (doublet 1) or its source layer's (0). One thread
// per leaf.
extern "C" __global__ void pf_leaf_t(const unsigned* __restrict__ leaves,
                                     const uint2* __restrict__ range,
                                     const float4* __restrict__ centre,
                                     const PanelRecord* __restrict__ panels,
                                     const float* __restrict__ area, const double* __restrict__ L,
                                     double* __restrict__ z, unsigned count, unsigned doublet) {
    const unsigned q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) {
        return;
    }
    const unsigned a = leaves[q];
    const uint2 r = range[q];
    const float4 cc = centre[a];
    const double* la = L + static_cast<size_t>(a) * pf::kExpansionTerms;
    for (unsigned j = r.x; j < r.y; ++j) {
        const PanelRecord& p = panels[j];
        const float aj = area[j];
        pf::Moments<float> layer = pf::panel_integrals(
            make_v3(p.c[0] - cc.x, p.c[1] - cc.y, p.c[2] - cc.z), v3(p.o0), v3(p.o1), v3(p.o2), aj);
        if (doublet != 0) {
            const float inv = 1.0f / aj;
            layer = pf::doublet_moments(make_v3(p.area[0] * inv, p.area[1] * inv, p.area[2] * inv),
                                        layer);
        }
        double s = 0.0;
#pragma unroll
        for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
            s = fma(la[i], static_cast<double>(layer.m[i]), s);
        }
        z[j] += s;
    }
}

// The transpose of pf_strip_moments: each strip's zw gains SL_a . its row of unit moments for each
// strip cluster a holding it. Grid: clusters; the cluster's strips across the threads.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_strip_moments_t(const uint2* __restrict__ range, const unsigned* __restrict__ table_offset,
                       const float* __restrict__ table, const double* __restrict__ SL,
                       double* __restrict__ zw) {
    const unsigned a = blockIdx.x;
    const uint2 rg = range[a];
    const float* __restrict__ rows =
        table + static_cast<size_t>(table_offset[a]) * pf::kExpansionTerms;
    const double* la = SL + static_cast<size_t>(a) * pf::kExpansionTerms;
    for (unsigned j = rg.x + threadIdx.x; j < rg.y; j += kGroup) {
        const float* r = rows + static_cast<size_t>(j - rg.x) * pf::kExpansionTerms;
        double v = 0.0;
        for (unsigned i = 1; i < pf::kExpansionTerms; ++i) {  // no monopole moment
            v = fma(la[i], static_cast<double>(__ldg(&r[i])), v);
        }
        atomicAdd(&zw[j], v);
    }
}

// The precise path's corrections (pf_correct) transposed: z (panel) += val lambda (row).
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_correct_t(const unsigned* __restrict__ row, const unsigned* __restrict__ offset,
                 const unsigned* __restrict__ col, const double* __restrict__ val,
                 const float* __restrict__ lambda, double* __restrict__ z, unsigned rows) {
    const unsigned q = blockIdx.x * kGroup + threadIdx.x;
    if (q >= rows) {
        return;
    }
    const double l = lambda[row[q]];
    if (l == 0.0) {
        return;
    }
    for (unsigned e = offset[q]; e < offset[q + 1]; ++e) {
        atomicAdd(&z[col[e]], val[e] * l);
    }
}

// The strips' strengths transposed (strip_strengths_transposed): z (panel) gains zw at each strip's
// upper panel and loses it at its lower.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_strip_strengths_t(const double* __restrict__ zw, const unsigned* __restrict__ upper,
                         const unsigned* __restrict__ lower, double* __restrict__ z,
                         unsigned strips) {
    const unsigned w = blockIdx.x * kGroup + threadIdx.x;
    if (w >= strips || zw[w] == 0.0) {
        return;
    }
    atomicAdd(&z[upper[w]], zw[w]);
    if (lower[w] != 0xffffffffu) {
        atomicAdd(&z[lower[w]], -zw[w]);
    }
}

// The sorted panels' sums z into their unknowns' (gather_sorted_transposed in the sorted order):
// y (zeroed with mirror images) at unknown[p], or p without them.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_fold_t(const double* __restrict__ z, const unsigned* __restrict__ unknown,
              double* __restrict__ y, unsigned n) {
    const unsigned p = blockIdx.x * kGroup + threadIdx.x;
    if (p >= n) {
        return;
    }
    if (unknown != nullptr) {
        atomicAdd(&y[unknown[p]], z[p]);
    } else {
        y[p] = z[p];
    }
}

// GMRES's vector (sorted unknowns, double) as the gathers' lambda (float, npad, zero past m).
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_to_lambda(const double* __restrict__ v, float* __restrict__ lambda, unsigned m,
                 unsigned npad) {
    const unsigned i = blockIdx.x * kGroup + threadIdx.x;
    if (i < npad) {
        lambda[i] = i < m ? static_cast<float>(v[i]) : 0.0f;
    }
}

// xr -= sum over c < w of col[c] xc[c], for each of k vectors (stride s in x).
__device__ __forceinline__ void transposed_update(const float* __restrict__ col, unsigned w,
                                                  const float* xc, float* xr, unsigned s,
                                                  unsigned k) {
    float u[32];
#pragma unroll
    for (unsigned c = 0; c < 32; ++c) {
        u[c] = c < w ? col[c] : 0.0f;
    }
    for (unsigned q = 0; q < k; ++q) {
        float acc = xr[q * s];
#pragma unroll
        for (unsigned c = 0; c < 32; ++c) {
            acc = fmaf(-u[c], xc[q * s + min(c, w - 1)], acc);
        }
        xr[q * s] = acc;
    }
}

// z += M^-T v for the active systems' vectors (k of them, sorted unknowns; z zeroed first), the
// transpose of pf_block_solve: each block's core rows of v through U^-T (from the top) and L^-T
// (unit, from the bottom), whose rows are the factors' columns, then back through the row
// permutation into the unknowns, adding as the blocks overlap. One thread block per block, the
// unknowns in shared memory (k s floats, dynamic). Warp 0 solves the diagonal 32 x 32 triangles as
// pf_block_solve does; the updates beyond them take a row per thread, whose 32 entries in the
// triangle's columns are contiguous in memory.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_block_solve_t(BlockArgs b, const unsigned* __restrict__ core_size,
                     const unsigned* __restrict__ unknown, ConstVectors v, Vectors z, unsigned k) {
    extern __shared__ float x[];
    const unsigned blk = blockIdx.x, first = b.offset[blk], s = b.offset[blk + 1] - first;
    const unsigned tid = threadIdx.x, lane = tid % 32;
    const unsigned cs = core_size[blk];
    const float* __restrict__ A = b.factors + b.matrix[blk];
    const unsigned* __restrict__ P = b.panel + first;
    const unsigned* __restrict__ perm = b.perm + first;
    for (unsigned q = tid; q < k * s; q += kGroup) {
        const unsigned i = q % s;
        x[q] = i < cs ? static_cast<float>(v.p[q / s][P[i]]) : 0.0f;
    }
    __syncthreads();
    // U^T, lower triangular: its row r is U's column r, rows 0 to r.
    for (unsigned c0 = 0; c0 < s; c0 += 32) {
        const unsigned w = min(32u, s - c0);
        if (tid < 32) {
            const unsigned r = c0 + min(lane, w - 1);
            float col[32];
#pragma unroll
            for (unsigned c = 0; c < 32; ++c) {
                col[c] = c < lane && lane < w ? A[c0 + c + r * s] : 0.0f;
            }
            const float inv = lane < w ? 1.0f / A[r + r * s] : 0.0f;
            for (unsigned q = 0; q < k; ++q) {
                // Lanes past w (r clamped) take no part: they leave the row to its own lane.
                float xr = lane < w ? x[q * s + r] : 0.0f;
#pragma unroll
                for (unsigned c = 0; c < 32; ++c) {
                    if (lane == c) {
                        xr *= inv;
                    }
                    const float xc = __shfl_sync(0xffffffffu, xr, c);
                    if (lane > c) {
                        xr = fmaf(-col[c], xc, xr);
                    }
                }
                if (lane < w) {
                    x[q * s + r] = xr;
                }
            }
        }
        __syncthreads();
        for (unsigned r = c0 + w + tid; r < s; r += kGroup) {
            transposed_update(A + c0 + static_cast<size_t>(r) * s, w, x + c0, x + r, s, k);
        }
        __syncthreads();
    }
    // L^T, unit upper triangular: its row r is L's column r, rows r + 1 on.
    for (unsigned c0 = (s - 1) / 32 * 32;; c0 -= 32) {
        const unsigned w = min(32u, s - c0);
        if (tid < 32) {
            const unsigned r = c0 + min(lane, w - 1);
            float col[32];
#pragma unroll
            for (unsigned c = 0; c < 32; ++c) {
                col[c] = c > lane && c < w ? A[c0 + c + r * s] : 0.0f;
            }
            for (unsigned q = 0; q < k; ++q) {
                float xr = lane < w ? x[q * s + r] : 0.0f;
#pragma unroll
                for (int c = 31; c >= 0; --c) {
                    const float xc = __shfl_sync(0xffffffffu, xr, c);
                    if (lane < static_cast<unsigned>(c)) {
                        xr = fmaf(-col[c], xc, xr);
                    }
                }
                if (lane < w) {
                    x[q * s + r] = xr;
                }
            }
        }
        __syncthreads();
        for (unsigned r = tid; r < c0; r += kGroup) {
            transposed_update(A + c0 + static_cast<size_t>(r) * s, w, x + c0, x + r, s, k);
        }
        __syncthreads();
        if (c0 == 0) {
            break;
        }
    }
    for (unsigned q = tid; q < k * s; q += kGroup) {
        const unsigned p = P[perm[q % s]];
        atomicAdd(&z.p[q / s][unknown != nullptr ? unknown[p] : p], static_cast<double>(x[q]));
    }
}
