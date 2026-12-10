// CUDA kernels for gradients' flow-field terms: Backend::velocity_transposed, and Backend::shape's
// for the velocity at thin sheets' centroids (AdjointSeeds::g) and at field points. Included at
// the end of kernels.cu, after shape.cu.
//
// Both walk the tree as pf_velocity_tree does, a warp per group of 32 sorted points, with its
// decisions, and take each term where it evaluates one: its transpose (pf_field_t) or its shape
// derivatives (pf_field_shape). The velocity w . grad (mu Omega - sigma S) at a point with weight
// w is an operators' Neumann row's term with q = w and lambda = -1 (theirs being sigma S -
// mu Omega), so shape.cu's pair functions serve. The walk adds into the clusters' adjoint
// expansions and the panels' and strips' sums atomically, the warp's lanes summed first.

// What the field's kernels add into, as cuda_backend.cpp passes it.
struct FieldAdjoint {
    const float4* w;  // per sorted point: its weight (zero for padding)
    const int* self;  // pf_field_shape: per sorted point, the sorted panel whose centroid it is
                      // (its own terms the host's), or -1
    double* L;        // per cluster: lam times the weights' terms of its expansion
    double* SL;       // per strip cluster, likewise
    double* zm;       // pf_field_t: per panel, w . grad Omega_j summed over the points
    double* zs;       //   and w . grad S_j
    double* zw;       //   per strip, w . its velocity per unit strength
    double* gv;       // pf_field_shape: per panel, d/dv_k (9)
    double* gs;       //   per strip, d/da and d/db (6)
    double* gt;       //   at self's targets (rows of npad, as shape_targets'): d/dx, and the
                      //   strips' terms' moments in rows 6 to 8
    double* gx;       //   per sorted point without self: d/dx, then the strips' moments (6)
    unsigned npad;
    float lam;  // 1 (pf_field_t) or -1 (pf_field_shape)
    double* T;  // pf_field_shape: per cluster, the terms of order p + 1 of its expansion (kTop)
    double* ST; //   per strip cluster, likewise
};

namespace {

constexpr unsigned kTail = pf::kExpansionTerms - 32;

// The warp's sums of acc (term l of 32) and tail (the terms past), added into out.
__device__ __forceinline__ void add_expansion(double* out, float (&acc)[32],
                                              const float (&tail)[kTail], unsigned lane) {
    const float s = reduce_scatter(acc, lane);
    if (s != 0.0f) {
        atomicAdd(&out[lane], static_cast<double>(s));
    }
#pragma unroll
    for (unsigned k = 0; k < kTail; ++k) {
        const float v = warp_sum(tail[k]);
        if (lane == k && v != 0.0f) {
            atomicAdd(&out[32 + k], static_cast<double>(v));
        }
    }
}

// The same to order p + 1 (pf_field_shape's): ak's terms times lw, those to order p into out and
// those of order p + 1 into top.
__device__ __forceinline__ void add_expansion_ext(double* out, double* top,
                                                  const pf::TaylorExt<float>& ak, float lw,
                                                  unsigned lane) {
    float acc[32];
#pragma unroll
    for (unsigned k = 0; k < 32; ++k) {
        acc[k] = lw * ak.a[k];
    }
    const float s = reduce_scatter(acc, lane);
    if (s != 0.0f) {
        atomicAdd(&out[lane], static_cast<double>(s));
    }
#pragma unroll
    for (unsigned k = 32; k < pf::kExpansionExt; ++k) {  // by warp sums, as far_t's
        const float v = warp_sum(lw * ak.a[k]);
        if (lane == k - 32 && v != 0.0f) {
            atomicAdd(k < pf::kExpansionTerms ? &out[k] : &top[k - pf::kExpansionTerms],
                      static_cast<double>(v));
        }
    }
}

// The warp's sum of v, added into *out.
__device__ __forceinline__ void add_sum(double* out, float v, unsigned lane) {
    const float s = warp_sum(v);
    if (lane == 0 && s != 0.0f) {
        atomicAdd(out, static_cast<double>(s));
    }
}

template <bool Shape>
__device__ __forceinline__ void field_walk(const PanelRecord* __restrict__ panels,
                                           const float* __restrict__ mu,
                                           const float* __restrict__ sigma,
                                           const float* __restrict__ sw,
                                           const StripRecord* __restrict__ strips,
                                           const Params& prm, const FieldArgs& fa,
                                           const FieldAdjoint& fx) {
    const unsigned group = threadIdx.x / 32 * gridDim.x + blockIdx.x;  // as pf_velocity_tree
    const unsigned lane = threadIdx.x % 32, i = group * 32 + lane, S = fa.stride;
    if (i >= S) {
        return;  // S is a multiple of 32: whole warps return
    }
    const float4 w4 = fx.w[i];
    const bool live = w4.x != 0.0f || w4.y != 0.0f || w4.z != 0.0f;
    if (!__any_sync(0xffffffffu, live)) {
        return;
    }
    Target tg{};
    tg.x = fa.points[i], tg.y = fa.points[S + i], tg.z = fa.points[2 * S + i];
    tg.xl = fa.points[3 * S + i], tg.yl = fa.points[4 * S + i], tg.zl = fa.points[5 * S + i];
    tg.q = make_v3(w4.x, w4.y, w4.z);
    tg.neumann = true;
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
    const int self = Shape && fx.self != nullptr ? fx.self[i] : -1;
    Sums9 s;
#pragma unroll
    for (unsigned c = 0; c < 9; ++c) {
        s.acc[c] = 0.0;
    }
    s.st = s.sq = s.sm = make_v3(0.0f, 0.0f, 0.0f);
    s.count = 0;
    const float lw = live ? fx.lam : 0.0f;  // this lane's weight in the expansions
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
            const float rx = tg.x - cr.x, ry = tg.y - cr.y, rz = tg.z - cr.z;
            const V3<float> r = make_v3(rx, ry, rz);
            const float inv_r = rsqrtf(fmaf(rx, rx, fmaf(ry, ry, rz * rz)));
            if constexpr (Shape) {
                add_expansion_ext(fx.L + static_cast<size_t>(a) * pf::kExpansionTerms,
                                  fx.T + static_cast<size_t>(a) * kTop,
                                  pf::taylor_derivative_ext(r, inv_r, tg.q), lw, lane);
            } else {
                const pf::Taylor<float> ak = pf::taylor_derivative(r, inv_r, tg.q);
                float acc[32], tail[kTail];
#pragma unroll
                for (unsigned k = 0; k < 32; ++k) {
                    acc[k] = lw * ak.a[k];
                }
#pragma unroll
                for (unsigned k = 0; k < kTail; ++k) {
                    tail[k] = lw * ak.a[32 + k];
                }
                add_expansion(fx.L + static_cast<size_t>(a) * pf::kExpansionTerms, acc, tail,
                              lane);
            }
            if constexpr (Shape) {
                if (live) {
                    target_cluster<true>(
                        s, tg, cr, fa.moments + static_cast<size_t>(a) * pf::kExpansionTerms,
                        -1.0f);
                    s.counted();
                }
            }
        } else if (__ldg(&fa.left[a]) < 0) {
            const uint2 rg = __ldg(&fa.range[a]);
            for (unsigned j = rg.x; j < rg.y; ++j) {
                const PanelRecord& pj = panels[j];
                if constexpr (Shape) {
                    const float mj = __ldg(&mu[j]), sj = __ldg(&sigma[j]);
                    if (mj == 0.0f && sj == 0.0f) {
                        continue;
                    }
                    const float4 c4 = make_float4(pj.c[0], pj.c[1], pj.c[2], pj.far2);
                    const float4 a4 =
                        make_float4(pj.area[0], pj.area[1], pj.area[2], __ldg(&fa.area[j]));
                    VertexSums v;
                    v.clear();
                    if (live && static_cast<int>(j) != self) {
                        panel_terms<true>(s, tg, j, panels, c4, a4, mj, sj, -1.0f);
                        s.counted();
                        source_pair<true>(v, tg, panels, j, c4, a4, mj, sj, -1.0f);
                    }
                    const pf::VertexGrad<float> g = v.total(pj);
                    const float gk[9] = {g.v0.x, g.v0.y, g.v0.z, g.v1.x, g.v1.y,
                                         g.v1.z, g.v2.x, g.v2.y, g.v2.z};
#pragma unroll
                    for (unsigned k = 0; k < 9; ++k) {
                        add_sum(&fx.gv[static_cast<size_t>(j) * 9 + k], gk[k], lane);
                    }
                } else {
                    // As pf_velocity_tree: the point forms, or the exact kernels in the near field.
                    const V3<float> c = v3(pj.c), r = t - c;
                    float kd = 0.0f, ks = 0.0f;
                    if (live) {
                        kd = pf::dot(tg.q, pf::solid_angle_grad_far(t, c, v3(pj.area)));
                        ks = pf::dot(tg.q, pf::source_grad_far(t, c, __ldg(&fa.area[j])));
                    }
                    const bool is_near = live && pf::dot(r, r) <= pj.far2;
                    if (__any_sync(0xffffffffu, is_near)) {
                        if (is_near) {
                            kd = near_doublet_qv(panels, j, tg.x, tg.y, tg.z, tg.xl, tg.yl, tg.zl,
                                                 tg.q.x, tg.q.y, tg.q.z);
                            ks = near_source_qv(panels, j, ~0u, tg.x, tg.y, tg.z, tg.xl, tg.yl,
                                                tg.zl, tg.q.x, tg.q.y, tg.q.z);
                        }
                    }
                    add_sum(&fx.zm[j], kd, lane);
                    add_sum(&fx.zs[j], ks, lane);
                }
            }
        } else {
            stack[top++] = __ldg(&fa.right[a]);
            stack[top++] = __ldg(&fa.left[a]);
        }
    }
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
            const V3<float> r = to_frame(f, rx, ry, rz), q = to_frame(f, tg.q.x, tg.q.y, tg.q.z);
            const float inv_r = rsqrtf(fmaf(rx, rx, fmaf(ry, ry, rz * rz)));
            if constexpr (Shape) {
                pf::TaylorExt<float> ak = pf::strip_taylor_derivative_ext(r, inv_r, q);
                ak.a[0] = 0.0f;  // no monopole moment
                add_expansion_ext(fx.SL + static_cast<size_t>(a) * pf::kExpansionTerms,
                                  fx.ST + static_cast<size_t>(a) * kTop, ak, lw, lane);
            } else {
                pf::Taylor<float> ak = pf::strip_taylor_derivative(r, inv_r, q);
                ak.a[0] = 0.0f;  // no monopole moment
                float acc[32], tail[kTail];
#pragma unroll
                for (unsigned k = 0; k < 32; ++k) {
                    acc[k] = lw * ak.a[k];
                }
#pragma unroll
                for (unsigned k = 0; k < kTail; ++k) {
                    tail[k] = lw * ak.a[32 + k];
                }
                add_expansion(fx.SL + static_cast<size_t>(a) * pf::kExpansionTerms, acc, tail,
                              lane);
            }
            if constexpr (Shape) {
                if (live) {
                    target_strip_cluster<true>(
                        s, tg, frame(f), cr,
                        fa.strip_moments + static_cast<size_t>(a) * pf::kExpansionTerms, -1.0f);
                    s.counted();
                }
            }
        } else if (__ldg(&fa.strip_child[a]).x < 0) {
            const uint2 rg = __ldg(&fa.strip_range[a]);
            for (unsigned w = rg.x; w < rg.y; ++w) {
                const StripRecord& rec = strips[w];
                if constexpr (Shape) {
                    const float sv = __ldg(&sw[w]);
                    if (sv == 0.0f) {
                        continue;
                    }
                    V3<float> ga = make_v3(0.0f, 0.0f, 0.0f), gb = ga;
                    if (live) {
                        target_strip<true>(s, tg, rec, e, sv);
                        s.counted();
                        strip_pair<true>(ga, gb, tg, rec, e, sv);
                    }
                    const float gk[6] = {ga.x, ga.y, ga.z, gb.x, gb.y, gb.z};
#pragma unroll
                    for (unsigned k = 0; k < 6; ++k) {
                        add_sum(&fx.gs[static_cast<size_t>(w) * 6 + k], gk[k], lane);
                    }
                } else {
                    const V3<float> da = make_v3((rec.a[0] - tg.x) + (rec.a_lo[0] - tg.xl),
                                                 (rec.a[1] - tg.y) + (rec.a_lo[1] - tg.yl),
                                                 (rec.a[2] - tg.z) + (rec.a_lo[2] - tg.zl));
                    const float k =
                        live ? pf::dot(tg.q, pf::solid_angle_strip_grad_r(da, v3(rec.l), e))
                             : 0.0f;
                    add_sum(&fx.zw[w], k, lane);
                }
            }
        } else {
            const int2 ch = __ldg(&fa.strip_child[a]);
            stack[top++] = ch.y;
            stack[top++] = ch.x;
        }
    }
    if constexpr (Shape) {
        s.flush();
        if (self >= 0) {
            if (live) {
#pragma unroll
                for (unsigned c = 0; c < 3; ++c) {
                    atomicAdd(&fx.gt[c * fx.npad + static_cast<unsigned>(self)], s.acc[c]);
                    atomicAdd(&fx.gt[(6 + c) * fx.npad + static_cast<unsigned>(self)],
                              s.acc[6 + c]);
                }
            }
        } else if (fx.gx != nullptr) {  // not the sheets' padding
#pragma unroll
            for (unsigned c = 0; c < 3; ++c) {
                fx.gx[6 * static_cast<size_t>(i) + c] = s.acc[c];
                fx.gx[6 * static_cast<size_t>(i) + 3 + c] = s.acc[6 + c];
            }
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kGroup)
    pf_field_t(const PanelRecord* panels, const StripRecord* strips, Params prm, FieldArgs fa,
               FieldAdjoint fx) {
    field_walk<false>(panels, nullptr, nullptr, nullptr, strips, prm, fa, fx);
}

extern "C" __global__ void __launch_bounds__(kGroup)
    pf_field_shape(const PanelRecord* panels, const float* mu, const float* sigma,
                   const float* sw, const StripRecord* strips, Params prm, FieldArgs fa,
                   FieldAdjoint fx) {
    field_walk<true>(panels, mu, sigma, sw, strips, prm, fa, fx);
}
