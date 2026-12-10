// Metal compute kernels for gradients' flow-field terms: Backend::velocity_transposed, and
// Backend::shape's for the velocity at thin sheets' centroids (AdjointSeeds::g) and at field
// points. Compiled after shape.metal in the same source, with Neumann rows compiled in (kSheets).
//
// Both walk the tree as pf_velocity_tree does, a SIMD-group per group of 32 sorted points, with its
// decisions, and take each term where it evaluates one: its transpose (pf_field_t) or its shape
// derivatives (pf_field_shape). The velocity w . grad (mu Omega - sigma S) at a point with weight
// w is an operators' Neumann row's term with q = w and lambda = -1 (theirs being sigma S -
// mu Omega), so shape.metal's pair functions serve. The flow field has no interaction lists to
// turn around, so the walk adds into the clusters' adjoint expansions and the panels' and strips'
// sums with atomics, the SIMD-group's lanes summed first: unlike the operators' passes, their sums
// are not in a fixed order, and may differ between runs by their rounding.

constant constexpr uint kTop = pf::kExpansionExt - pf::kExpansionTerms;  // order p + 1's terms

// The SIMD-group's sum of v, added into *out.
inline void add_sum(device metal::atomic_float* out, float v, uint lane) {
    const float s = metal::simd_sum(v);
    if (lane == 0 && s != 0.0f) {
        metal::atomic_fetch_add_explicit(out, s, metal::memory_order_relaxed);
    }
}

// The SIMD-group's sums of weight times ak's terms, added into out.
inline void add_expansion(device metal::atomic_float* out, thread const pf::Taylor<float>& ak,
                          float weight, uint lane) {
    for (uint k = 0; k < pf::kExpansionTerms; ++k) {
        add_sum(out + k, weight * ak.a[k], lane);
    }
}

// The same to order p + 1 (pf_field_shape's): those to order p into out, and those of order p + 1
// into top.
inline void add_expansion(device metal::atomic_float* out, device metal::atomic_float* top,
                          thread const pf::TaylorExt<float>& ak, float weight, uint lane) {
    for (uint k = 0; k < pf::kExpansionTerms; ++k) {
        add_sum(out + k, weight * ak.a[k], lane);
    }
    for (uint k = pf::kExpansionTerms; k < pf::kExpansionExt; ++k) {
        add_sum(top + (k - pf::kExpansionTerms), weight * ak.a[k], lane);
    }
}

// The walk. The points (as pf_velocity_tree's, stride prm.stride) weigh the velocity by w (zero at
// the padding); self holds the sorted panel whose centroid a point is (its own terms the host's),
// or -1. Into L and SL, the clusters' and strip clusters' adjoint expansions (pf_field_shape: after
// prm.nodes and prm.strip_nodes of those, their terms of order p + 1, kExpansionExt -
// kExpansionTerms each, for the clusters' centres); pf_field_t: into o0,
// o1 and o2, per panel w . grad Omega_j and w . grad S_j summed over the points, and per strip
// w . its velocity per unit strength; pf_field_shape: into o0 and o1, per panel d/dv_k (9) and
// per strip d/da and d/db (6), and per sorted point into gx, d/dx and the strips' terms' moments
// about their own points (3 each, float-float).
template <bool Shape>
inline void field_walk(device const PanelRecord* panels, device const float* points,
                       device const float* mu, device const float* sigma, device const float* sw,
                       device const StripRecord* strips, device const float* area,
                       constant Params& prm, device const float4* centre, device const int* left,
                       device const int* right, device const uint2* range,
                       device const float* moments, device const uchar* parts_of,
                       device const float4* strip_centre, device const int2* strip_child,
                       device const uint2* strip_range, device const float* strip_moments,
                       device const float4* w, device const int* self_of,
                       device metal::atomic_float* L, device metal::atomic_float* SL,
                       device metal::atomic_float* o0, device metal::atomic_float* o1,
                       device metal::atomic_float* o2, device float2* gx, uint lid, uint tg,
                       uint tgs) {
    const uint wq = lid / 32, lane = lid % 32;
    const uint i = (wq * tgs + tg) * 32 + lane, S = prm.stride;  // as pf_velocity_tree
    if (i >= S) {
        return;  // S is a multiple of kTreeGroup: whole SIMD-groups return
    }
    const float4 w4 = w[i];
    const bool live = metal::any(w4.xyz != 0.0f);
    if (!metal::simd_any(live)) {
        return;
    }
    const float3 th = float3(points[i], points[S + i], points[2 * S + i]);
    const float3 tl = float3(points[3 * S + i], points[4 * S + i], points[5 * S + i]);
    Target t;
    t.t = th;
    t.tl = tl;
    t.q = w4.xyz;
    t.neumann = true;
    t.far_scale = 1.0f;
    // The balls about the SIMD-group's points, b, and about the part of them this lane's is in, p.
    float4 b, p;
    const uint mine = parts_of[i], parts = metal::simd_max(mine) + 1;
    for (uint q = 0; q <= parts; ++q) {
        const bool in = q == parts || q == mine;
        const float3 lo = metal::simd_min(in ? th : float3(INFINITY));
        const float3 hi = metal::simd_max(in ? th : float3(-INFINITY));
        const float3 c = 0.5f * (lo + hi);
        const float r = metal::sqrt(metal::simd_max(in ? metal::distance_squared(th, c) : 0.0f));
        if (q == parts) {
            b = float4(c, r);
        } else if (q == mine) {
            p = float4(c, r);
        }
    }
    const float lam = Shape ? -1.0f : 1.0f;
    const float lw = live ? lam : 0.0f;  // this lane's weight in the expansions
    const int self = Shape ? self_of[i] : -1;
    Sums9 s;
    for (uint c = 0; c < 9; ++c) {
        s.acc[c] = float2(0.0f);
    }
    s.st = s.sq = s.sm = float3(0.0f);
    s.count = 0;
    int stack[64];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = centre[a];
        if (cr.w <= prm.theta * (metal::distance(cr.xyz, b.xyz) - b.w) ||
            metal::simd_all(cr.w <= prm.theta * (metal::distance(cr.xyz, p.xyz) - p.w))) {
            const float3 r = th - cr.xyz;
            const float inv_r = metal::precise::rsqrt(metal::dot(r, r));
            if (Shape) {
                add_expansion(L + uint(a) * pf::kExpansionTerms,
                              L + prm.nodes * pf::kExpansionTerms + uint(a) * kTop,
                              pf::taylor_derivative_ext(v3(r), inv_r, v3(t.q)), lw, lane);
            } else {
                add_expansion(L + uint(a) * pf::kExpansionTerms,
                              pf::taylor_derivative(v3(r), inv_r, v3(t.q)), lw, lane);
            }
            if (Shape && live) {
                target_cluster(s.st, s.sq, t, cr, moments + uint(a) * pf::kExpansionTerms, lam);
                counted(s);
            }
        } else if (left[a] < 0) {
            const uint2 rg = range[a];
            for (uint j = rg.x; j < rg.y; ++j) {
                device const PanelRecord& pj = panels[j];
                const float aj = area[j];
                if (Shape) {
                    const float mj = mu[j], sj = sigma[j];
                    if (mj == 0.0f && sj == 0.0f) {
                        continue;
                    }
                    float3 g0 = float3(0.0f), g1 = float3(0.0f), g2 = float3(0.0f);
                    if (live && int(j) != self) {
                        target_panel(s, t, ~0u, j, pj, aj, mj, sj, lam);
                        const float3 rr = th - f3(pj.c);
                        const bool near = metal::dot(rr, rr) <= pj.far2;
                        const pf::VertexGrad<D1> v = vertex_terms<D1>(pj, t, rr, t.q, aj, near, mj,
                                                                      sj);
                        g0 = tangent3(v.v0) * lam, g1 = tangent3(v.v1) * lam;
                        g2 = tangent3(v.v2) * lam;
                    }
                    const float g[9] = {g0.x, g0.y, g0.z, g1.x, g1.y, g1.z, g2.x, g2.y, g2.z};
                    for (uint k = 0; k < 9; ++k) {
                        add_sum(o0 + 9 * j + k, g[k], lane);
                    }
                } else {
                    // As pf_velocity_tree: the exact kernels in the near field, else point forms.
                    float kd = 0.0f, ks = 0.0f;
                    if (live) {
                        const V3<float> q = v3(t.q), av = v3(pj.area);
                        const float3 rr = th - f3(pj.c);
                        if (metal::dot(rr, rr) <= pj.far2) {
                            const Corners cn = corners(pj, offset(th, tl, pj));
                            kd = pf::dot(q, pf::solid_angle_grad_d(cn.d0, cn.d1, cn.d2));
                            ks = pf::dot(q, pf::source_doublet_d(cn.d0, cn.d1, cn.d2,
                                                                 av * (1.0f / aj), av)
                                                .source_grad);
                        } else {
                            const V3<float> c = v3(pj.c), tv = v3(th);
                            kd = pf::dot(q, pf::solid_angle_grad_far(tv, c, av));
                            ks = pf::dot(q, pf::source_grad_far(tv, c, aj));
                        }
                    }
                    add_sum(o0 + j, kd, lane);
                    add_sum(o1 + j, ks, lane);
                }
            }
        } else {
            stack[top++] = right[a];
            stack[top++] = left[a];
        }
    }
    // The strips' tree likewise, far from the ray from a cluster's centre along the wake.
    const Frame f = frame(prm);
    const V3<float> e = v3(prm.dir);
    top = prm.strip_nodes > 0 ? 1 : 0;
    stack[0] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = strip_centre[a];
        const float3 vb = b.xyz - cr.xyz, vp = p.xyz - cr.xyz;
        const float ub = metal::dot(vb, f.e), up = metal::dot(vp, f.e);
        const float db = metal::length(ub > 0.0f ? vb - f.e * ub : vb);
        const float dp = metal::length(up > 0.0f ? vp - f.e * up : vp);
        if (cr.w <= prm.strip_theta * (db - b.w) ||
            metal::simd_all(cr.w <= prm.strip_theta * (dp - p.w))) {
            const float3 rw = th - cr.xyz;
            const float inv_r = metal::precise::rsqrt(metal::dot(rw, rw));
            if (Shape) {
                pf::TaylorExt<float> ak =
                    pf::strip_taylor_derivative_ext(f.to(rw), inv_r, f.to(t.q));
                ak.a[0] = 0.0f;  // no monopole moment
                add_expansion(SL + uint(a) * pf::kExpansionTerms,
                              SL + prm.strip_nodes * pf::kExpansionTerms + uint(a) * kTop, ak, lw,
                              lane);
            } else {
                pf::Taylor<float> ak = pf::strip_taylor_derivative(f.to(rw), inv_r, f.to(t.q));
                ak.a[0] = 0.0f;  // no monopole moment
                add_expansion(SL + uint(a) * pf::kExpansionTerms, ak, lw, lane);
            }
            if (Shape && live) {
                target_strip_cluster(s.st, s.sq, s.sm, t, f, cr,
                                     strip_moments + uint(a) * pf::kExpansionTerms, lam);
                counted(s);
            }
        } else if (strip_child[a].x < 0) {
            const uint2 rg = strip_range[a];
            for (uint k = rg.x; k < rg.y; ++k) {
                device const StripRecord& rec = strips[k];
                if (Shape) {
                    const float sv = sw[k];
                    if (sv == 0.0f) {
                        continue;
                    }
                    float3 ga = float3(0.0f), gb = float3(0.0f);
                    if (live) {
                        target_strip(s.st, s.sq, s.sm, t, rec, e, -lam * sv);
                        counted(s);
                        strip_pair(ga, gb, t, rec, e, -lam * sv);
                    }
                    const float g[6] = {ga.x, ga.y, ga.z, gb.x, gb.y, gb.z};
                    for (uint c = 0; c < 6; ++c) {
                        add_sum(o1 + 6 * k + c, g[c], lane);
                    }
                } else {
                    float v = 0.0f;
                    if (live) {
                        const V3<float> da = v3((f3(rec.a) - th) + (f3(rec.a_lo) - tl));
                        v = pf::dot(v3(t.q), pf::solid_angle_strip_grad_r(da, v3(f3(rec.l)), e));
                    }
                    add_sum(o2 + k, v, lane);
                }
            }
        } else {
            stack[top++] = strip_child[a].y;
            stack[top++] = strip_child[a].x;
        }
    }
    if (Shape) {
        flush(s);
        for (uint c = 0; c < 3; ++c) {
            gx[6 * i + c] = s.acc[c];
            gx[6 * i + 3 + c] = s.acc[6 + c];
        }
    }
}

// The two kernels' arguments (buffers as pf_velocity_tree's, then the walk's own from 23).
#define PF_FIELD_ARGUMENTS                                                                         \
    device const PanelRecord* panels [[buffer(0)]],                                                \
    device const float* points [[buffer(1)]],                                                      \
    device const float* mu [[buffer(2)]],                                                          \
    device const float* sigma [[buffer(3)]],                                                       \
    device const float* sw [[buffer(4)]],                                                          \
    device const StripRecord* strips [[buffer(5)]],                                                \
    device const float* area [[buffer(6)]],                                                        \
    constant Params& prm [[buffer(8)]],                                                            \
    device const float4* centre [[buffer(9)]],                                                     \
    device const int* left [[buffer(10)]],                                                         \
    device const int* right [[buffer(11)]],                                                        \
    device const uint2* range [[buffer(12)]],                                                      \
    device const float* moments [[buffer(14)]],                                                    \
    device const uchar* parts_of [[buffer(18)]],                                                   \
    device const float4* strip_centre [[buffer(19)]],                                              \
    device const int2* strip_child [[buffer(20)]],                                                 \
    device const uint2* strip_range [[buffer(21)]],                                                \
    device const float* strip_moments [[buffer(22)]],                                              \
    device const float4* w [[buffer(23)]],                                                         \
    device const int* self_of [[buffer(24)]],                                                      \
    device metal::atomic_float* L [[buffer(25)]],                                                  \
    device metal::atomic_float* SL [[buffer(26)]],                                                 \
    device metal::atomic_float* o0 [[buffer(27)]],                                                 \
    device metal::atomic_float* o1 [[buffer(28)]],                                                 \
    device metal::atomic_float* o2 [[buffer(29)]],                                                 \
    device float2* gx [[buffer(30)]],                                                              \
    uint lid [[thread_index_in_threadgroup]],                                                      \
    uint tg [[threadgroup_position_in_grid]],                                                      \
    uint tgs [[threadgroups_per_grid]]

kernel void pf_field_t(PF_FIELD_ARGUMENTS) {
    field_walk<false>(panels, points, mu, sigma, sw, strips, area, prm, centre, left, right, range,
                      moments, parts_of, strip_centre, strip_child, strip_range, strip_moments, w,
                      self_of, L, SL, o0, o1, o2, gx, lid, tg, tgs);
}

kernel void pf_field_shape(PF_FIELD_ARGUMENTS) {
    field_walk<true>(panels, points, mu, sigma, sw, strips, area, prm, centre, left, right, range,
                     moments, parts_of, strip_centre, strip_child, strip_range, strip_moments, w,
                     self_of, L, SL, o0, o1, o2, gx, lid, tg, tgs);
}
