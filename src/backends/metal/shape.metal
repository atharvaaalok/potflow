// Metal compute kernels for gradients' shape derivatives (Backend::shape) of the operators' terms,
// lambda^T (S sigma - A mu), with respect to the targets, the panels' vertices and the wake
// strips' ends: compiled after adjoint.metal in the same source.
//
// Each term is differentiated as the operators' kernels evaluate it, pair by pair: the same lists,
// the same choice of exact kernel or point form. Dirichlet rows take closed forms (the gradient
// kernels for targets, kernels/shape.hpp for vertices); Neumann rows take dual numbers through the
// kernels themselves, in the pipelines with them compiled in. The targets' side gathers each
// target's sources as the operators do, a thread per target; the sources' side gathers the
// groups listing each leaf or strip as their transposes do (adjoint.metal), a SIMD-group per
// chunk. Neither needs atomics. A target's own panel is left out (its terms are the host's).

using D6 = pf::Dual<float, 6>;
using D9 = pf::Dual<float, 9>;

template <class T>
inline V3<T> fixed3(V3<float> x) {
    return make_v3(T::fixed(x.x), T::fixed(x.y), T::fixed(x.z));
}
// x as variables first, first + 1, first + 2.
template <class T>
inline V3<T> variable3(V3<float> x, int first) {
    return make_v3(T::variable(x.x, first), T::variable(x.y, first + 1),
                   T::variable(x.z, first + 2));
}
template <class T>
inline float3 derivative3(T x, int first) {
    return float3(x.d[first], x.d[first + 1], x.d[first + 2]);
}
inline float3 to3(V3<float> v) { return float3(v.x, v.y, v.z); }

// A Neumann row's kernels from a panel whose vertices are at o0, o1, o2 from its reference point,
// the target at dd from it: the derivatives along q of the doublet's and (source) the source's,
// the exact kernels if near, else the point forms, as near_doublet, near_source, dipole and
// point_source evaluate them.
template <class T>
struct PairT {
    T doublet, source;
};

template <class T>
inline PairT<T> neumann_pair(V3<T> dd, V3<T> q, V3<T> o0, V3<T> o1, V3<T> o2, bool near,
                             bool source) {
    const V3<T> area = pf::cross(o1 - o0, o2 - o0) * T(0.5f);
    const V3<T> r = dd - (o0 + o1 + o2) * (T(1.0f) / T(3.0f));
    const V3<T> d0 = o0 - dd, d1 = o1 - dd, d2 = o2 - dd;
    const T inv = pf::pf_rsqrt(pf::dot(r, r));
    const T inv3 = inv * inv * inv;
    PairT<T> k;
    if (near) {
        k.doublet = pf::dot(q, pf::solid_angle_grad_d(d0, d1, d2));
    } else {
        k.doublet =
            (pf::dot(q, area) - T(3.0f) * pf::dot(area, r) * pf::dot(q, r) * (inv * inv)) * inv3;
    }
    k.source = T(0.0f);
    if (source) {
        const T inv_a = pf::pf_rsqrt(pf::dot(area, area));
        if (near) {
            k.source =
                pf::dot(q, pf::source_doublet_d(d0, d1, d2, area * inv_a, area).source_grad);
        } else {
            k.source = T(0.0f) - pf::dot(area, area) * inv_a * pf::dot(q, r) * inv3;
        }
    }
    return k;
}

// ---- The targets' side: d/dt (st), d/dq at Neumann rows (sq), and the strips' terms' moments
// about their own points (sm, for the wake direction's derivative), times lambda.

// Float partial sums of the nine components, added into float-float ones every kTile terms.
struct Sums9 {
    float2 acc[9];
    float3 st, sq, sm;
    uint count;
};

inline void flush(thread Sums9& s) {
    const float p[9] = {s.st.x, s.st.y, s.st.z, s.sq.x, s.sq.y, s.sq.z, s.sm.x, s.sm.y, s.sm.z};
    for (uint c = 0; c < 9; ++c) {
        s.acc[c] = add_ff(s.acc[c], p[c]);
    }
    s.st = s.sq = s.sm = float3(0.0f);
    s.count = 0;
}

inline void counted(thread Sums9& s) {
    if (++s.count == kTile) {
        flush(s);
    }
}

// A Neumann row's term from a source is q . G(t), G the gradient of the source's potential: so
// d/dq is G, and d/dt is H q (H = grad G, symmetric), G's derivative along q, which a dual number
// with q its one tangent gives with G (D1 below, where the D6 of t and q would cost several times
// more).
using D1 = pf::Dual<float, 1>;

// x moving along v.
inline V3<D1> along(float3 x, float3 v) {
    V3<D1> r = fixed3<D1>(v3(x));
    r.x.d[0] = v.x, r.y.d[0] = v.y, r.z.d[0] = v.z;
    return r;
}
inline float3 value3(V3<D1> g) { return float3(g.x.v, g.y.v, g.z.v); }
inline float3 tangent3(V3<D1> g) { return float3(g.x.d[0], g.y.d[0], g.z.d[0]); }

// Panel j's term at target i (its area aj as the operators take it).
inline void target_panel(thread Sums9& s, Target t, uint i, uint j, device const PanelRecord& p,
                         float aj, float mu, float sigma, float lam) {
    if (j == i || (mu == 0.0f && sigma == 0.0f)) {
        return;
    }
    counted(s);
    const float3 r = t.t - f3(p.c);
    const float r2 = metal::dot(r, r);
    const bool near = r2 <= p.far2 * t.far_scale;
    const float3 a = f3(p.area);
    if (kSheets && t.neumann) {
        const V3<D1> rv = along(r, t.q);
        const D1 inv = pf::pf_rsqrt(pf::dot(rv, rv));
        const D1 inv3 = inv * inv * inv;
        const V3<D1> av = fixed3<D1>(v3(a));
        V3<D1> gd = av * inv3 - rv * (D1(3.0f) * pf::dot(av, rv) * inv3 * inv * inv);
        V3<D1> gs = rv * (D1(-aj) * inv3);
        if (metal::simd_any(near)) {
            if (near) {
                // The vertices relative to the target, which moves along q.
                const float3 dd = offset(t.t, t.tl, p);
                const V3<D1> d0 = along(f3(p.o0) - dd, -t.q), d1 = along(f3(p.o1) - dd, -t.q),
                             d2 = along(f3(p.o2) - dd, -t.q);
                gd = pf::solid_angle_grad_d(d0, d1, d2);
                if (sigma != 0.0f) {
                    gs = pf::source_doublet_d(d0, d1, d2, fixed3<D1>(v3(a) * (1.0f / aj)),
                                              fixed3<D1>(v3(a)))
                             .source_grad;
                }
            }
        }
        const V3<D1> g = gs * D1(sigma) - gd * D1(mu);
        s.st += tangent3(g) * lam;
        s.sq += value3(g) * lam;
        return;
    }
    const float inv = metal::fast::rsqrt(r2);
    const float inv3 = inv * inv * inv;
    float3 gd = a * inv3 - r * (3.0f * metal::dot(a, r) * inv3 * inv * inv);
    float3 gs = r * (-aj * inv3);
    if (metal::simd_any(near)) {
        if (near) {
            const Corners k = corners(p, offset(t.t, t.tl, p));
            gd = to3(pf::solid_angle_grad_d(k.d0, k.d1, k.d2));
            if (sigma != 0.0f) {
                gs = to3(pf::source_doublet_d(k.d0, k.d1, k.d2, v3(a) * (1.0f / aj), v3(a))
                             .source_grad);
            }
        }
    }
    s.st += (gs * sigma - gd * mu) * lam;
}

// Cluster c's expansion, m the flow field's moments (A mu's less S sigma's).
inline void target_cluster(thread float3& st, thread float3& sq, Target t, float4 c,
                           device const float* m, float lam) {
    const float3 r = t.t - c.xyz;
    if (kSheets && t.neumann) {
        const V3<D1> rv = along(r, t.q);
        const V3<D1> g = pf::expansion_gradient(rv, pf::pf_rsqrt(pf::dot(rv, rv)), m);
        st -= tangent3(g) * lam;
        sq -= value3(g) * lam;
        return;
    }
    st -= to3(pf::expansion_gradient(v3(r), metal::precise::rsqrt(metal::dot(r, r)), m)) * lam;
}

// Strip s's term, weight -lambda times its strength.
inline void target_strip(thread float3& st, thread float3& sq, thread float3& sm, Target t,
                         device const StripRecord& s, V3<float> e, float weight) {
    const float3 da = (f3(s.a) - t.t) + (f3(s.a_lo) - t.tl);
    const V3<float> l = v3(f3(s.l));
    if (kSheets && t.neumann) {
        const V3<D1> g =
            pf::solid_angle_strip_grad_r(along(da, -t.q), fixed3<D1>(l), fixed3<D1>(e));
        const float3 gt = tangent3(g) * weight, gq = value3(g) * weight;
        st += gt;
        sq += gq;
        sm += metal::cross(-da, gt) + metal::cross(t.q, gq);
        return;
    }
    const float3 gt = to3(pf::solid_angle_strip_grad_r(v3(da), l, e)) * weight;
    st += gt;
    sm += metal::cross(-da, gt);
}

// Strip cluster c's expansion (moments mc), in the strips' frame f.
inline void target_strip_cluster(thread float3& st, thread float3& sq, thread float3& sm,
                                 Target t, Frame f, float4 c, device const float* mc, float lam) {
    const float3 r = t.t - c.xyz;
    if (kSheets && t.neumann) {
        const V3<D1> rf = along(to3(f.to(r)), to3(f.to(t.q)));
        const V3<D1> gr = pf::strip_expansion_gradient(rf, pf::pf_rsqrt(pf::dot(rf, rf)), mc);
        const float3 gt = f.from(v3(tangent3(gr))) * -lam, gq = f.from(v3(value3(gr))) * -lam;
        st += gt;
        sq += gq;
        sm += metal::cross(r, gt) + metal::cross(t.q, gq);
        return;
    }
    const V3<float> gr =
        pf::strip_expansion_gradient(f.to(r), metal::precise::rsqrt(metal::dot(r, r)), mc);
    const float3 g = f.from(gr) * -lam;
    st += g;
    sm += metal::cross(r, g);
}

// Split p of P (grid y) of target i's terms: through the treecode's lists if prm.nodes, else every
// panel and strip; the strips' in split 0. Out as the operators' (9 components for K).
kernel void pf_shape_targets(device const PanelRecord* panels [[buffer(0)]],
                             device const float* tx [[buffer(1)]],
                             device const float* ty [[buffer(2)]],
                             device const float* tz [[buffer(3)]],
                             device const float* mu [[buffer(4)]],
                             device const StripRecord* strips [[buffer(5)]],
                             device const float* sw [[buffer(6)]], device float2* y [[buffer(7)]],
                             constant Params& prm [[buffer(8)]],
                             device const float4* centre [[buffer(9)]],
                             device const uint* far_offset [[buffer(10)]],
                             device const uint* far [[buffer(11)]],
                             device const uint* near_offset [[buffer(12)]],
                             device const uint* near [[buffer(13)]],
                             device const float* moments [[buffer(14)]],
                             device const float4* qn [[buffer(15)]],
                             device const float4* tlo [[buffer(16)]],
                             device const float4* strip_centre [[buffer(18)]],
                             device const uint* sl [[buffer(19)]],
                             device const float* strip_moments [[buffer(20)]],
                             device const float* sigma [[buffer(21)]],
                             device const float* lambda [[buffer(22)]],
                             device const float* area [[buffer(23)]],
                             uint2 gid [[thread_position_in_grid]],
                             uint2 groups [[threadgroups_per_grid]]) {
    const uint i = gid.x + prm.first, p = gid.y, P = groups.y;
    const Target t = target(tx, ty, tz, tlo, qn, i);
    const float lam = lambda[i];
    Sums9 s;
    for (uint c = 0; c < 9; ++c) {
        s.acc[c] = float2(0.0f);
    }
    s.st = s.sq = s.sm = float3(0.0f);
    s.count = 0;
    const bool tree = prm.nodes > 0;
    if (lam != 0.0f) {
        if (tree) {
            const uint g = i / kTreeGroup;
            const uint2 fr = split_range(far_offset[g + 1] - far_offset[g], p, P);
            for (uint f = far_offset[g] + fr.x; f < far_offset[g] + fr.y; ++f) {
                const uint a = far[f];
                target_cluster(s.st, s.sq, t, centre[a], moments + a * pf::kExpansionTerms, lam);
                counted(s);
            }
            uint total = 0;
            for (uint q = near_offset[g]; q < near_offset[g + 1]; q += 2) {
                total += near[q + 1] - near[q];
            }
            const uint2 w = split_range(total, p, P);
            uint seen = 0;
            for (uint q = near_offset[g]; q < near_offset[g + 1] && seen < w.y; q += 2) {
                const uint len = near[q + 1] - near[q];
                const uint jb = near[q] + (w.x > seen ? metal::min(len, w.x - seen) : 0u);
                const uint je = near[q] + metal::min(len, w.y - seen);
                seen += len;
                for (uint j = jb; j < je; ++j) {
                    target_panel(s, t, i, j, panels[j], area[j], mu[j], sigma[j], lam);
                }
            }
        } else {
            const uint2 range = split_range(prm.n, p, P);
            for (uint j = range.x; j < range.y; ++j) {
                device const PanelRecord& pj = panels[j];
                const float3 a = f3(pj.area);
                target_panel(s, t, i, j, pj, metal::precise::sqrt(metal::dot(a, a)), mu[j],
                             sigma[j], lam);
            }
        }
        if (p == 0 && prm.strips > 0) {
            const V3<float> e = v3(prm.dir);
            const Frame f = frame(prm);
            const uint groups_all = prm.npad / kTreeGroup;
            if (tree && prm.strip_nodes > 0) {
                const uint g = i / kTreeGroup;
                for (uint k = sl[g]; k < sl[g + 1]; ++k) {
                    const uint a = sl[k];
                    target_strip_cluster(s.st, s.sq, s.sm, t, f, strip_centre[a],
                                         strip_moments + a * pf::kExpansionTerms, lam);
                    counted(s);
                }
                for (uint k = sl[groups_all + 1 + g]; k < sl[groups_all + 2 + g]; k += 2) {
                    for (uint w = sl[k]; w < sl[k + 1]; ++w) {
                        if (sw[w] != 0.0f) {
                            target_strip(s.st, s.sq, s.sm, t, strips[w], e, -lam * sw[w]);
                            counted(s);
                        }
                    }
                }
            } else if (!tree) {
                for (uint w = 0; w < prm.strips; ++w) {
                    if (sw[w] != 0.0f) {
                        target_strip(s.st, s.sq, s.sm, t, strips[w], e, -lam * sw[w]);
                        counted(s);
                    }
                }
            }
        }
    }
    flush(s);
    for (uint c = 0; c < 9; ++c) {
        y[prm.out + (p * 9 + c) * prm.stride + i - prm.first] = s.acc[c];
    }
}

// ---- The sources' side: d/dv_k of each panel of leaf c.item (9 components) and d/da, d/db of
// each strip c.item (6), from the chunk's targets, times lambda. Out per chunk slot, as the
// transposes'.

kernel void pf_shape_sources(device const Chunk* chunks [[buffer(0)]],
                             device const uint* list [[buffer(1)]],
                             device const uint2* range [[buffer(2)]],
                             device const float* lambda [[buffer(3)]],
                             device float* out [[buffer(4)]], device const float* tx [[buffer(5)]],
                             device const float* ty [[buffer(6)]],
                             device const float* tz [[buffer(7)]],
                             constant AdjointParams& prm [[buffer(8)]],
                             device const PanelRecord* panels [[buffer(9)]],
                             device const float* area [[buffer(11)]],
                             device const float* mu [[buffer(12)]],
                             device const float* sigma [[buffer(13)]],
                             device const float4* qn [[buffer(15)]],
                             device const float4* tlo [[buffer(16)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    Chunk c;
    uint slot;
    if (!chunk(chunks, prm, tg, sg, c, slot)) {
        return;
    }
    const uint2 r = range[c.item];
    for (uint j = r.x; j < r.y; ++j) {
        const float mj = mu[j], sj = sigma[j];
        float3 g0 = float3(0.0f), g1 = float3(0.0f), g2 = float3(0.0f);
        if (mj != 0.0f || sj != 0.0f) {
            device const PanelRecord& p = panels[j];
            const float3 a = f3(p.area);
            const float aj = prm.dense != 0 ? metal::precise::sqrt(metal::dot(a, a)) : area[j];
            const V3<float> o0 = v3(f3(p.o0)), o1 = v3(f3(p.o1)), o2 = v3(f3(p.o2));
            const V3<float> normal = v3(a) * (1.0f / aj);
            for (uint e = c.begin; e < c.end; ++e) {
                const uint i = list[e] * 32 + lane;
                const float lam = lambda[i];
                if (lam == 0.0f || i == j) {
                    continue;
                }
                const Target t = target(tx, ty, tz, tlo, qn, i);
                const float3 rr = t.t - f3(p.c);
                const bool near = metal::dot(rr, rr) <= p.far2 * t.far_scale;
                if (kSheets && t.neumann) {
                    const PairT<D9> k = neumann_pair(
                        fixed3<D9>(v3(offset(t.t, t.tl, p))), fixed3<D9>(v3(t.q)),
                        variable3<D9>(o0, 0), variable3<D9>(o1, 3), variable3<D9>(o2, 6), near,
                        sj != 0.0f);
                    const D9 f = k.source * D9(sj) - k.doublet * D9(mj);
                    g0 += derivative3(f, 0) * lam;
                    g1 += derivative3(f, 3) * lam;
                    g2 += derivative3(f, 6) * lam;
                    continue;
                }
                float3 h0 = float3(0.0f), h1 = float3(0.0f), h2 = float3(0.0f);
                if (mj != 0.0f) {
                    pf::VertexGrad<float> v =
                        pf::point_doublet_vertex_grad(v3(rr), v3(a), o0, o1, o2);
                    if (metal::simd_any(near)) {
                        if (near) {
                            const Corners k = corners(p, offset(t.t, t.tl, p));
                            v = pf::solid_angle_vertex_grad(k.d0, k.d1, k.d2);
                        }
                    }
                    h0 = to3(v.v0) * -mj, h1 = to3(v.v1) * -mj, h2 = to3(v.v2) * -mj;
                }
                if (sj != 0.0f) {
                    pf::VertexGrad<float> v =
                        pf::point_source_vertex_grad(v3(rr), aj, normal, o0, o1, o2);
                    if (metal::simd_any(near)) {
                        if (near) {
                            const Corners k = corners(p, offset(t.t, t.tl, p));
                            v = pf::source_vertex_grad(k.d0, k.d1, k.d2, normal, v3(a));
                        }
                    }
                    h0 += to3(v.v0) * sj, h1 += to3(v.v1) * sj, h2 += to3(v.v2) * sj;
                }
                g0 += h0 * lam, g1 += h1 * lam, g2 += h2 * lam;
            }
        }
        const float g[9] = {g0.x, g0.y, g0.z, g1.x, g1.y, g1.z, g2.x, g2.y, g2.z};
        for (uint k = 0; k < 9; ++k) {
            const float s = metal::simd_sum(g[k]);
            if (lane == 0) {
                out[(slot * kLeafSlots + j - r.x) * 9 + k] = s;
            }
        }
    }
}

kernel void pf_shape_strips(device const Chunk* chunks [[buffer(0)]],
                            device const uint* list [[buffer(1)]],
                            device const StripRecord* strips [[buffer(2)]],
                            device const float* lambda [[buffer(3)]],
                            device float* out [[buffer(4)]], device const float* tx [[buffer(5)]],
                            device const float* ty [[buffer(6)]],
                            device const float* tz [[buffer(7)]],
                            constant AdjointParams& prm [[buffer(8)]],
                            device const float* sw [[buffer(12)]],
                            device const float4* qn [[buffer(15)]],
                            device const float4* tlo [[buffer(16)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    Chunk c;
    uint slot;
    if (!chunk(chunks, prm, tg, sg, c, slot)) {
        return;
    }
    const float s = sw[c.item];
    float3 ga = float3(0.0f), gb = float3(0.0f);
    if (s != 0.0f) {
        device const StripRecord& rec = strips[c.item];
        const V3<float> e = v3(prm.dir), l = v3(f3(rec.l));
        const V3<float> zero = make_v3(0.0f, 0.0f, 0.0f);
        for (uint q = c.begin; q < c.end; ++q) {
            const uint i = list[q] * 32 + lane;
            const float lam = lambda[i];
            if (lam == 0.0f) {
                continue;
            }
            const Target t = target(tx, ty, tz, tlo, qn, i);
            const float weight = -lam * s;
            const V3<float> da = v3((f3(rec.a) - t.t) + (f3(rec.a_lo) - t.tl));
            if (kSheets && t.neumann) {
                const V3<D6> dav = fixed3<D6>(da) + variable3<D6>(zero, 0);
                const V3<D6> lv =
                    fixed3<D6>(l) + variable3<D6>(zero, 3) - variable3<D6>(zero, 0);
                const D6 f = pf::dot(fixed3<D6>(v3(t.q)),
                                     pf::solid_angle_strip_grad_r(dav, lv, fixed3<D6>(e)));
                ga += derivative3(f, 0) * weight;
                gb += derivative3(f, 3) * weight;
            } else {
                const pf::EndGrad<float> g = pf::strip_end_grad(da, l, e);
                ga += to3(g.a) * weight;
                gb += to3(g.b) * weight;
            }
        }
    }
    const float g[6] = {ga.x, ga.y, ga.z, gb.x, gb.y, gb.z};
    for (uint k = 0; k < 6; ++k) {
        const float v = metal::simd_sum(g[k]);
        if (lane == 0) {
            out[slot * 6 + k] = v;
        }
    }
}
