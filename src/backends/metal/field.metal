// Metal compute kernels for gradients' flow-field terms: Backend::velocity_transposed, and
// Backend::shape's for the velocity at thin sheets' centroids (AdjointSeeds::g) and at field
// points. Compiled after shape.metal in the same source, with Neumann rows compiled in (kSheets).
//
// The velocity w . grad (mu Omega - sigma S) at a point with weight w is an operators' Neumann
// row's term with q = w and lambda = -1 (theirs being sigma S - mu Omega), so shape.metal's pair
// functions serve. The flow field has no interaction lists of its own: its walk (field_walk, a
// SIMD-group per group of 32 sorted points, with pf_velocity_tree's decisions) writes each
// group's, which the host turns around (InverseLists) and cuts into chunks, as the operators'.
// The kernels after it gather over those as adjoint.metal's do, each chunk's sums into its own
// slot, the slots added in a fixed order: without atomics, so that the sums are the same on every
// run. A point's own terms (d/dx: pf_field_targets) the walk takes, a thread per point.

constant constexpr uint kCount = 0;    // field_walk: count each group's lists
constant constexpr uint kLists = 1;    // write them
constant constexpr uint kTargets = 2;  // write them, and take the points' own terms

// Entry x of a group's list of kind k, its n[k]-th, at base[k] (if write).
inline void note(device uint* lists, thread uint* n, thread const uint* base, uint k, uint x,
                 bool write) {
    if (write) {
        lists[base[k] + n[k]] = x;
    }
    ++n[k];
}

// The walk. The points (as pf_velocity_tree's, stride prm.stride) weigh the velocity by w (zero at
// the padding); self holds the sorted panel whose centroid a point is (its own terms the host's),
// or -1. Group g's lists, of four kinds: clusters, panel ranges (begin and end), strip clusters
// and strip ranges (likewise). Their lengths go into counts (4 g + kind), and from kLists on the
// lists themselves into lists, from offsets (4 g + kind); kTargets: per sorted point into gx, d/dx
// and the strips' terms' moments about their own points (3 each, float-float).
template <uint Mode>
inline void field_walk(device const PanelRecord* panels, device const float* points,
                       device const float* mu, device const float* sigma, device const float* sw,
                       device const StripRecord* strips, device const float* area,
                       constant Params& prm, device const float4* centre, device const int* left,
                       device const int* right, device const uint2* range,
                       device const float* moments, device const uchar* parts_of,
                       device const float4* strip_centre, device const int2* strip_child,
                       device const uint2* strip_range, device const float* strip_moments,
                       device const float4* w, device const int* self_of, device uint* counts,
                       device const uint* offsets, device uint* lists, device float2* gx, uint lid,
                       uint tg, uint tgs) {
    const uint wq = lid / 32, lane = lid % 32, g = wq * tgs + tg;
    const uint i = g * 32 + lane, S = prm.stride;  // as pf_velocity_tree
    if (i >= S) {
        return;  // S is a multiple of kTreeGroup: whole SIMD-groups return
    }
    const float4 w4 = w[i];
    const bool live = metal::any(w4.xyz != 0.0f);
    if (!metal::simd_any(live)) {
        return;  // no lists (the host zeroes the counts and gx)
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
    const bool write = Mode != kCount && lane == 0;
    uint n[4] = {0, 0, 0, 0}, base[4] = {0, 0, 0, 0};
    if (Mode != kCount) {
        for (uint k = 0; k < 4; ++k) {
            base[k] = offsets[4 * g + k];
        }
    }
    const bool own = Mode == kTargets && live;  // this lane takes its own terms
    const float lam = -1.0f;
    const int self = Mode == kTargets ? self_of[i] : -1;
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
            note(lists, n, base, 0, uint(a), write);
            if (own) {
                target_cluster(s.st, s.sq, t, cr, moments + uint(a) * pf::kExpansionTerms, lam);
                counted(s);
            }
        } else if (left[a] < 0) {
            const uint2 rg = range[a];
            note(lists, n, base, 1, rg.x, write);
            note(lists, n, base, 1, rg.y, write);
            if (own) {
                for (uint j = rg.x; j < rg.y; ++j) {
                    if (int(j) != self) {
                        target_panel(s, t, ~0u, j, panels[j], area[j], mu[j], sigma[j], lam);
                    }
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
            note(lists, n, base, 2, uint(a), write);
            if (own) {
                target_strip_cluster(s.st, s.sq, s.sm, t, f, cr,
                                     strip_moments + uint(a) * pf::kExpansionTerms, lam);
                counted(s);
            }
        } else if (strip_child[a].x < 0) {
            const uint2 rg = strip_range[a];
            note(lists, n, base, 3, rg.x, write);
            note(lists, n, base, 3, rg.y, write);
            if (own) {
                for (uint k = rg.x; k < rg.y; ++k) {
                    const float sv = sw[k];
                    if (sv != 0.0f) {
                        target_strip(s.st, s.sq, s.sm, t, strips[k], e, -lam * sv);
                        counted(s);
                    }
                }
            }
        } else {
            stack[top++] = strip_child[a].y;
            stack[top++] = strip_child[a].x;
        }
    }
    if (lane == 0) {  // the lengths: to place the lists, then for the host to check them
        for (uint k = 0; k < 4; ++k) {
            counts[4 * g + k] = n[k];
        }
    }
    if (Mode == kTargets) {
        flush(s);
        for (uint c = 0; c < 3; ++c) {
            gx[6 * i + c] = s.acc[c];
            gx[6 * i + 3 + c] = s.acc[6 + c];
        }
    }
}

// The walk's arguments (buffers as pf_velocity_tree's, then its own from 23).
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
    device uint* counts [[buffer(25)]],                                                            \
    device const uint* offsets [[buffer(26)]],                                                     \
    device uint* lists [[buffer(27)]],                                                             \
    device float2* gx [[buffer(28)]],                                                              \
    uint lid [[thread_index_in_threadgroup]],                                                      \
    uint tg [[threadgroup_position_in_grid]],                                                      \
    uint tgs [[threadgroups_per_grid]]
#define PF_FIELD_WALK(mode)                                                                        \
    field_walk<mode>(panels, points, mu, sigma, sw, strips, area, prm, centre, left, right, range,  \
                     moments, parts_of, strip_centre, strip_child, strip_range, strip_moments, w,  \
                     self_of, counts, offsets, lists, gx, lid, tg, tgs)

kernel void pf_field_count(PF_FIELD_ARGUMENTS) { PF_FIELD_WALK(kCount); }
kernel void pf_field_lists(PF_FIELD_ARGUMENTS) { PF_FIELD_WALK(kLists); }
kernel void pf_field_targets(PF_FIELD_ARGUMENTS) { PF_FIELD_WALK(kTargets); }

// ---- The gathers over the lists turned around: a SIMD-group per chunk (adjoint.metal's Chunk,
// prm.npad the points' stride), its lanes the points of each of the chunk's groups in turn. Each
// takes the transpose (pf_field_*_t, lambda 1) or the shape derivatives (pf_field_*_shape, lambda
// -1) of the terms the walk's lists hold, with the walk's own kernels.

// Sorted point i of the points (stride S) as a target, its weight w[i] its q: live if nonzero.
inline Target field_target(device const float* points, uint S, device const float4* w, uint i) {
    Target t;
    t.t = float3(points[i], points[S + i], points[2 * S + i]);
    t.tl = float3(points[3 * S + i], points[4 * S + i], points[5 * S + i]);
    t.q = w[i].xyz;
    t.neumann = true;
    t.far_scale = 1.0f;
    return t;
}
inline bool live(Target t) { return metal::any(t.q != 0.0f); }

// A cluster's expansion terms at r from its centre (strips: a strip cluster's, in the strips'
// frame f), differentiated along q: to order p (Taylor) or to p + 1 (TaylorExt).
inline void field_terms(thread pf::Taylor<float>& ak, float3 r, float inv_r, float3 q, Frame f,
                        bool strips) {
    if (strips) {
        ak = pf::strip_taylor_derivative(f.to(r), inv_r, f.to(q));
        ak.a[0] = 0.0f;  // no monopole moment
    } else {
        ak = pf::taylor_derivative(v3(r), inv_r, v3(q));
    }
}
inline void field_terms(thread pf::TaylorExt<float>& ak, float3 r, float inv_r, float3 q, Frame f,
                        bool strips) {
    if (strips) {
        ak = pf::strip_taylor_derivative_ext(f.to(r), inv_r, f.to(q));
        ak.a[0] = 0.0f;
    } else {
        ak = pf::taylor_derivative_ext(v3(r), inv_r, v3(q));
    }
}

// Cluster (or strip cluster, Strips) c.item's adjoint expansion from the chunk's points: E's
// terms times lam, into the chunk's slot.
template <class E, bool Strips>
inline void field_far(device const Chunk* chunks, device const uint* list,
                      device const float4* centre, device float* out, device const float* points,
                      device const float4* w, constant AdjointParams& prm, float lam, uint tg,
                      uint sg, uint lane) {
    Chunk c;
    uint slot;
    if (!chunk(chunks, prm, tg, sg, c, slot)) {
        return;
    }
    constexpr uint N = sizeof(E) / sizeof(float);
    const float3 cc = centre[c.item].xyz;
    const Frame f{float3(prm.frame[0], prm.frame[1], prm.frame[2]),
                  float3(prm.frame[3], prm.frame[4], prm.frame[5]),
                  float3(prm.frame[6], prm.frame[7], prm.frame[8])};
    float acc[N];
    for (uint k = 0; k < N; ++k) {
        acc[k] = 0.0f;
    }
    for (uint e = c.begin; e < c.end; ++e) {
        const Target t = field_target(points, prm.npad, w, list[e] * 32 + lane);
        if (!live(t)) {
            continue;
        }
        const float3 rw = t.t - cc;
        E ak;
        field_terms(ak, rw, metal::precise::rsqrt(metal::dot(rw, rw)), t.q, f, Strips);
        for (uint k = 0; k < N; ++k) {
            acc[k] = metal::fma(lam, ak.a[k], acc[k]);
        }
    }
    for (uint k = 0; k < N; ++k) {
        const float s = metal::simd_sum(acc[k]);
        if (lane == 0) {
            out[slot * N + k] = s;
        }
    }
}

#define PF_FIELD_FAR(name, E, strips, lam)                                                         \
    kernel void name(device const Chunk* chunks [[buffer(0)]],                                     \
                     device const uint* list [[buffer(1)]],                                        \
                     device const float4* centre [[buffer(2)]], device float* out [[buffer(4)]],   \
                     device const float* points [[buffer(5)]],                                     \
                     device const float4* w [[buffer(6)]],                                         \
                     constant AdjointParams& prm [[buffer(8)]],                                    \
                     uint tg [[threadgroup_position_in_grid]],                                     \
                     uint sg [[simdgroup_index_in_threadgroup]],                                   \
                     uint lane [[thread_index_in_simdgroup]]) {                                    \
        field_far<E, strips>(chunks, list, centre, out, points, w, prm, lam, tg, sg, lane);        \
    }
PF_FIELD_FAR(pf_field_far_t, pf::Taylor<float>, false, 1.0f)
PF_FIELD_FAR(pf_field_strip_far_t, pf::Taylor<float>, true, 1.0f)
PF_FIELD_FAR(pf_field_far_shape, pf::TaylorExt<float>, false, -1.0f)
PF_FIELD_FAR(pf_field_strip_far_shape, pf::TaylorExt<float>, true, -1.0f)

// The panels of leaf c.item (range[c.item], at most kLeafSlots): per panel the sums over the
// chunk's points of w . grad Omega_j and w . grad S_j, pf_velocity_tree's kernels (the exact ones
// in the near field, else point forms), two a panel in the chunk's slot.
kernel void pf_field_near_t(device const Chunk* chunks [[buffer(0)]],
                            device const uint* list [[buffer(1)]],
                            device const uint2* range [[buffer(2)]],
                            device float* out [[buffer(4)]],
                            device const float* points [[buffer(5)]],
                            device const float4* w [[buffer(6)]],
                            constant AdjointParams& prm [[buffer(8)]],
                            device const PanelRecord* panels [[buffer(9)]],
                            device const float* area [[buffer(11)]],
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
        device const PanelRecord& pj = panels[j];
        const float aj = area[j];
        const V3<float> av = v3(pj.area);
        float kd = 0.0f, ks = 0.0f;
        for (uint e = c.begin; e < c.end; ++e) {
            const Target t = field_target(points, prm.npad, w, list[e] * 32 + lane);
            if (!live(t)) {
                continue;
            }
            const V3<float> q = v3(t.q);
            const float3 rr = t.t - f3(pj.c);
            if (metal::dot(rr, rr) <= pj.far2) {
                const Corners cn = corners(pj, offset(t.t, t.tl, pj));
                kd += pf::dot(q, pf::solid_angle_grad_d(cn.d0, cn.d1, cn.d2));
                ks += pf::dot(
                    q, pf::source_doublet_d(cn.d0, cn.d1, cn.d2, av * (1.0f / aj), av).source_grad);
            } else {
                const V3<float> cv = v3(pj.c), tv = v3(t.t);
                kd += pf::dot(q, pf::solid_angle_grad_far(tv, cv, av));
                ks += pf::dot(q, pf::source_grad_far(tv, cv, aj));
            }
        }
        const float sd = metal::simd_sum(kd), ss = metal::simd_sum(ks);
        if (lane == 0) {
            out[(slot * kLeafSlots + j - r.x) * 2] = sd;
            out[(slot * kLeafSlots + j - r.x) * 2 + 1] = ss;
        }
    }
}

// Likewise d/dv_k (9 a panel) of the panels' terms, sigma S - mu Omega along w, times lambda -1,
// except at the points whose own panel it is (self_of).
kernel void pf_field_near_shape(device const Chunk* chunks [[buffer(0)]],
                                device const uint* list [[buffer(1)]],
                                device const uint2* range [[buffer(2)]],
                                device float* out [[buffer(4)]],
                                device const float* points [[buffer(5)]],
                                device const float4* w [[buffer(6)]],
                                constant AdjointParams& prm [[buffer(8)]],
                                device const PanelRecord* panels [[buffer(9)]],
                                device const float* area [[buffer(11)]],
                                device const float* mu [[buffer(12)]],
                                device const float* sigma [[buffer(13)]],
                                device const int* self_of [[buffer(17)]],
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
            device const PanelRecord& pj = panels[j];
            const float aj = area[j];
            for (uint e = c.begin; e < c.end; ++e) {
                const uint i = list[e] * 32 + lane;
                const Target t = field_target(points, prm.npad, w, i);
                if (!live(t) || int(j) == self_of[i]) {
                    continue;
                }
                const float3 rr = t.t - f3(pj.c);
                const bool near = metal::dot(rr, rr) <= pj.far2;
                const pf::VertexGrad<D1> v = vertex_terms<D1>(pj, t, rr, t.q, aj, near, mj, sj);
                g0 -= tangent3(v.v0), g1 -= tangent3(v.v1), g2 -= tangent3(v.v2);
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

// Strip c.item's sum over the chunk's points of w . its velocity per unit strength.
kernel void pf_field_strips_t(device const Chunk* chunks [[buffer(0)]],
                              device const uint* list [[buffer(1)]],
                              device const StripRecord* strips [[buffer(2)]],
                              device float* out [[buffer(4)]],
                              device const float* points [[buffer(5)]],
                              device const float4* w [[buffer(6)]],
                              constant AdjointParams& prm [[buffer(8)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    Chunk c;
    uint slot;
    if (!chunk(chunks, prm, tg, sg, c, slot)) {
        return;
    }
    device const StripRecord& rec = strips[c.item];
    const V3<float> e = v3(prm.dir);
    float v = 0.0f;
    for (uint q = c.begin; q < c.end; ++q) {
        const Target t = field_target(points, prm.npad, w, list[q] * 32 + lane);
        if (live(t)) {
            const V3<float> da = v3((f3(rec.a) - t.t) + (f3(rec.a_lo) - t.tl));
            v += pf::dot(v3(t.q), pf::solid_angle_strip_grad_r(da, v3(f3(rec.l)), e));
        }
    }
    const float s = metal::simd_sum(v);
    if (lane == 0) {
        out[slot] = s;
    }
}

// Likewise d/da and d/db (6) of strip c.item's terms, times lambda -1 and its strength.
kernel void pf_field_strips_shape(device const Chunk* chunks [[buffer(0)]],
                                  device const uint* list [[buffer(1)]],
                                  device const StripRecord* strips [[buffer(2)]],
                                  device float* out [[buffer(4)]],
                                  device const float* points [[buffer(5)]],
                                  device const float4* w [[buffer(6)]],
                                  constant AdjointParams& prm [[buffer(8)]],
                                  device const float* sw [[buffer(14)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    Chunk c;
    uint slot;
    if (!chunk(chunks, prm, tg, sg, c, slot)) {
        return;
    }
    const float sv = sw[c.item];
    float3 ga = float3(0.0f), gb = float3(0.0f);
    if (sv != 0.0f) {
        device const StripRecord& rec = strips[c.item];
        const V3<float> e = v3(prm.dir);
        for (uint q = c.begin; q < c.end; ++q) {
            const Target t = field_target(points, prm.npad, w, list[q] * 32 + lane);
            if (live(t)) {
                strip_pair(ga, gb, t, rec, e, sv);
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
