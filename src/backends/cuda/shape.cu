// CUDA kernels for gradients' shape derivatives (Backend::shape) of the operators' terms,
// lambda^T (S sigma - A mu), with respect to the targets, the panels' vertices and the wake
// strips' ends. Included at the end of kernels.cu, after adjoint.cu.
//
// Each term is differentiated as the operators' kernels evaluate it, pair by pair: the same lists,
// the same choice of exact kernel or point form. Dirichlet rows take closed forms (the gradient
// kernels for targets, kernels/shape.hpp for vertices); Neumann rows, whose terms are derivatives
// of those along q, take them on dual numbers with q their one tangent (the strips' few pairs,
// dual numbers through the kernels). The targets' side gathers each target's sources as the
// operators do, a thread per target, its splits' sums into their slots (pf_finish adds them);
// the sources' side gathers the groups listing each leaf or strip as the transposes do
// (adjoint.cu), a warp per chunk, into the chunks' slots (pf_chunk_sums adds them). Every sum is
// in a fixed order, so that gradients repeat bit for bit. A target's own panel is left out (its
// terms are the host's).
#include "kernels/dual.hpp"
#include "kernels/shape.hpp"

namespace {

using D1 = pf::Dual<float, 1>;
using D6 = pf::Dual<float, 6>;

__device__ __forceinline__ V3<float> point(const Target& t) { return make_v3(t.x, t.y, t.z); }

// Target t's offset from panel p's reference point, to about 48 bits.
__device__ __forceinline__ V3<float> offset(const Target& t, const PanelRecord& p) {
    return make_v3((t.x - p.c[0]) + t.xl, (t.y - p.c[1]) + t.yl, (t.z - p.c[2]) + t.zl);
}

template <class T>
__device__ __forceinline__ V3<T> fixed3(V3<float> x) {
    return make_v3(T::fixed(x.x), T::fixed(x.y), T::fixed(x.z));
}

// x moving along v (D1's tangent).
__device__ __forceinline__ V3<D1> along(V3<float> x, V3<float> v) {
    V3<D1> r = fixed3<D1>(x);
    r.x.d[0] = v.x, r.y.d[0] = v.y, r.z.d[0] = v.z;
    return r;
}
__device__ __forceinline__ V3<float> value3(V3<D1> g) { return make_v3(g.x.v, g.y.v, g.z.v); }
__device__ __forceinline__ V3<float> tangent3(V3<D1> g) {
    return make_v3(g.x.d[0], g.y.d[0], g.z.d[0]);
}

// x moving along v: on D1 its tangent, on floats x alone.
template <class T>
__device__ __forceinline__ V3<T> moving(V3<float> x, V3<float> v);
template <>
__device__ __forceinline__ V3<float> moving<float>(V3<float> x, V3<float>) {
    return x;
}
template <>
__device__ __forceinline__ V3<D1> moving<D1>(V3<float> x, V3<float> v) {
    return along(x, v);
}

__device__ __forceinline__ V3<float> neg(V3<float> v) { return make_v3(-v.x, -v.y, -v.z); }

// The strips' frame, rows u1, u2, e.
struct Frame {
    V3<float> u1, u2, e;
    __device__ V3<float> to(V3<float> v) const {
        return make_v3(pf::dot(u1, v), pf::dot(u2, v), pf::dot(e, v));
    }
    __device__ V3<float> from(V3<float> v) const { return u1 * v.x + u2 * v.y + e * v.z; }
};

__device__ __forceinline__ Frame frame(const float* f) {
    return {make_v3(f[0], f[1], f[2]), make_v3(f[3], f[4], f[5]), make_v3(f[6], f[7], f[8])};
}

// ---- The targets' side: d/dt (st), d/dq at Neumann rows (sq), and the strips' terms' moments
// about their own points (sm, for the wake direction's derivative), times lambda; float partial
// sums, added into double every kGroup terms.
struct Sums9 {
    double acc[9];
    V3<float> st, sq, sm;
    unsigned count;

    __device__ void flush() {
        const float p[9] = {st.x, st.y, st.z, sq.x, sq.y, sq.z, sm.x, sm.y, sm.z};
#pragma unroll
        for (unsigned c = 0; c < 9; ++c) {
            acc[c] += p[c];
        }
        st = sq = sm = make_v3(0.0f, 0.0f, 0.0f);
        count = 0;
    }
    __device__ void counted() {
        if (++count == kGroup) {
            flush();
        }
    }
};

// The exact kernels' gradients, sigma grad S - mu grad Omega, of panel j at a target (by value)
// and at a Neumann row (Q) their derivatives along q (tangent) with them (value): target_panel's
// near pairs, out of line as near_at is, so that the far pairs' loops keep their registers.
struct Gradient2 {
    V3<float> value, tangent;
};

template <bool Q>
__device__ __noinline__ Gradient2 near_gradient(const PanelRecord* __restrict__ panels, unsigned j,
                                                float x, float y, float z, float xl, float yl,
                                                float zl, float qx, float qy, float qz, float aj,
                                                float mu, float sigma) {
    const PanelRecord& p = panels[j];
    const V3<float> a = v3(p.area);
    const V3<float> dd = make_v3((x - p.c[0]) + xl, (y - p.c[1]) + yl, (z - p.c[2]) + zl);
    if constexpr (Q) {
        // The vertices relative to the target, which moves along q.
        const V3<float> mq = make_v3(-qx, -qy, -qz);
        const V3<D1> d0 = along(v3(p.o0) - dd, mq), d1 = along(v3(p.o1) - dd, mq),
                     d2 = along(v3(p.o2) - dd, mq);
        V3<D1> g = pf::solid_angle_grad_d(d0, d1, d2) * D1(-mu);
        if (sigma != 0.0f) {
            g = g + pf::source_doublet_d(d0, d1, d2, fixed3<D1>(a * (1.0f / aj)), fixed3<D1>(a))
                            .source_grad *
                        D1(sigma);
        }
        return {value3(g), tangent3(g)};
    } else {
        const V3<float> d0 = v3(p.o0) - dd, d1 = v3(p.o1) - dd, d2 = v3(p.o2) - dd;
        V3<float> g = pf::solid_angle_grad_d(d0, d1, d2) * -mu;
        if (sigma != 0.0f) {
            g = g + pf::source_doublet_d(d0, d1, d2, a * (1.0f / aj), a).source_grad * sigma;
        }
        return {g, make_v3(0.0f, 0.0f, 0.0f)};
    }
}

// Panel j's term at target t (c its centroid and far2, a its area vector and size aj as the
// operators take it). A Neumann row's term is q . G(t), G the gradient of the source's potential:
// so d/dq is G, and d/dt is H q (H = grad G, symmetric), G's derivative along q, which D1 with q
// its one tangent gives with G.
template <bool Sheets>
__device__ __forceinline__ void panel_terms(Sums9& s, const Target& t, unsigned j,
                                            const PanelRecord* __restrict__ panels, float4 c,
                                            float4 a, float mu, float sigma, float lam) {
    const V3<float> r = make_v3(t.x - c.x, t.y - c.y, t.z - c.z), av = make_v3(a.x, a.y, a.z);
    const float r2 = pf::dot(r, r);
    const bool near = r2 <= c.w * t.far_scale;
    if (Sheets && t.neumann) {
        const V3<D1> rv = along(r, t.q);
        const D1 inv = pf::pf_rsqrt(pf::dot(rv, rv));
        const D1 inv3 = inv * inv * inv;
        const V3<D1> ad = fixed3<D1>(av);
        const V3<D1> gd = ad * inv3 - rv * (D1(3.0f) * pf::dot(ad, rv) * inv3 * inv * inv);
        const V3<D1> gs = rv * (D1(-a.w) * inv3);
        const V3<D1> g = gs * D1(sigma) - gd * D1(mu);
        Gradient2 e{value3(g), tangent3(g)};
        if (__any_sync(__activemask(), near)) {
            if (near) {
                e = near_gradient<true>(panels, j, t.x, t.y, t.z, t.xl, t.yl, t.zl, t.q.x, t.q.y,
                                        t.q.z, a.w, mu, sigma);
            }
        }
        s.st = s.st + e.tangent * lam;
        s.sq = s.sq + e.value * lam;
        return;
    }
    const float inv = rsqrtf(r2);
    const float inv3 = inv * inv * inv;
    const V3<float> gd = av * inv3 - r * (3.0f * pf::dot(av, r) * inv3 * inv * inv);
    V3<float> g = r * (-a.w * inv3 * sigma) - gd * mu;
    if (__any_sync(__activemask(), near)) {
        if (near) {
            g = near_gradient<false>(panels, j, t.x, t.y, t.z, t.xl, t.yl, t.zl, 0.0f, 0.0f, 0.0f,
                                     a.w, mu, sigma)
                    .value;
        }
    }
    s.st = s.st + g * lam;
}

// Panel j's term at target i, through the treecode's lists.
template <bool Sheets>
__device__ __forceinline__ void target_panel(Sums9& s, const Target& t, unsigned i, unsigned j,
                                             const PanelRecord* __restrict__ panels, float aj,
                                             float mu, float sigma, float lam) {
    if (j == i || (mu == 0.0f && sigma == 0.0f)) {
        return;
    }
    s.counted();
    const PanelRecord& p = panels[j];
    panel_terms<Sheets>(s, t, j, panels, make_float4(p.c[0], p.c[1], p.c[2], p.far2),
                        make_float4(p.area[0], p.area[1], p.area[2], aj), mu, sigma, lam);
}

// Runs body(j, centroid and far2, area vector and size, mu_j, sigma_j) for the panels [jb, je),
// staged in shared memory a tile at a time as tile_sums stages them, then flush() after each
// tile. Every thread of the block takes part.
template <class Body, class Flush>
__device__ __forceinline__ void panel_tiles(unsigned jb, unsigned je,
                                            const PanelRecord* __restrict__ panels,
                                            const float* __restrict__ mu,
                                            const float* __restrict__ sigma, Body&& body,
                                            Flush&& flush) {
    __shared__ float4 tile_c[kGroup];  // centroid, far2
    __shared__ float4 tile_a[kGroup];  // area vector, size
    __shared__ float2 tile_s[kGroup];  // mu, sigma
    const unsigned lid = threadIdx.x;
    for (unsigned j0 = jb; j0 < je; j0 += kGroup) {
        const unsigned cnt = min(kGroup, je - j0);
        if (lid < cnt) {
            const PanelRecord& q = panels[j0 + lid];
            const float ax = q.area[0], ay = q.area[1], az = q.area[2];
            tile_c[lid] = make_float4(q.c[0], q.c[1], q.c[2], q.far2);
            tile_a[lid] = make_float4(ax, ay, az, sqrtf(ax * ax + ay * ay + az * az));
            tile_s[lid] = make_float2(mu[j0 + lid], sigma[j0 + lid]);
        }
        __syncthreads();
        for_tile(cnt, [&](unsigned q) {
            const float2 st = tile_s[q];
            body(j0 + q, tile_c[q], tile_a[q], st.x, st.y);
        });
        flush();
        __syncthreads();
    }
}

// Cluster c's expansion, m the flow field's moments (A mu's less S sigma's).
template <bool Sheets>
__device__ __forceinline__ void target_cluster(Sums9& s, const Target& t, float4 c,
                                               const float* m, float lam) {
    const V3<float> r = make_v3(t.x - c.x, t.y - c.y, t.z - c.z);
    if (Sheets && t.neumann) {
        const V3<D1> rv = along(r, t.q);
        const V3<D1> g = pf::expansion_gradient(rv, pf::pf_rsqrt(pf::dot(rv, rv)), m);
        s.st = s.st - tangent3(g) * lam;
        s.sq = s.sq - value3(g) * lam;
        return;
    }
    s.st = s.st - pf::expansion_gradient(r, rsqrtf(pf::dot(r, r)), m) * lam;
}

// Strip w's term, weight -lambda times its strength.
template <bool Sheets>
__device__ __forceinline__ void target_strip(Sums9& s, const Target& t, const StripRecord& w,
                                             V3<float> e, float weight) {
    const V3<float> da = make_v3((w.a[0] - t.x) + (w.a_lo[0] - t.xl),
                                 (w.a[1] - t.y) + (w.a_lo[1] - t.yl),
                                 (w.a[2] - t.z) + (w.a_lo[2] - t.zl));
    const V3<float> l = v3(w.l);
    if (Sheets && t.neumann) {
        const V3<D1> g =
            pf::solid_angle_strip_grad_r(along(da, neg(t.q)), fixed3<D1>(l), fixed3<D1>(e));
        const V3<float> gt = tangent3(g) * weight, gq = value3(g) * weight;
        s.st = s.st + gt;
        s.sq = s.sq + gq;
        s.sm = s.sm + pf::cross(neg(da), gt) + pf::cross(t.q, gq);
        return;
    }
    const V3<float> gt = pf::solid_angle_strip_grad_r(da, l, e) * weight;
    s.st = s.st + gt;
    s.sm = s.sm + pf::cross(neg(da), gt);
}

// Strip cluster c's expansion (moments mc), in the strips' frame f.
template <bool Sheets>
__device__ __forceinline__ void target_strip_cluster(Sums9& s, const Target& t, const Frame& f,
                                                     float4 c, const float* mc, float lam) {
    const V3<float> r = make_v3(t.x - c.x, t.y - c.y, t.z - c.z);
    if (Sheets && t.neumann) {
        const V3<D1> rf = along(f.to(r), f.to(t.q));
        const V3<D1> gr = pf::strip_expansion_gradient(rf, pf::pf_rsqrt(pf::dot(rf, rf)), mc);
        const V3<float> gt = f.from(tangent3(gr)) * -lam, gq = f.from(value3(gr)) * -lam;
        s.st = s.st + gt;
        s.sq = s.sq + gq;
        s.sm = s.sm + pf::cross(r, gt) + pf::cross(t.q, gq);
        return;
    }
    const V3<float> g =
        f.from(pf::strip_expansion_gradient(f.to(r), rsqrtf(pf::dot(r, r)), mc)) * -lam;
    s.st = s.st + g;
    s.sm = s.sm + pf::cross(r, g);
}

// Split p of P (grid y) of target i's terms: through the treecode's lists if ta.nodes, else every
// panel and strip; the strips' in split 0. Out: out[c * rows + i] for the nine components (d/dt,
// d/dq, the strips' terms' moments), added atomically. moments: A mu's less S sigma's.
template <bool Sheets>
__device__ __forceinline__ void shape_targets(const PanelRecord* __restrict__ panels,
                                              const float* __restrict__ tx,
                                              const float* __restrict__ ty,
                                              const float* __restrict__ tz,
                                              const StripRecord* __restrict__ strips,
                                              double* __restrict__ out, const Params& prm,
                                              const TreeArgs& ta, const float4* __restrict__ qn,
                                              const AdjointArgs& sa) {
    const unsigned i = prm.first + blockIdx.x * kGroup + threadIdx.x, p = blockIdx.y,
                   P = gridDim.y;
    const Target t = target<Sheets>(tx, ty, tz, prm, qn, i);
    const float lam = sa.lambda[i];
    Sums9 s;
#pragma unroll
    for (unsigned c = 0; c < 9; ++c) {
        s.acc[c] = 0.0;
    }
    s.st = s.sq = s.sm = make_v3(0.0f, 0.0f, 0.0f);
    s.count = 0;
    const bool tree = ta.nodes > 0;
    if (!tree) {
        // Every thread stages the tiles; those of targets with lambda 0 add nothing.
        unsigned jb, je;
        split_range(prm.n, p, P, jb, je);
        panel_tiles(
            jb, je, panels, sa.mu, sa.sigma,
            [&](unsigned j, float4 c, float4 a, float mu, float sigma) {
                if (lam != 0.0f && j != i && (mu != 0.0f || sigma != 0.0f)) {
                    panel_terms<Sheets>(s, t, j, panels, c, a, mu, sigma, lam);
                }
            },
            [&] { s.flush(); });
    }
    if (lam != 0.0f) {
        if (tree) {
            const unsigned g = i / kTreeGroup;
            unsigned fb, fe;
            split_range(ta.far_offset[g + 1] - ta.far_offset[g], p, P, fb, fe);
            for (unsigned f = ta.far_offset[g] + fb; f < ta.far_offset[g] + fe; ++f) {
                const unsigned a = ta.far[f];
                target_cluster<Sheets>(s, t, __ldg(&ta.centre[a]),
                                       ta.moments + static_cast<size_t>(a) * pf::kExpansionTerms,
                                       lam);
                s.counted();
            }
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
                    target_panel<Sheets>(s, t, i, j, panels, sa.area[j], sa.mu[j], sa.sigma[j],
                                         lam);
                }
            }
        }
        if (p == 0 && prm.strips > 0) {
            const V3<float> e = v3(prm.dir);
            const Frame f = frame(ta.frame);
            if (tree && ta.strip_nodes > 0) {
                const unsigned* __restrict__ sl = ta.strip_lists;
                const unsigned g = i / kTreeGroup;
                for (unsigned k = sl[g]; k < sl[g + 1]; ++k) {
                    const unsigned a = sl[k];
                    target_strip_cluster<Sheets>(
                        s, t, f, __ldg(&ta.strip_centre[a]),
                        ta.strip_moments + static_cast<size_t>(a) * pf::kExpansionTerms, lam);
                    s.counted();
                }
                for (unsigned k = sl[ta.groups + 1 + g]; k < sl[ta.groups + 2 + g]; k += 2) {
                    for (unsigned w = sl[k]; w < sl[k + 1]; ++w) {
                        if (sa.sw[w] != 0.0f) {
                            target_strip<Sheets>(s, t, strips[w], e, -lam * sa.sw[w]);
                            s.counted();
                        }
                    }
                }
            } else if (!tree) {
                for (unsigned w = 0; w < prm.strips; ++w) {
                    if (sa.sw[w] != 0.0f) {
                        target_strip<Sheets>(s, t, strips[w], e, -lam * sa.sw[w]);
                        s.counted();
                    }
                }
            }
        }
    }
    s.flush();
    store_split<9>(out, s.acc, prm, i);
}

// ---- The sources' side: d/dv_k of each panel of leaf c.item (9 components) and d/da, d/db of
// each strip c.item (6), from the chunk's targets, times lambda; added into out (9 per panel, 6
// per strip) atomically.

// d/dv_k of panel p's exact potentials times the strengths, sigma S - mu Omega, at a target
// offset dd from its reference point (kernels/shape.hpp's closed forms). On D1 with the target
// moving along u, their derivatives along u are the tangents: the d/dv_k of a Neumann row's term,
// u . grad (sigma S - mu Omega), for u = q.
template <class T>
__device__ __forceinline__ pf::VertexGrad<T> exact_vertex_terms(const PanelRecord& p,
                                                                V3<float> dd, V3<float> u,
                                                                float aj, float mu, float sigma) {
    const V3<float> a = v3(p.area), z = make_v3(0.0f, 0.0f, 0.0f), back = neg(u);
    const V3<T> d0 = moving<T>(v3(p.o0) - dd, back), d1 = moving<T>(v3(p.o1) - dd, back),
                d2 = moving<T>(v3(p.o2) - dd, back);
    pf::VertexGrad<T> g;
    g.v0 = g.v1 = g.v2 = moving<T>(z, z);
    if (mu != 0.0f) {
        const pf::VertexGrad<T> gd = pf::solid_angle_vertex_grad(d0, d1, d2);
        g.v0 = gd.v0 * T(-mu), g.v1 = gd.v1 * T(-mu), g.v2 = gd.v2 * T(-mu);
    }
    if (sigma != 0.0f) {
        const pf::VertexGrad<T> gs = pf::source_vertex_grad(
            d0, d1, d2, moving<T>(a * (1.0f / aj), z), moving<T>(a, z));
        g.v0 = g.v0 + gs.v0 * T(sigma), g.v1 = g.v1 + gs.v1 * T(sigma);
        g.v2 = g.v2 + gs.v2 * T(sigma);
    }
    return g;
}

// exact_vertex_terms of panel j at a target by value, at a Neumann row (Q) the tangents: the near
// pairs', out of line as near_at is, so that the far pairs' loops keep their registers.
template <bool Q>
__device__ __noinline__ pf::VertexGrad<float> near_vertex_terms(
    const PanelRecord* __restrict__ panels, unsigned j, float x, float y, float z, float xl,
    float yl, float zl, float qx, float qy, float qz, float aj, float mu, float sigma) {
    const PanelRecord& p = panels[j];
    const V3<float> dd = make_v3((x - p.c[0]) + xl, (y - p.c[1]) + yl, (z - p.c[2]) + zl);
    if constexpr (Q) {
        const pf::VertexGrad<D1> g =
            exact_vertex_terms<D1>(p, dd, make_v3(qx, qy, qz), aj, mu, sigma);
        return {tangent3(g.v0), tangent3(g.v1), tangent3(g.v2)};
    } else {
        return exact_vertex_terms<float>(p, dd, make_v3(0.0f, 0.0f, 0.0f), aj, mu, sigma);
    }
}

// A panel's d/dv_k summed over targets, times lambda: the far pairs' x and c
// (pf::point_vertex_terms, as the operators' point forms) and the near pairs' terms.
struct VertexSums {
    V3<float> x, c, g0, g1, g2;

    __device__ void clear() { x = c = g0 = g1 = g2 = make_v3(0.0f, 0.0f, 0.0f); }
    __device__ pf::VertexGrad<float> total(const PanelRecord& p) const {
        const pf::VertexGrad<float> f = pf::vertex_terms(x, c, v3(p.o0), v3(p.o1), v3(p.o2));
        return {f.v0 + g0, f.v1 + g1, f.v2 + g2};
    }
};

// Panel j's pair with target t (pj: its centroid, far2; area vector and size as the operators
// take them), into v.
template <bool Sheets>
__device__ __forceinline__ void source_pair(VertexSums& v, const Target& t,
                                            const PanelRecord* __restrict__ panels, unsigned j,
                                            float4 pj, float4 area, float mu, float sigma,
                                            float lam) {
    const V3<float> r = make_v3(t.x - pj.x, t.y - pj.y, t.z - pj.z);
    const bool near = pf::dot(r, r) <= pj.w * t.far_scale;
    if (__any_sync(__activemask(), near)) {
        if (near) {
            const pf::VertexGrad<float> g =
                Sheets && t.neumann
                    ? near_vertex_terms<true>(panels, j, t.x, t.y, t.z, t.xl, t.yl, t.zl, t.q.x,
                                              t.q.y, t.q.z, area.w, mu, sigma)
                    : near_vertex_terms<false>(panels, j, t.x, t.y, t.z, t.xl, t.yl, t.zl, 0.0f,
                                               0.0f, 0.0f, area.w, mu, sigma);
            v.g0 = v.g0 + g.v0 * lam, v.g1 = v.g1 + g.v1 * lam, v.g2 = v.g2 + g.v2 * lam;
            return;
        }
    }
    const V3<float> a = make_v3(area.x, area.y, area.z), n = a * (1.0f / area.w);
    if (Sheets && t.neumann) {
        const pf::PointTerms<D1> f = pf::point_vertex_terms(
            along(r, t.q), fixed3<D1>(a), D1(area.w), fixed3<D1>(n), D1(mu), D1(sigma));
        v.x = v.x + tangent3(f.x) * lam, v.c = v.c + tangent3(f.c) * lam;
    } else {
        const pf::PointTerms<float> f = pf::point_vertex_terms(r, a, area.w, n, mu, sigma);
        v.x = v.x + f.x * lam, v.c = v.c + f.c * lam;
    }
}

template <bool Sheets>
__device__ __forceinline__ void shape_sources(const AdjointArgs& a, const Params& prm) {
    Chunk c;
    unsigned w;
    if (!warp_chunk(a, c, w)) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const uint2 r = a.range[c.item];
    for (unsigned j = r.x; j < r.y; ++j) {
        float* slot = a.slots + (static_cast<size_t>(w) * kLeafSlots + (j - r.x)) * 9;
        const float mj = a.mu[j], sj = a.sigma[j];
        if (mj == 0.0f && sj == 0.0f) {
            if (lane < 9) {
                slot[lane] = 0.0f;
            }
            continue;
        }
        const PanelRecord& p = a.panels[j];
        const float4 pj = make_float4(p.c[0], p.c[1], p.c[2], p.far2);
        const float aj = a.dense != 0 ? sqrtf(p.area[0] * p.area[0] + p.area[1] * p.area[1] +
                                              p.area[2] * p.area[2])
                                      : a.area[j];
        const float4 area = make_float4(p.area[0], p.area[1], p.area[2], aj);
        VertexSums v;
        v.clear();
        for (unsigned e = c.begin; e < c.end; ++e) {
            const unsigned i = a.list[e] * kTreeGroup + lane;
            const float lam = a.lambda[i];
            const bool own = a.self != nullptr ? a.self[i] == static_cast<int>(j) : i == j;
            if (lam != 0.0f && !own) {
                const Target t = target<Sheets>(a.tx, a.ty, a.tz, prm, a.qn, i);
                source_pair<Sheets>(v, t, a.panels, j, pj, area, mj, sj, lam);
            }
        }
        const pf::VertexGrad<float> g = v.total(p);
        const float gs[9] = {g.v0.x, g.v0.y, g.v0.z, g.v1.x, g.v1.y,
                             g.v1.z, g.v2.x, g.v2.y, g.v2.z};
#pragma unroll
        for (unsigned k = 0; k < 9; ++k) {
            const float s = warp_sum(gs[k]);
            if (lane == 0) {
                slot[k] = s;
            }
        }
    }
}

// The dense operators' sources' side: panel j's (a thread's) d/dv_k from split p of P (grid y) of
// the targets [prm.first, prm.m), as dense_t gathers them, into its slots (pf_split_sums).
template <bool Sheets>
__device__ __forceinline__ void dense_shape_sources(const AdjointArgs& a, const Params& prm) {
    const unsigned jt = blockIdx.x * kGroup + threadIdx.x, j = min(jt, prm.n - 1);
    unsigned ib, ie;
    split_range(prm.m - prm.first, blockIdx.y, gridDim.y, ib, ie);
    const PanelRecord* own = own_panel(a.panels, j);  // the exact kernels' panel 0
    const float ax = own->area[0], ay = own->area[1], az = own->area[2];
    const float4 pj = make_float4(own->c[0], own->c[1], own->c[2], own->far2);
    const float4 area = make_float4(ax, ay, az, sqrtf(ax * ax + ay * ay + az * az));
    const float mj = a.mu[j], sj = a.sigma[j];
    const bool live = jt < prm.n && (mj != 0.0f || sj != 0.0f);
    VertexSums v;
    v.clear();
    double acc[9] = {};
    target_tiles<Sheets>(
        a, prm, prm.first + ib, prm.first + ie,
        [&](const Target& t, unsigned i, float lam) {
            if (live && i != j) {
                source_pair<Sheets>(v, t, own, 0, pj, area, mj, sj, lam);
            }
        },
        [&] {
            const pf::VertexGrad<float> g = v.total(*own);
            const float gs[9] = {g.v0.x, g.v0.y, g.v0.z, g.v1.x, g.v1.y,
                                 g.v1.z, g.v2.x, g.v2.y, g.v2.z};
#pragma unroll
            for (unsigned k = 0; k < 9; ++k) {
                acc[k] += gs[k];
            }
            v.clear();
        });
    if (jt < prm.n) {
#pragma unroll
        for (unsigned k = 0; k < 9; ++k) {
            a.dslots[(static_cast<size_t>(blockIdx.y) * prm.n + j) * 9 + k] = acc[k];
        }
    }
}

// Strip rec's term at target t times weight: its d/da and d/db, added into ga and gb.
template <bool Sheets>
__device__ __forceinline__ void strip_pair(V3<float>& ga, V3<float>& gb, const Target& t,
                                           const StripRecord& rec, V3<float> e, float weight) {
    const V3<float> l = v3(rec.l);
    const V3<float> da = make_v3((rec.a[0] - t.x) + (rec.a_lo[0] - t.xl),
                                 (rec.a[1] - t.y) + (rec.a_lo[1] - t.yl),
                                 (rec.a[2] - t.z) + (rec.a_lo[2] - t.zl));
    if (Sheets && t.neumann) {
        V3<D6> dav = fixed3<D6>(da), lv = fixed3<D6>(l);
        dav.x.d[0] = dav.y.d[1] = dav.z.d[2] = 1.0f;  // d/da
        lv.x.d[0] = lv.y.d[1] = lv.z.d[2] = -1.0f;    // l = b - a
        lv.x.d[3] = lv.y.d[4] = lv.z.d[5] = 1.0f;     // d/db
        const D6 f =
            pf::dot(fixed3<D6>(t.q), pf::solid_angle_strip_grad_r(dav, lv, fixed3<D6>(e)));
        ga = ga + make_v3(f.d[0], f.d[1], f.d[2]) * weight;
        gb = gb + make_v3(f.d[3], f.d[4], f.d[5]) * weight;
    } else {
        const pf::EndGrad<float> g = pf::strip_end_grad(da, l, e);
        ga = ga + g.a * weight;
        gb = gb + g.b * weight;
    }
}

template <bool Sheets>
__device__ __forceinline__ void shape_strips(const AdjointArgs& a, const Params& prm) {
    Chunk c;
    unsigned w;
    if (!warp_chunk(a, c, w)) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    float* slot = a.slots + static_cast<size_t>(w) * 6;
    const float s = a.sw[c.item];
    if (s == 0.0f) {
        if (lane < 6) {
            slot[lane] = 0.0f;
        }
        return;
    }
    const StripRecord& rec = a.strips[c.item];
    const V3<float> e = v3(prm.dir), zero = make_v3(0.0f, 0.0f, 0.0f);
    V3<float> ga = zero, gb = zero;
    for (unsigned q = c.begin; q < c.end; ++q) {
        const unsigned i = a.list[q] * kTreeGroup + lane;
        const float lam = a.lambda[i];
        if (lam != 0.0f) {
            const Target t = target<Sheets>(a.tx, a.ty, a.tz, prm, a.qn, i);
            strip_pair<Sheets>(ga, gb, t, rec, e, -lam * s);
        }
    }
    const float g[6] = {ga.x, ga.y, ga.z, gb.x, gb.y, gb.z};
#pragma unroll
    for (unsigned k = 0; k < 6; ++k) {
        const float v = warp_sum(g[k]);
        if (lane == 0) {
            slot[k] = v;
        }
    }
}

}  // namespace

#define PF_SHAPE_ENTRY_POINTS(Sheets, NAME)                                                       \
    extern "C" __global__ void __launch_bounds__(kGroup) pf_shape_targets##NAME(                  \
        const PanelRecord* panels, const float* tx, const float* ty, const float* tz,             \
        const StripRecord* strips, double* out, Params prm, TreeArgs ta, const float4* qn,        \
        AdjointArgs sa) {                                                                         \
        shape_targets<Sheets>(panels, tx, ty, tz, strips, out, prm, ta, qn, sa);                  \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_shape_sources##NAME(AdjointArgs a, Params prm) {                                       \
        shape_sources<Sheets>(a, prm);                                                            \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_shape_strips##NAME(AdjointArgs a, Params prm) {                                        \
        shape_strips<Sheets>(a, prm);                                                             \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        pf_dense_shape_t##NAME(AdjointArgs a, Params prm) {                                       \
        dense_shape_sources<Sheets>(a, prm);                                                      \
    }

PF_SHAPE_ENTRY_POINTS(false, )
PF_SHAPE_ENTRY_POINTS(true, _sheets)

namespace {

// Triangle (v0, v1, v2)'s Neumann row scale, as core/row_scale.hpp's: its unit normal times -2 pi
// over the normal velocity its own vortex ring induces at its centroid.
template <class T>
__device__ __forceinline__ V3<T> row_scale(V3<T> v0, V3<T> v1, V3<T> v2) {
    const V3<T> area = pf::cross(v1 - v0, v2 - v0);
    const V3<T> normal = area * pf::pf_rsqrt(pf::dot(area, area));
    const V3<T> c = (v0 + v1 + v2) * T(1.0f / 3.0f);
    const T self = pf::dot(normal, pf::solid_angle_grad(c, v0, v1, v2));
    return normal * pf::pf_div(T(-6.28318530717958648f), self);
}

// Panel p's vertices about its reference point, coordinate q (vertex q / 3) moving.
__device__ __forceinline__ void moving_vertices(const PanelRecord& p, unsigned q, V3<D1> (&v)[3]) {
    v[0] = fixed3<D1>(v3(p.o0)), v[1] = fixed3<D1>(v3(p.o1)), v[2] = fixed3<D1>(v3(p.o2));
    V3<D1>& m = v[q / 3];
    (q % 3 == 0 ? m.x : q % 3 == 1 ? m.y : m.z).d[0] = 1.0f;
}

}  // namespace

// The far field's shape derivatives through the moments (as treecode.cpp's tree_moments_shape):
// gv (9 per panel) gains each panel's d/dv_k of L_leaf . (sigma_j source layer - mu_j doublet
// layer), the layers' moments about its leaf's centre as pf_leaf_moments makes them, L pushed down
// to the leaves (pf_push_t). A thread per leaf, panel and vertex coordinate, that coordinate the
// tangent of its dual numbers.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_leaf_shape(const unsigned* __restrict__ leaves, const uint2* __restrict__ range,
                  const float4* __restrict__ centre, const PanelRecord* __restrict__ panels,
                  const double* __restrict__ L, const float* __restrict__ mu,
                  const float* __restrict__ sigma, double* __restrict__ gv, unsigned count) {
    const unsigned t = blockIdx.x * kGroup + threadIdx.x, q = t / (kLeafSlots * 9),
                   r = t % (kLeafSlots * 9);
    if (q >= count) {
        return;
    }
    const uint2 rg = range[q];
    const unsigned j = rg.x + r / 9, c = r % 9;
    if (j >= rg.y || (mu[j] == 0.0f && sigma[j] == 0.0f)) {
        return;
    }
    const unsigned a = leaves[q];
    const float4 cc = centre[a];
    const PanelRecord& p = panels[j];
    V3<D1> v[3];
    moving_vertices(p, c, v);
    const V3<D1> ref = fixed3<D1>(make_v3(p.c[0] - cc.x, p.c[1] - cc.y, p.c[2] - cc.z));
    const V3<D1> g = (v[0] + v[1] + v[2]) * D1(1.0f / 3.0f);
    const V3<D1> area = pf::cross(v[1] - v[0], v[2] - v[0]) * D1(0.5f);
    const D1 size = pf::pf_sqrt(pf::dot(area, area));
    const pf::Moments<D1> m = pf::panel_integrals(ref + g, v[0] - g, v[1] - g, v[2] - g, size);
    const pf::Moments<D1> d = pf::doublet_moments(area * (D1(1.0f) / size), m);
    const double* la = L + static_cast<size_t>(a) * pf::kExpansionTerms;
    const float mj = mu[j], sj = sigma[j];
    double f = 0.0;
#pragma unroll
    for (unsigned i = 0; i < pf::kExpansionTerms; ++i) {
        f = fma(la[i], static_cast<double>(sj * m.m[i].d[0] - mj * d.m[i].d[0]), f);
    }
    gv[static_cast<size_t>(j) * 9 + c] += f;
}

// The clusters' centres' terms (as treecode.cpp's tree_centres_shape): each centre's derivative,
// its adjoint expansion's terms of order p + 1, T (kTop a cluster), contracted with its moments
// of order p (A mu's less S sigma's, so negated), into g (3 a cluster), which the host gives
// half to the least and half to the greatest of its panels' vertices along each axis. Term (k0,
// k1, k2) of order o is the o (o + 1) (o + 2) / 6 + x (x + 1) / 2 + x - k1'th, with x = o - k0.
// A thread per cluster.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_centres_shape(const double* __restrict__ T, const float* __restrict__ moments,
                     double* __restrict__ out, unsigned nodes) {
    const unsigned a = blockIdx.x * kGroup + threadIdx.x;
    if (a >= nodes) {
        return;
    }
    constexpr unsigned p = pf::kExpansionOrder, first = p * (p + 1) * (p + 2) / 6;
    const double* t = T + static_cast<size_t>(a) * kTop;
    const float* m = moments + static_cast<size_t>(a) * pf::kExpansionTerms + first;
    double g[3] = {0.0, 0.0, 0.0};
#pragma unroll
    for (unsigned x = 0; x <= p; ++x) {
#pragma unroll
        for (unsigned k1 = 0; k1 <= x; ++k1) {
            const unsigned at = x * (x + 1) / 2 + x - k1, up = (x + 1) * (x + 2) / 2 + x - k1;
            const double mk = -static_cast<double>(m[at]);
            g[0] = fma(static_cast<double>(p - x + 1) * mk, t[at], g[0]);  // k + e_x: as k
            g[1] = fma(static_cast<double>(k1 + 1) * mk, t[up], g[1]);
            g[2] = fma(static_cast<double>(x - k1 + 1) * mk, t[up + 1], g[2]);
        }
    }
#pragma unroll
    for (unsigned c = 0; c < 3; ++c) {
        out[3 * static_cast<size_t>(a) + c] = g[c];
    }
}

// Each unknown's terms the kernels leave out (as shape_terms.cpp's add_target_terms): its target
// moving with its panel's centroid (a third of d/dt, gt's first three rows, to each vertex), a
// Neumann row's scale q moving with it (d/dq, gt's next three, its cotangent), its own source's
// terms, at a Neumann row the limit 2 pi q.n and at its centroid (a trailing edge's lambda for that
// potential is `extra` past its own; gt has `rows` a component), and at a thin sheet's centroid
// its own doublet's velocity weighted by own (mu g; null: none). qb is a further cotangent of q
// (AdjointSeeds::q; null: none). gv gains them (9 per panel). A thread per target and vertex
// coordinate, on dual numbers.
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_target_terms(const PanelRecord* __restrict__ panels, const float4* __restrict__ qn,
                    const float* __restrict__ lambda, const float* __restrict__ sigma,
                    const float4* __restrict__ own, const float4* __restrict__ qb,
                    const double* __restrict__ gt, double* __restrict__ gv, unsigned m,
                    unsigned rows, unsigned extra) {
    const unsigned t = blockIdx.x * kGroup + threadIdx.x, s = t / 9, c = t % 9;
    if (s >= m) {
        return;
    }
    double v = gt[static_cast<size_t>(c % 3) * rows + s] * (1.0 / 3.0);
    const float4 q4 = qn != nullptr ? qn[s] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool neumann = q4.x != 0.0f || q4.y != 0.0f || q4.z != 0.0f;
    const float ls = lambda[s] * sigma[s];
    const bool potential = extra != 0 && s + 2 * extra >= rows;  // it has a row
    const float ps = !neumann ? ls : potential ? lambda[s + extra] * sigma[s] : 0.0f;
    const float4 g4 = own != nullptr ? own[s] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool velocity = g4.x != 0.0f || g4.y != 0.0f || g4.z != 0.0f;
    if (neumann || ls != 0.0f || velocity) {
        V3<D1> x[3];
        moving_vertices(panels[s], c, x);
        const V3<D1> area = pf::cross(x[1] - x[0], x[2] - x[0]) * D1(0.5f);
        const V3<D1> normal = area * pf::pf_rsqrt(pf::dot(area, area));
        D1 f(0.0f);
        if (neumann) {
            const V3<D1> q = row_scale(x[0], x[1], x[2]);
            const float4 b = qb != nullptr ? qb[s] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const V3<D1> g = fixed3<D1>(make_v3(static_cast<float>(gt[3 * rows + s]) + b.x,
                                                static_cast<float>(gt[4 * rows + s]) + b.y,
                                                static_cast<float>(gt[5 * rows + s]) + b.z));
            f = pf::dot(g, q);
            if (ls != 0.0f) {
                f = f + D1(ls * 6.28318530717958648f) * pf::dot(q, normal);
            }
        }
        if (ps != 0.0f) {
            const V3<D1> centroid = (x[0] + x[1] + x[2]) * D1(1.0f / 3.0f);
            f = f + D1(ps) * pf::source_doublet(centroid, x[0], x[1], x[2], normal, area).source;
        }
        if (velocity) {  // a sheet's sigma is zero
            const V3<D1> centroid = (x[0] + x[1] + x[2]) * D1(1.0f / 3.0f);
            f = f + pf::dot(fixed3<D1>(make_v3(g4.x, g4.y, g4.z)),
                            pf::solid_angle_grad(centroid, x[0], x[1], x[2]));
        }
        v += f.d[0];
    }
    gv[static_cast<size_t>(s) * 9 + c] += v;
}
