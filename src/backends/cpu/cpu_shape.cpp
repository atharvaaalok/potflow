// The shape derivatives of the CPU operators and flow field (Backend::shape, for Solver::gradient):
// of lambda^T (S sigma - A mu) and of weighted flow-field velocities, with respect to the targets,
// the panels' vertices and the wake strips' ends. Compiled once per instruction set, as
// cpu_kernels.cpp.
//
// Each term is differentiated as the kernels evaluate it: the same lists, and per batch the same
// choices of point forms and exact kernels. The targets' side gathers each batch's sources, as the
// operators do; the sources' side gathers the batches listing each panel, strip or cluster, as
// their transposes do (cpu_adjoint.cpp): neither needs atomics. Dirichlet rows take closed forms
// (the gradient kernels for targets, kernels/shape.hpp for vertices); thin sheets' Neumann rows
// and the flow field, whose terms are derivatives along a vector of those, take them on dual
// numbers with that vector their one tangent (along, below), and the strips' few pairs there
// dual numbers through the kernels themselves.
#include "backends/cpu/cpu_common.hpp"
#include "kernels/dual.hpp"
#include "kernels/shape.hpp"

namespace potflow::detail::cpu {
namespace {

using M = pf::Mask<W>;
using D1 = pf::Dual<B, 1>;
using D6 = pf::Dual<B, 6>;

V zero() { return pf::make_v3(B(0.0f), B(0.0f), B(0.0f)); }
V select(M m, const V& a, const V& b) {
    return pf::make_v3(pf::pf_select(m, a.x, b.x), pf::pf_select(m, a.y, b.y),
                       pf::pf_select(m, a.z, b.z));
}
M nonzero(B x) { return (x < B(0.0f)) | (x > B(0.0f)); }
bool any_nonzero(B x) { return pf::pf_any(nonzero(x)); }
IB load_int(const std::int32_t* p) {
    IB x;
    std::memcpy(&x.v, p, sizeof x.v);
    return x;
}

template <class T>
pf::V3<T> constant(const V& x) {
    return pf::make_v3(T::fixed(x.x), T::fixed(x.y), T::fixed(x.z));
}
// x as variables first, first + 1, first + 2.
template <class T>
pf::V3<T> variable(const V& x, int first) {
    return pf::make_v3(T::variable(x.x, first), T::variable(x.y, first + 1),
                       T::variable(x.z, first + 2));
}
template <class T>
V value(const pf::V3<T>& x) {
    return pf::make_v3(x.x.v, x.y.v, x.z.v);
}

template <class T>
V derivative(const T& x, int first) {
    return pf::make_v3(x.d[first], x.d[first + 1], x.d[first + 2]);
}

// A term w . G(t), G the gradient of a source's potential (a Neumann row's, w = q, or the flow
// field's velocity at a point, w its weight), has d/dw G and d/dt H w (H = grad G, symmetric): G's
// derivative along w, which a dual number with w its one tangent gives with G, where one with a
// tangent per coordinate of t (and of q) would cost several times more.
pf::V3<D1> along(const V& x, const V& v) {
    pf::V3<D1> r = constant<D1>(x);
    r.x.d[0] = v.x, r.y.d[0] = v.y, r.z.d[0] = v.z;
    return r;
}
V tangent(const pf::V3<D1>& g) { return pf::make_v3(g.x.d[0], g.y.d[0], g.z.d[0]); }
pf::V3<D1> pick(M m, const pf::V3<D1>& a, const pf::V3<D1>& b) {
    return pf::make_v3(pf::pf_select(m, a.x, b.x), pf::pf_select(m, a.y, b.y),
                       pf::pf_select(m, a.z, b.z));
}
V vertex(const PanelRecord& p, int k) { return broadcast(k == 0 ? p.o0 : k == 1 ? p.o1 : p.o2); }

// What the operators take for panel p at a batch (rows R): the exact kernels at the near lanes,
// the point forms at the others (exact: some lane is near); r = t - c.
struct Choice {
    bool exact;
    M near;
    V r;
};
template <Rows R>
Choice choose(const Targets& b, const PanelRecord& p) {
    const V r = b.t - broadcast(p.c);
    const M near = pf::dot(r, r) <= near_limit<R>(b, p.far2);
    return {pf::pf_any(near), near, r};
}

// A Neumann row's kernels' gradient times the strengths, sigma G_source - mu G_doublet (q . G
// the row's term; near_doublet<Neumann>, near_source<Neumann> and the point forms), for the
// targets moving along q (dd's tangent), from the targets' offsets dd from the panel's reference
// point and its vertices' o from it, as the CPU kernels take them.
pf::V3<D1> neumann_gradient(const pf::V3<D1>& dd, const V o[3], const Choice& c, float mu,
                            float sigma) {
    const pf::V3<D1> ov[3] = {constant<D1>(o[0]), constant<D1>(o[1]), constant<D1>(o[2])};
    const pf::V3<D1> area = pf::cross(ov[1] - ov[0], ov[2] - ov[0]) * D1(0.5f);
    const pf::V3<D1> r = dd - (ov[0] + ov[1] + ov[2]) * (D1(1.0f) / D1(3.0f));
    const D1 inv = pf::pf_rsqrt(pf::dot(r, r));
    const D1 inv3 = inv * inv * inv;
    const pf::V3<D1> d0 = ov[0] - dd, d1 = ov[1] - dd, d2 = ov[2] - dd;
    pf::V3<D1> g = area * inv3 - r * (D1(3.0f) * pf::dot(area, r) * inv3 * inv * inv);
    if (c.exact) {
        g = pick(c.near, pf::solid_angle_grad_d(d0, d1, d2), g);
    }
    g = g * D1(-mu);
    if (sigma != 0) {
        const D1 inv_a = pf::pf_rsqrt(pf::dot(area, area));
        pf::V3<D1> gs = r * (D1(0.0f) - pf::dot(area, area) * inv_a * inv3);
        if (pf::pf_any(c.near)) {
            gs = pick(c.near, pf::source_doublet_d(d0, d1, d2, area * inv_a, area).source_grad, gs);
        }
        g = g + gs * D1(sigma);
    }
    return g;
}

// d/dv_k of panel p's potential kernels times the strengths, sigma S - mu Omega, at a batch whose
// targets move along u: their values at the targets, and (the tangents) their derivatives along u,
// which are the d/dv_k of u . grad (sigma S - mu Omega), a Neumann row's term for u = q and the
// flow field's velocity's for u its weight (kernels/shape.hpp's closed forms, along one tangent).
// The exact doublet at the lanes `exact`, the exact source at the near ones; r = t - c.
pf::VertexGrad<D1> moving_vertex_grad(const Targets& b, const PanelRecord& p, float area,
                                      const V& r, M exact, M near, const V& u, float mu,
                                      float sigma) {
    const V o[3] = {vertex(p, 0), vertex(p, 1), vertex(p, 2)};
    const pf::V3<D1> ov[3] = {constant<D1>(o[0]), constant<D1>(o[1]), constant<D1>(o[2])};
    const pf::V3<D1> rv = along(r, u), av = constant<D1>(broadcast(p.area));
    const V dd = offset(b.t, b.tl, p), back = zero() - u;
    const pf::V3<D1> d0 = along(o[0] - dd, back), d1 = along(o[1] - dd, back),
                     d2 = along(o[2] - dd, back);
    const auto pick3 = [](M m, const pf::VertexGrad<D1>& x, const pf::VertexGrad<D1>& y) {
        return pf::VertexGrad<D1>{pick(m, x.v0, y.v0), pick(m, x.v1, y.v1), pick(m, x.v2, y.v2)};
    };
    pf::VertexGrad<D1> g{};
    if (mu != 0) {
        g = pf::point_doublet_vertex_grad(rv, av, ov[0], ov[1], ov[2]);
        if (pf::pf_any(exact)) {
            g = pick3(exact, pf::solid_angle_vertex_grad(d0, d1, d2), g);
        }
        g = {g.v0 * D1(-mu), g.v1 * D1(-mu), g.v2 * D1(-mu)};
    } else {
        g.v0 = g.v1 = g.v2 = constant<D1>(zero());
    }
    if (sigma != 0) {
        const pf::V3<D1> normal = av * D1(1.0f / area);
        pf::VertexGrad<D1> s =
            pf::point_source_vertex_grad(rv, D1(area), normal, ov[0], ov[1], ov[2]);
        if (pf::pf_any(near)) {
            s = pick3(near, pf::source_vertex_grad(d0, d1, d2, normal, av), s);
        }
        g = {g.v0 + s.v0 * D1(sigma), g.v1 + s.v1 * D1(sigma), g.v2 + s.v2 * D1(sigma)};
    }
    return g;
}

// The flow field's velocity kernel times the strengths (panel_velocity_kernels): the point forms,
// the exact kernels at the near lanes.
template <class T>
pf::V3<T> field_velocity(const pf::V3<T>& dd, const pf::V3<T> o[3], M near, float mu,
                         float sigma) {
    const pf::V3<T> area = pf::cross(o[1] - o[0], o[2] - o[0]) * T(0.5f);
    const pf::V3<T> r = dd - (o[0] + o[1] + o[2]) * (T(1.0f) / T(3.0f));
    const T inv = pf::pf_rsqrt(pf::dot(r, r));
    const T inv3 = inv * inv * inv;
    pf::V3<T> gd = area * inv3 - r * (T(3.0f) * pf::dot(area, r) * inv3 * inv * inv);
    const T inv_a = pf::pf_rsqrt(pf::dot(area, area));
    pf::V3<T> gs = r * (T(0.0f) - pf::dot(area, area) * inv_a * inv3);
    if (pf::pf_any(near)) {
        const pf::V3<T> d0 = o[0] - dd, d1 = o[1] - dd, d2 = o[2] - dd;
        const auto pick = [&](const pf::V3<T>& in, const pf::V3<T>& out) {
            return pf::make_v3(pf::pf_select(near, in.x, out.x), pf::pf_select(near, in.y, out.y),
                               pf::pf_select(near, in.z, out.z));
        };
        gd = pick(pf::solid_angle_grad_d(d0, d1, d2), gd);
        if (sigma != 0) {
            gs = pick(pf::source_doublet_d(d0, d1, d2, area * inv_a, area).source_grad, gs);
        }
    }
    return gd * T(mu) - gs * T(sigma);
}

// 3-vectors per lane in float partial sums, moved into double every kShapeTile terms. A target's
// derivatives are sums of far larger terms that nearly cancel (at a trailing edge the panels' and
// the strips'), so partial sums of the operators' kTile terms lost what a rigid move zeroes:
// through the treecode, lift's gradient on a wing summed to 2e-5 of its size, and every 16 terms
// to 1e-6, the kernels' own rounding.
constexpr std::size_t kShapeTile = 16;
struct VSums {
    double acc[3][W] = {};
    V part = zero();
    std::size_t count = 0;
    void add(const V& g) {
        part = part + g;
        if (++count >= kShapeTile) {
            flush();
        }
    }
    void flush() {
        for (int l = 0; l < W; ++l) {
            acc[0][l] += part.x[l], acc[1][l] += part.y[l], acc[2][l] += part.z[l];
        }
        part = zero();
        count = 0;
    }
    void store(double* out, std::size_t i0, std::size_t limit) {
        flush();
        for (int l = 0; l < W; ++l) {
            const std::size_t i = i0 + static_cast<std::size_t>(l);
            if (i < limit) {
                for (int c = 0; c < 3; ++c) {
                    out[3 * i + static_cast<std::size_t>(c)] += acc[c][l];
                }
            }
        }
    }
};

// ---- The operators: targets' side --------------------------------------------------------------

template <Rows R>
M dirichlet_lanes(const Targets& b) {
    if constexpr (R == Rows::Mixed) {
        return !b.neumann;
    } else {
        return B(0.0f) <= B(0.0f);
    }
}

// Panel j's terms at a batch: st gains lambda d/dt, sq lambda d/dq.
template <Rows R>
void target_panel(const Data& d, const ShapeSeeds& s, const Targets& b, B lam, IB self,
                  std::size_t j, VSums& st, VSums& sq) {
    const float mu = s.mu[j], sigma = s.sigma[j];
    if (mu == 0 && sigma == 0) {
        return;
    }
    const PanelRecord& p = d.panels[j];
    const Choice c = choose<R>(b, p);
    const M other = !(self == IB(static_cast<std::int32_t>(j)));
    if constexpr (R != Rows::Neumann) {
        // A Dirichlet row's: the gradients of the doublet's and the source's potentials.
        const V area = broadcast(p.area);
        const B inv = pf::pf_rsqrt(pf::dot(c.r, c.r));
        const B inv3 = inv * inv * inv;
        V g = area * inv3 - c.r * (B(3.0f) * pf::dot(area, c.r) * inv3 * inv * inv);
        Corners k{};
        if (c.exact) {
            k = corners(p, offset(b.t, b.tl, p));
            g = select(c.near, pf::solid_angle_grad_d(k.d0, k.d1, k.d2), g);
        }
        g = g * B(-mu);
        if (sigma != 0) {
            V gs = c.r * (B(0.0f) - B(d.area[j]) * inv3);
            if (pf::pf_any(c.near)) {
                if (!c.exact) {
                    k = corners(p, offset(b.t, b.tl, p));
                }
                const float inv_a = 1.0f / d.area[j];
                const V normal = pf::make_v3(B(p.area[0] * inv_a), B(p.area[1] * inv_a),
                                             B(p.area[2] * inv_a));
                const V exact = pf::source_doublet_d(k.d0, k.d1, k.d2, normal, area).source_grad;
                gs = select(c.near, exact, gs);
            }
            g = g + gs * B(sigma);
        }
        st.add(select(other & nonzero(lam) & dirichlet_lanes<R>(b), g * lam, zero()));
    }
    if constexpr (R != Rows::Dirichlet) {
        const V o[3] = {vertex(p, 0), vertex(p, 1), vertex(p, 2)};
        const pf::V3<D1> g = neumann_gradient(along(offset(b.t, b.tl, p), b.q), o, c, mu, sigma);
        const M lanes = other & nonzero(lam) & b.neumann;
        st.add(select(lanes, tangent(g) * lam, zero()));
        sq.add(select(lanes, value(g) * lam, zero()));
    }
}

// Strip w's: -sw lambda times its kernel's derivatives; tq gains their moment about a.
template <Rows R>
void target_strip(const Data& d, const ShapeSeeds& s, const Targets& b, B lam, std::size_t w,
                  VSums& st, VSums& sq, VSums& tq) {
    const float sw = s.sw[w];
    if (sw == 0) {
        return;
    }
    const StripRecord& rec = d.strips[w];
    const V e = broadcast(d.dir), l = broadcast(rec.l);
    const V da = (broadcast(rec.a) - b.t) + (broadcast(rec.a_lo) - b.tl);
    const B weight = lam * B(-sw);
    const V ta = zero() - da;
    if constexpr (R != Rows::Neumann) {
        const M lanes = nonzero(lam) & dirichlet_lanes<R>(b);
        const V gt = pf::solid_angle_strip_grad_r(da, l, e) * weight;
        st.add(select(lanes, gt, zero()));
        tq.add(select(lanes, pf::cross(ta, gt), zero()));
    }
    if constexpr (R != Rows::Dirichlet) {
        const pf::V3<D1> g =
            pf::solid_angle_strip_grad_r(along(da, zero() - b.q), constant<D1>(l), constant<D1>(e));
        const M lanes = nonzero(lam) & b.neumann;
        const V gt = tangent(g) * weight, gq = value(g) * weight;
        st.add(select(lanes, gt, zero()));
        sq.add(select(lanes, gq, zero()));
        tq.add(select(lanes, pf::cross(ta, gt) + pf::cross(b.q, gq), zero()));
    }
}

// Cluster a's expansion (moments mc): lambda times its derivatives.
template <Rows R>
void target_cluster(const TreeCode& tc, const float* mc, const Targets& b, B lam, std::size_t a,
                    VSums& st, VSums& sq) {
    const V r = b.t - broadcast(&tc.center[4 * a]);
    if constexpr (R != Rows::Neumann) {
        const V g = pf::expansion_gradient(r, pf::pf_rsqrt(pf::dot(r, r)), mc);
        st.add(select(nonzero(lam) & dirichlet_lanes<R>(b), g * lam, zero()));
    }
    if constexpr (R != Rows::Dirichlet) {
        const pf::V3<D1> rv = along(r, b.q);
        const pf::V3<D1> g = pf::expansion_gradient(rv, pf::pf_rsqrt(pf::dot(rv, rv)), mc);
        const M lanes = nonzero(lam) & b.neumann;
        st.add(select(lanes, tangent(g) * lam, zero()));
        sq.add(select(lanes, value(g) * lam, zero()));
    }
}

// Strip cluster a's (moments mc), in the frame f: -lambda times its derivatives; tq gains their
// moment about its centre.
template <Rows R>
void target_strip_cluster(const TreeCode& tc, const V f[3], const float* mc, const Targets& b,
                          B lam, std::size_t a, VSums& st, VSums& sq, VSums& tq) {
    const V r = b.t - broadcast(&tc.strip_center[4 * a]);
    const B weight = B(0.0f) - lam;
    if constexpr (R != Rows::Neumann) {
        const V rf = to_frame(f, r);
        const V gr = pf::strip_expansion_gradient(rf, pf::pf_rsqrt(pf::dot(rf, rf)), mc);
        const V g = (f[0] * gr.x + f[1] * gr.y + f[2] * gr.z) * weight;
        const M lanes = nonzero(lam) & dirichlet_lanes<R>(b);
        st.add(select(lanes, g, zero()));
        tq.add(select(lanes, pf::cross(r, g), zero()));
    }
    if constexpr (R != Rows::Dirichlet) {
        const pf::V3<D1> rf = along(to_frame(f, r), to_frame(f, b.q));
        const pf::V3<D1> gr = pf::strip_expansion_gradient(rf, pf::pf_rsqrt(pf::dot(rf, rf)), mc);
        const V gf = tangent(gr), vf = value(gr);
        const M lanes = nonzero(lam) & b.neumann;
        const V gt = (f[0] * gf.x + f[1] * gf.y + f[2] * gf.z) * weight;
        const V gq = (f[0] * vf.x + f[1] * vf.y + f[2] * vf.z) * weight;
        st.add(select(lanes, gt, zero()));
        sq.add(select(lanes, gq, zero()));
        tq.add(select(lanes, pf::cross(r, gt) + pf::cross(b.q, gq), zero()));
    }
}

void targets(const Data& d, const TreeCode* tc, const ShapeSeeds& s, double* gt, double* gq,
             double* tq) {
    for_batches(d.npad, [&](std::size_t i0) {
        VSums st, sq, sm;
        const auto add = [&](std::size_t row) {
            const B lam = B::load(s.lambda + row);
            if (!any_nonzero(lam)) {
                return;
            }
            const Targets b = load_targets(d, row);
            const IB self = lane_index(i0);
            with_rows(b.rows, [&]<Rows R>() {
                if (tc == nullptr) {
                    for (std::size_t j = 0; j < d.n; ++j) {
                        target_panel<R>(d, s, b, lam, self, j, st, sq);
                    }
                    for (std::size_t w = 0; w < d.strips.size(); ++w) {
                        target_strip<R>(d, s, b, lam, w, st, sq, sm);
                    }
                    return;
                }
                const std::size_t g = i0 / kTreeGroup;
                for (std::uint32_t q = tc->near_offset[g]; q < tc->near_offset[g + 1]; q += 2) {
                    for (std::size_t j = tc->near[q]; j < tc->near[q + 1]; ++j) {
                        target_panel<R>(d, s, b, lam, self, j, st, sq);
                    }
                }
                for (std::uint32_t f = tc->far_offset[g]; f < tc->far_offset[g + 1]; ++f) {
                    const std::size_t a = tc->far[f];
                    target_cluster<R>(*tc, s.moments + a * kTreeTerms, b, lam, a, st, sq);
                }
                if (tc->strip_nodes == 0) {
                    return;
                }
                const V fr[3] = {broadcast(&tc->frame[0]), broadcast(&tc->frame[3]),
                                 broadcast(&tc->frame[6])};
                for (std::uint32_t k = tc->strip_far_offset[g]; k < tc->strip_far_offset[g + 1];
                     ++k) {
                    const std::size_t a = tc->strip_far[k];
                    target_strip_cluster<R>(*tc, fr, s.strip_moments + a * kTreeTerms, b, lam, a,
                                            st, sq, sm);
                }
                for (std::uint32_t k = tc->strip_near_offset[g]; k < tc->strip_near_offset[g + 1];
                     k += 2) {
                    for (std::size_t w = tc->strip_near[k]; w < tc->strip_near[k + 1]; ++w) {
                        target_strip<R>(d, s, b, lam, w, st, sq, sm);
                    }
                }
            });
        };
        add(i0);
        if (const std::size_t row = d.potential_row(i0); row >= d.npad && d.rows > d.npad) {
            add(row);
        }
        st.store(gt, i0, d.m);
        if (gq != nullptr) {
            sq.store(gq, i0, d.m);
        }
        sm.store(tq, i0, d.m);
    });
}

// ---- The operators: sources' side --------------------------------------------------------------

// Panel j's vertices' derivatives (g[k], d/dv_k) of its terms at a batch, times lambda.
template <Rows R>
void source_panel(const Data& d, const ShapeSeeds& s, const Targets& b, B lam, IB self,
                  std::size_t j, V g[3]) {
    const float mu = s.mu[j], sigma = s.sigma[j];
    const PanelRecord& p = d.panels[j];
    const Choice c = choose<R>(b, p);
    const M other = !(self == IB(static_cast<std::int32_t>(j)));
    const V o[3] = {vertex(p, 0), vertex(p, 1), vertex(p, 2)};
    if constexpr (R != Rows::Neumann) {
        V h[3] = {zero(), zero(), zero()};
        Corners dk{};
        if (c.exact || (sigma != 0 && pf::pf_any(c.near))) {
            dk = corners(p, offset(b.t, b.tl, p));
        }
        if (mu != 0) {
            pf::VertexGrad<B> v =
                pf::point_doublet_vertex_grad(c.r, broadcast(p.area), o[0], o[1], o[2]);
            if (c.exact) {
                const pf::VertexGrad<B> x = pf::solid_angle_vertex_grad(dk.d0, dk.d1, dk.d2);
                v = {select(c.near, x.v0, v.v0), select(c.near, x.v1, v.v1),
                     select(c.near, x.v2, v.v2)};
            }
            h[0] = v.v0 * B(-mu), h[1] = v.v1 * B(-mu), h[2] = v.v2 * B(-mu);
        }
        if (sigma != 0) {
            const float inv_a = 1.0f / d.area[j];
            const V normal =
                pf::make_v3(B(p.area[0] * inv_a), B(p.area[1] * inv_a), B(p.area[2] * inv_a));
            const pf::VertexGrad<B> v =
                pf::point_source_vertex_grad(c.r, B(d.area[j]), normal, o[0], o[1], o[2]);
            V e[3] = {v.v0, v.v1, v.v2};
            if (pf::pf_any(c.near)) {
                const pf::VertexGrad<B> x =
                    pf::source_vertex_grad(dk.d0, dk.d1, dk.d2, normal, broadcast(p.area));
                e[0] = select(c.near, x.v0, e[0]);
                e[1] = select(c.near, x.v1, e[1]);
                e[2] = select(c.near, x.v2, e[2]);
            }
            for (int k = 0; k < 3; ++k) {
                h[k] = h[k] + e[k] * B(sigma);
            }
        }
        const M lanes = other & nonzero(lam) & dirichlet_lanes<R>(b);
        for (int k = 0; k < 3; ++k) {
            g[k] = g[k] + select(lanes, h[k] * lam, zero());
        }
    }
    if constexpr (R != Rows::Dirichlet) {
        const pf::VertexGrad<D1> v =
            moving_vertex_grad(b, p, d.area[j], c.r, c.near, c.near, b.q, mu, sigma);
        const M lanes = other & nonzero(lam) & b.neumann;
        g[0] = g[0] + select(lanes, tangent(v.v0) * lam, zero());
        g[1] = g[1] + select(lanes, tangent(v.v1) * lam, zero());
        g[2] = g[2] + select(lanes, tangent(v.v2) * lam, zero());
    }
}

// Panels [j0, j1) of a leaf (at most kLeafSize) against the batches: gv gains their parts.
void source_panels(const Data& d, const ShapeSeeds& s, std::size_t j0, std::size_t j1,
                   const Batches& batches, double* gv) {
    double acc[kLeafSize][9] = {};
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        V part[kLeafSize][3];
        for (auto& pj : part) {
            pj[0] = pj[1] = pj[2] = zero();
        }
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const B lam = B::load(s.lambda + i0);
            if (!any_nonzero(lam)) {
                continue;
            }
            const Targets b = load_targets(d, i0);
            const IB self = lane_index(b.first);
            with_rows(b.rows, [&]<Rows R>() {
                for (std::size_t j = j0; j < j1; ++j) {
                    if (s.mu[j] != 0 || s.sigma[j] != 0) {
                        source_panel<R>(d, s, b, lam, self, j, part[j - j0]);
                    }
                }
            });
        }
        for (std::size_t j = j0; j < j1; ++j) {
            for (int k = 0; k < 3; ++k) {
                acc[j - j0][3 * k] += lanes(part[j - j0][k].x);
                acc[j - j0][3 * k + 1] += lanes(part[j - j0][k].y);
                acc[j - j0][3 * k + 2] += lanes(part[j - j0][k].z);
            }
        }
    });
    for (std::size_t j = j0; j < j1; ++j) {
        for (int c = 0; c < 9; ++c) {
            gv[9 * j + static_cast<std::size_t>(c)] += acc[j - j0][c];
        }
    }
}

// Strip w against the batches: gs gains d/da and d/db of -sw lambda times its kernel.
void source_strip(const Data& d, const ShapeSeeds& s, std::size_t w, const Batches& batches,
                  double* gs) {
    const float sw = s.sw[w];
    if (sw == 0) {
        return;
    }
    const StripRecord& rec = d.strips[w];
    const V e = broadcast(d.dir), l = broadcast(rec.l);
    double acc[6] = {};
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        V ga = zero(), gb = zero();
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const B lam = B::load(s.lambda + i0);
            if (!any_nonzero(lam)) {
                continue;
            }
            const Targets b = load_targets(d, i0);
            const B weight = lam * B(-sw);
            const V da = (broadcast(rec.a) - b.t) + (broadcast(rec.a_lo) - b.tl);
            with_rows(b.rows, [&]<Rows R>() {
                if constexpr (R != Rows::Neumann) {
                    const pf::EndGrad<B> g = pf::strip_end_grad(da, l, e);
                    const M lanes = nonzero(lam) & dirichlet_lanes<R>(b);
                    ga = ga + select(lanes, g.a * weight, zero());
                    gb = gb + select(lanes, g.b * weight, zero());
                }
                if constexpr (R != Rows::Dirichlet) {
                    const pf::V3<D6> dav = constant<D6>(da) + variable<D6>(zero(), 0);
                    const pf::V3<D6> lv =
                        constant<D6>(l) + variable<D6>(zero(), 3) - variable<D6>(zero(), 0);
                    const D6 f = pf::dot(constant<D6>(b.q),
                                         pf::solid_angle_strip_grad_r(dav, lv, constant<D6>(e)));
                    const M lanes = nonzero(lam) & b.neumann;
                    ga = ga + select(lanes, derivative(f, 0) * weight, zero());
                    gb = gb + select(lanes, derivative(f, 3) * weight, zero());
                }
            });
        }
        acc[0] += lanes(ga.x), acc[1] += lanes(ga.y), acc[2] += lanes(ga.z);
        acc[3] += lanes(gb.x), acc[4] += lanes(gb.y), acc[5] += lanes(gb.z);
    });
    for (int c = 0; c < 6; ++c) {
        gs[6 * w + static_cast<std::size_t>(c)] += acc[c];
    }
}

void sources(const Data& d, const TreeCode* tc, const InverseLists* v, const ShapeSeeds& s,
             double* gv, double* gs, double* L, double* SL, double* T, double* ST) {
    if (tc == nullptr) {
        const Batches all{nullptr, nullptr, 0, d.rows / W};
        parallel_for((d.n + kLeafSize - 1) / kLeafSize, [&](std::size_t q) {
            const std::size_t j0 = q * kLeafSize, j1 = std::min(d.n, j0 + kLeafSize);
            source_panels(d, s, j0, j1, all, gv);
        });
        parallel_for(d.strips.size(), [&](std::size_t w) { source_strip(d, s, w, all, gs); });
        return;
    }
    parallel_for(v->leaf.size(), [&](std::size_t q) {
        const KdTree::Node& nd = d.tree[v->leaf[q]];
        const Batches b{v->near.data() + v->near_offset[q], v->near.data() + v->near_offset[q + 1],
                        0, 0, &d};
        source_panels(d, s, nd.begin, nd.end, b, gv);
    });
    parallel_for(tc->nodes, [&](std::size_t a) {
        const Batches b{v->far.data() + v->far_offset[a], v->far.data() + v->far_offset[a + 1], 0,
                        0, &d};
        cluster_transposed<1, false, true>(d, *tc, a, b, s.lambda, L, T);
    });
    if (tc->strip_nodes == 0) {
        return;
    }
    parallel_for(d.strips.size(), [&](std::size_t w) {
        const Batches b{v->strip_near.data() + v->strip_near_offset[w],
                        v->strip_near.data() + v->strip_near_offset[w + 1], 0, 0, &d};
        source_strip(d, s, w, b, gs);
    });
    parallel_for(tc->strip_nodes, [&](std::size_t a) {
        const Batches b{v->strip_far.data() + v->strip_far_offset[a],
                        v->strip_far.data() + v->strip_far_offset[a + 1], 0, 0, &d};
        cluster_transposed<1, true, true>(d, *tc, a, b, s.lambda, SL, ST);
    });
}

// ---- The flow field ----------------------------------------------------------------------------

V chunk_t(const FieldChunk& f, std::size_t i0) {
    return pf::make_v3(B::load(f.xyz + i0), B::load(f.xyz + f.count + i0),
                       B::load(f.xyz + 2 * f.count + i0));
}
V chunk_tl(const FieldChunk& f, std::size_t i0) {
    return pf::make_v3(B::load(f.xyz + 3 * f.count + i0), B::load(f.xyz + 4 * f.count + i0),
                       B::load(f.xyz + 5 * f.count + i0));
}
V chunk_w(const FieldChunk& f, std::size_t i0) {
    return pf::make_v3(B::load(f.w + i0), B::load(f.w + f.count + i0),
                       B::load(f.w + 2 * f.count + i0));
}

// The lanes with a weight: padding repeats the last point, which may be a panel's centroid.
M weighted(const V& w) { return nonzero(w.x) | nonzero(w.y) | nonzero(w.z); }

// The points' side: d/dx of w . v at the batch of points from i0, from the chunk's group q's
// lists (all sources without).
void field_point_batch(const Data& d, const TreeCode* tc, const FieldLists* l,
                       const FieldChunk& f, const ShapeSeeds& s, std::size_t i0, double* gx,
                       double* tq) {
    const V t = chunk_t(f, i0), tl = chunk_tl(f, i0), w = chunk_w(f, i0);
    const IB self = load_int(f.self + i0);
    const M active = weighted(w);
    VSums sums, sm;
    const auto panel = [&](std::size_t j) {
        const float mu = s.mu[j], sigma = s.sigma[j];
        if (mu == 0 && sigma == 0) {
            return;
        }
        const PanelRecord& p = d.panels[j];
        const V r = t - broadcast(p.c);
        const M near = pf::dot(r, r) <= B(p.far2);
        const pf::V3<D1> o[3] = {constant<D1>(vertex(p, 0)), constant<D1>(vertex(p, 1)),
                                 constant<D1>(vertex(p, 2))};
        const pf::V3<D1> v = field_velocity(along(offset(t, tl, p), w), o, near, mu, sigma);
        sums.add(select(active & !(self == IB(static_cast<std::int32_t>(j))), tangent(v), zero()));
    };
    const V e = broadcast(d.dir);
    const auto strip = [&](std::size_t k) {
        const StripRecord& rec = d.strips[k];
        const V da = (broadcast(rec.a) - t) + (broadcast(rec.a_lo) - tl);
        const pf::V3<D1> v = pf::solid_angle_strip_grad_r(
            along(da, zero() - w), constant<D1>(broadcast(rec.l)), constant<D1>(e));
        const B sw(s.sw[k]);
        const V g = tangent(v) * sw;
        sums.add(select(active, g, zero()));
        sm.add(select(active, pf::cross(zero() - da, g) + pf::cross(w, value(v) * sw), zero()));
    };
    if (tc == nullptr) {
        for (std::size_t j = 0; j < d.n; ++j) {
            panel(j);
        }
        for (std::size_t k = 0; k < d.strips.size(); ++k) {
            strip(k);
        }
    } else {
        const std::size_t q = i0 / kTreeGroup;
        for (std::uint32_t k = l->near_offset[q]; k < l->near_offset[q + 1]; k += 2) {
            for (std::size_t j = l->near[k]; j < l->near[k + 1]; ++j) {
                panel(j);
            }
        }
        for (std::uint32_t k = l->far_offset[q]; k < l->far_offset[q + 1]; ++k) {
            const std::size_t a = l->far[k];
            const pf::V3<D1> rv = along(t - broadcast(&tc->center[4 * a]), w);
            const pf::V3<D1> v = pf::expansion_gradient(rv, pf::pf_rsqrt(pf::dot(rv, rv)),
                                                        s.moments + a * kTreeTerms);
            sums.add(select(active, tangent(v), zero()));
        }
        if (tc->strip_nodes > 0) {
            const V fr[3] = {broadcast(&tc->frame[0]), broadcast(&tc->frame[3]),
                             broadcast(&tc->frame[6])};
            const V wf = to_frame(fr, w);
            for (std::uint32_t k = l->strip_far_offset[q]; k < l->strip_far_offset[q + 1]; ++k) {
                const std::size_t a = l->strip_far[k];
                const V r = t - broadcast(&tc->strip_center[4 * a]);
                const pf::V3<D1> rf = along(to_frame(fr, r), wf);
                const pf::V3<D1> vf = pf::strip_expansion_gradient(
                    rf, pf::pf_rsqrt(pf::dot(rf, rf)), s.strip_moments + a * kTreeTerms);
                const V gf = tangent(vf), vff = value(vf);
                const V g = fr[0] * gf.x + fr[1] * gf.y + fr[2] * gf.z;
                const V v = fr[0] * vff.x + fr[1] * vff.y + fr[2] * vff.z;
                sums.add(select(active, g, zero()));
                sm.add(select(active, pf::cross(r, g) + pf::cross(w, v), zero()));
            }
            for (std::uint32_t k = l->strip_near_offset[q]; k < l->strip_near_offset[q + 1];
                 k += 2) {
                for (std::size_t w2 = l->strip_near[k]; w2 < l->strip_near[k + 1]; ++w2) {
                    strip(w2);
                }
            }
        }
    }
    sums.store(gx, i0, f.count);
    sm.store(tq, i0, f.count);
}

void field_points(const Data& d, const TreeCode* tc, const FieldLists* l, const FieldChunk& f,
                  const ShapeSeeds& s, double* gx, double* tq) {
    for_batches(f.count, [&](std::size_t i0) {
        if (any_nonzero(B::load(f.w + i0)) || any_nonzero(B::load(f.w + f.count + i0)) ||
            any_nonzero(B::load(f.w + 2 * f.count + i0))) {
            field_point_batch(d, tc, l, f, s, i0, gx, tq);
        }
    });
}

// The sources' side: panels [j0, j1) against the batches of points.
void field_panels(const Data& d, const FieldChunk& f, const ShapeSeeds& s, std::size_t j0,
                  std::size_t j1, const Batches& batches, double* gv) {
    double acc[kLeafSize][9] = {};
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        V part[kLeafSize][3];
        for (auto& pj : part) {
            pj[0] = pj[1] = pj[2] = zero();
        }
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const V t = chunk_t(f, i0), tl = chunk_tl(f, i0), w = chunk_w(f, i0);
            const IB self = load_int(f.self + i0);
            for (std::size_t j = j0; j < j1; ++j) {
                const float mu = s.mu[j], sigma = s.sigma[j];
                if (mu == 0 && sigma == 0) {
                    continue;
                }
                const PanelRecord& p = d.panels[j];
                const V r = t - broadcast(p.c);
                const M near = pf::dot(r, r) <= B(p.far2);
                // w . (mu grad Omega - sigma grad S): its d/dv_k, along w, of mu Omega - sigma S's.
                Targets at;
                at.t = t, at.tl = tl;
                const pf::VertexGrad<D1> v =
                    moving_vertex_grad(at, p, d.area[j], r, near, near, w, -mu, -sigma);
                const M lanes = weighted(w) & !(self == IB(static_cast<std::int32_t>(j)));
                part[j - j0][0] = part[j - j0][0] + select(lanes, tangent(v.v0), zero());
                part[j - j0][1] = part[j - j0][1] + select(lanes, tangent(v.v1), zero());
                part[j - j0][2] = part[j - j0][2] + select(lanes, tangent(v.v2), zero());
            }
        }
        for (std::size_t j = j0; j < j1; ++j) {
            for (int k = 0; k < 3; ++k) {
                acc[j - j0][3 * k] += lanes(part[j - j0][k].x);
                acc[j - j0][3 * k + 1] += lanes(part[j - j0][k].y);
                acc[j - j0][3 * k + 2] += lanes(part[j - j0][k].z);
            }
        }
    });
    for (std::size_t j = j0; j < j1; ++j) {
        for (int c = 0; c < 9; ++c) {
            gv[9 * j + static_cast<std::size_t>(c)] += acc[j - j0][c];
        }
    }
}

void field_strip(const Data& d, const FieldChunk& f, const ShapeSeeds& s, std::size_t k,
                 const Batches& batches, double* gs) {
    const float sw = s.sw[k];
    if (sw == 0) {
        return;
    }
    const StripRecord& rec = d.strips[k];
    const pf::V3<D6> e = constant<D6>(broadcast(d.dir));
    const pf::V3<D6> lv = constant<D6>(broadcast(rec.l)) + variable<D6>(zero(), 3) -
                          variable<D6>(zero(), 0);
    double acc[6] = {};
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        V ga = zero(), gb = zero();
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const V t = chunk_t(f, i0), tl = chunk_tl(f, i0);
            const V da = (broadcast(rec.a) - t) + (broadcast(rec.a_lo) - tl);
            const pf::V3<D6> dav = constant<D6>(da) + variable<D6>(zero(), 0);
            const V w = chunk_w(f, i0);
            const D6 x = pf::dot(constant<D6>(w), pf::solid_angle_strip_grad_r(dav, lv, e));
            ga = ga + select(weighted(w), derivative(x, 0) * B(sw), zero());
            gb = gb + select(weighted(w), derivative(x, 3) * B(sw), zero());
        }
        acc[0] += lanes(ga.x), acc[1] += lanes(ga.y), acc[2] += lanes(ga.z);
        acc[3] += lanes(gb.x), acc[4] += lanes(gb.y), acc[5] += lanes(gb.z);
    });
    for (int c = 0; c < 6; ++c) {
        gs[6 * k + static_cast<std::size_t>(c)] += acc[c];
    }
}

void field_sources(const Data& d, const TreeCode* tc, const InverseLists* v, const FieldChunk& f,
                   const ShapeSeeds& s, double* gv, double* gs, double* L, double* SL, double* T,
                   double* ST) {
    if (tc == nullptr) {
        const Batches all{nullptr, nullptr, 0, f.count / W};
        parallel_for((d.n + kLeafSize - 1) / kLeafSize, [&](std::size_t q) {
            const std::size_t j0 = q * kLeafSize, j1 = std::min(d.n, j0 + kLeafSize);
            field_panels(d, f, s, j0, j1, all, gv);
        });
        parallel_for(d.strips.size(), [&](std::size_t k) { field_strip(d, f, s, k, all, gs); });
        return;
    }
    // As cluster_velocity_t takes the points: their weights in doubles' place.
    const FieldBatch p{f.xyz, f.w, f.count};
    parallel_for(v->leaf.size(), [&](std::size_t q) {
        const KdTree::Node& nd = d.tree[v->leaf[q]];
        const Batches b{v->near.data() + v->near_offset[q],
                        v->near.data() + v->near_offset[q + 1]};
        field_panels(d, f, s, nd.begin, nd.end, b, gv);
    });
    parallel_for(tc->nodes, [&](std::size_t a) {
        const Batches b{v->far.data() + v->far_offset[a], v->far.data() + v->far_offset[a + 1]};
        cluster_velocity_t<false, true>(*tc, a, b, p, L, T);
    });
    if (tc->strip_nodes == 0) {
        return;
    }
    parallel_for(d.strips.size(), [&](std::size_t k) {
        const Batches b{v->strip_near.data() + v->strip_near_offset[k],
                        v->strip_near.data() + v->strip_near_offset[k + 1]};
        field_strip(d, f, s, k, b, gs);
    });
    parallel_for(tc->strip_nodes, [&](std::size_t a) {
        const Batches b{v->strip_far.data() + v->strip_far_offset[a],
                        v->strip_far.data() + v->strip_far_offset[a + 1]};
        cluster_velocity_t<true, true>(*tc, a, b, p, SL, ST);
    });
}

}  // namespace

#define POTFLOW_CAT2(a, b) a##b
#define POTFLOW_CAT(a, b) POTFLOW_CAT2(a, b)

const ShapeKernels& POTFLOW_CAT(shape_kernels_, POTFLOW_ISA)() {
    static const ShapeKernels k{targets, sources, field_points, field_sources};
    return k;
}

}  // namespace potflow::detail::cpu
