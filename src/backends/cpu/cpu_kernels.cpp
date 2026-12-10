// CPU SIMD kernels. This file is compiled once per instruction set, with POTFLOW_ISA naming it
// (generic, avx2, avx512: the entry point is kernels_<isa>) and POTFLOW_WIDTH the float lanes.
//
// Each SIMD lane is a different target (collocation or field point); each source panel is broadcast
// to all lanes, so there are no gathers. A batch of targets takes the cheap far-field forms for a
// source panel when every lane is far from it, and the exact kernels otherwise. Thin sheets'
// targets (Neumann rows) take each kernel's derivative along their scaled normal q instead of its
// value; a batch holding both kinds (where sheets and bodies meet in the sort) evaluates both.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <vector>

#include "backends/cpu/batch.hpp"
#include "backends/cpu/cpu_kernels.hpp"
#include "core/parallel.hpp"
#include "kernels/panel.hpp"

#ifndef POTFLOW_ISA
#error "POTFLOW_ISA must name this kernel set"
#endif

namespace potflow::detail::cpu {
namespace {

constexpr int W = POTFLOW_WIDTH;
using B = pf::Batch<W>;
using IB = pf::IBatch<W>;
using V = pf::V3<B>;

// Partial sums move from float lanes into double every kTile source panels, so long sums keep
// double-precision accuracy at float speed.
constexpr std::size_t kTile = 256;

V broadcast(const float* p) { return pf::make_v3(B(p[0]), B(p[1]), B(p[2])); }

V targets(const Data& d, std::size_t i0) {
    return pf::make_v3(B::load(&d.tx[i0]), B::load(&d.ty[i0]), B::load(&d.tz[i0]));
}

V target_lo(const Data& d, std::size_t i0) {
    return pf::make_v3(B::load(&d.lx[i0]), B::load(&d.ly[i0]), B::load(&d.lz[i0]));
}

IB lane_index(std::size_t i0) {
    IB idx;
    for (int l = 0; l < W; ++l) {
        idx.v[l] = static_cast<std::int32_t>(i0) + l;
    }
    return idx;
}

// The rows a batch of targets holds: Dirichlet (closed bodies), Neumann (thin sheets) or both.
enum class Rows { Dirichlet, Neumann, Mixed };

// A batch of targets: points (t + tl, two floats), Neumann vectors q (zero in Dirichlet lanes),
// which lanes are Neumann, and far2's factor for each (Data::reach).
struct Targets {
    V t, tl, q;
    B reach;
    pf::Mask<W> neumann;
    Rows rows = Rows::Dirichlet;
};

Targets load_targets(const Data& d, std::size_t i0) {
    Targets b;
    b.t = targets(d, i0);
    b.tl = target_lo(d, i0);
    b.q = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
    b.reach = B(1.0f);
    b.neumann = B(0.0f) > B(0.0f);
    if (!d.qx.empty()) {
        b.q = pf::make_v3(B::load(&d.qx[i0]), B::load(&d.qy[i0]), B::load(&d.qz[i0]));
        b.reach = B::load(&d.reach[i0]);
        b.neumann = pf::dot(b.q, b.q) > B(0.0f);
        b.rows = !pf::pf_any(b.neumann)  ? Rows::Dirichlet
                 : !pf::pf_any(!b.neumann) ? Rows::Neumann
                                           : Rows::Mixed;
    }
    return b;
}

// The squared distance within which a source panel takes its exact kernels: far2, wider at thin
// sheets' lanes (kSheetFar2).
template <Rows R>
B near_limit(const Targets& b, float far2) {
    if constexpr (R == Rows::Dirichlet) {
        return B(far2);
    } else {
        return B(far2) * b.reach;
    }
}

// A kernel's value at Dirichlet lanes and its derivative at Neumann ones, computing only what the
// batch's rows need: value() and derivative() are callables returning B.
template <Rows R, class Value, class Derivative>
B by_rows(const Targets& b, Value&& value, Derivative&& derivative) {
    if constexpr (R == Rows::Dirichlet) {
        return value();
    } else if constexpr (R == Rows::Neumann) {
        return derivative();
    } else {
        return pf::pf_select(b.neumann, derivative(), value());
    }
}

// Points t + tl (two floats each) relative to panel p's reference point: float keeps its relative
// precision at the panel's scale wherever the panel is.
V offset(V t, V tl, const PanelRecord& p) { return (t - broadcast(p.c)) + tl; }

// Panel p's vertices relative to points at offset dd from its reference point.
struct Corners {
    V d0, d1, d2;
};

Corners corners(const PanelRecord& p, V dd) {
    return {broadcast(p.o0) - dd, broadcast(p.o1) - dd, broadcast(p.o2) - dd};
}

// pf::solid_angle_r's precise path: the lanes' solid angles in double from the targets' and the
// panel's positions to about 48 bits. Rare (about 0.2 lanes per target on a wing), so lane by lane.
struct Precise {
    const V& t;
    const V& tl;
    const PanelRecord& p;
    const PanelLo& lo;
    B operator()(B omega, pf::Mask<W> lanes) const {
        using D3 = pf::V3<double>;
        auto ff = [](const float* hi, const float* lo_) {
            return pf::make_v3(double(hi[0]) + lo_[0], double(hi[1]) + lo_[1],
                               double(hi[2]) + lo_[2]);
        };
        const D3 o0 = ff(p.o0, lo.o0), o1 = ff(p.o1, lo.o1), o2 = ff(p.o2, lo.o2);
        for (int l = 0; l < W; ++l) {
            if (lanes.v[l] == 0) {
                continue;
            }
            const D3 dd = pf::make_v3((double(t.x[l]) - p.c[0]) + tl.x[l],
                                      (double(t.y[l]) - p.c[1]) + tl.y[l],
                                      (double(t.z[l]) - p.c[2]) + tl.z[l]);
            omega.v[l] = static_cast<float>(pf::solid_angle_precise(dd, o0, o1, o2));
        }
        return omega;
    }
};

// The exact kernels for one source panel (j) and a batch of targets (the panels self). Needed only
// when some lane is in the panel's near field, so kept out of line: the far-field loop keeps its
// registers. A Neumann lane's own panel needs no special case: its vortex ring's velocity at its
// centroid is finite.
template <Rows R>
[[gnu::noinline]] B near_doublet(const Targets& b, const PanelRecord& p, const PanelLo& lo,
                                 IB self, std::size_t j) {
    const Corners k = corners(p, offset(b.t, b.tl, p));
    return by_rows<R>(
        b,
        [&] {
            const B om = pf::solid_angle_r(
                k.d0, k.d1, k.d2, pf::pf_sqrt(pf::dot(k.d0, k.d0)),
                pf::pf_sqrt(pf::dot(k.d1, k.d1)), pf::pf_sqrt(pf::dot(k.d2, k.d2)),
                broadcast(p.area), Precise{b.t, b.tl, p, lo});
            return pf::pf_select(self == IB(static_cast<std::int32_t>(j)),
                                 B(-2.0f * std::numbers::pi_v<float>), om);
        },
        [&] { return pf::dot(b.q, pf::solid_angle_grad_d(k.d0, k.d1, k.d2)); });
}

// A Neumann lane's own source takes its limit from inside, 2 pi q.n: in float its centroid lies on
// either side of the panel.
template <Rows R>
[[gnu::noinline]] B near_source(const Targets& b, const PanelRecord& p, float inv_a,
                                std::size_t i0, std::size_t j) {
    const V normal = pf::make_v3(B(p.area[0] * inv_a), B(p.area[1] * inv_a), B(p.area[2] * inv_a));
    const Corners c = corners(p, offset(b.t, b.tl, p));
    const auto k = pf::source_doublet_d(c.d0, c.d1, c.d2, normal, broadcast(p.area));
    return by_rows<R>(b, [&] { return k.source; }, [&] {
        return pf::pf_select(lane_index(i0) == IB(static_cast<std::int32_t>(j)),
                             B(2.0f * std::numbers::pi_v<float>) * pf::dot(b.q, normal),
                             pf::dot(b.q, k.source_grad));
    });
}

// Float partial sums of K vectors for a batch of targets. They move into double every kTile terms,
// so long sums keep double-precision accuracy at float speed. Panels that some lane sees in its
// near field wait in a list and take the exact kernels when the sums move: keeping the exact
// kernels out of the far-field loops leaves those their registers.
template <int K>
struct Sums {
    double acc[K][W] = {};
    B part[K];
    std::uint32_t listed[kTile];
    std::size_t m = 0;      // listed panels
    std::size_t count = 0;  // terms in part

    Sums() { clear(); }
    void clear() {
        for (int c = 0; c < K; ++c) {
            part[c] = B(0.0f);
        }
        m = 0;
        count = 0;
    }
    // Moves part, with the listed panels' exact kernels near(j) times strengths s (K x n), into
    // acc.
    template <class Near>
    void flush(const float* s, std::size_t n, Near&& near) {
        for (std::size_t q = 0; q < m; ++q) {
            const std::size_t j = listed[q];
            const B k = near(j);
            for (int c = 0; c < K; ++c) {
                part[c] = part[c] + k * B(s[static_cast<std::size_t>(c) * n + j]);
            }
        }
        for (int c = 0; c < K; ++c) {
            for (int l = 0; l < W; ++l) {
                acc[c][l] += part[c][l];
            }
        }
        clear();
    }
    void store(double* y, std::size_t npad, std::size_t i0) const {
        for (int c = 0; c < K; ++c) {
            for (int l = 0; l < W; ++l) {
                const std::size_t i = static_cast<std::size_t>(c) * npad + i0;
                y[i + static_cast<std::size_t>(l)] = acc[c][l];
            }
        }
    }
};

// Adds the source panels [b, e) times strengths s (K x n). far(j, k) sets k to panel j's point
// form and returns false, or returns true when some lane is in the panel's near field: then the
// panel is listed for the exact kernel near(j).
template <int K, class Far, class Near>
void add_panels(Sums<K>& sums, const float* s, std::size_t n, std::size_t b, std::size_t e,
                Far&& far, Near&& near) {
    for (std::size_t j0 = b; j0 < e;) {
        const std::size_t j1 = std::min(e, j0 + (kTile - sums.count));  // count stays <= kTile
        B part[K];
        for (int c = 0; c < K; ++c) {
            part[c] = sums.part[c];
        }
        std::size_t m = sums.m;
        for (std::size_t j = j0; j < j1; ++j) {
            B k;
            if (far(j, k)) {
                sums.listed[m++] = static_cast<std::uint32_t>(j);
                continue;
            }
            for (int c = 0; c < K; ++c) {
                part[c] = part[c] + k * B(s[static_cast<std::size_t>(c) * n + j]);
            }
        }
        for (int c = 0; c < K; ++c) {
            sums.part[c] = part[c];
        }
        sums.m = m;
        sums.count += j1 - j0;
        if (sums.count >= kTile) {
            sums.flush(s, n, near);
        }
        j0 = j1;
    }
}

// Adds the expansions of the clusters far[f0, f1) with moments (vector, node, term): their values,
// or at Neumann lanes their derivatives along q.
template <int K, Rows R>
void add_clusters(Sums<K>& sums, const TreeCode& tc, const float* moments, std::uint32_t f0,
                  std::uint32_t f1, const Targets& b) {
    for (std::uint32_t f = f0; f < f1; ++f) {
        const std::size_t a = tc.far[f];
        const V r = b.t - broadcast(&tc.center[4 * a]);
        const B inv_r = pf::pf_rsqrt(pf::dot(r, r));
        pf::Taylor<B> ak;
        if constexpr (R == Rows::Dirichlet) {
            ak = pf::taylor(r, inv_r);
        } else if constexpr (R == Rows::Neumann) {
            ak = pf::taylor_derivative(r, inv_r, b.q);
        } else {
            const pf::Taylor<B> value = pf::taylor(r, inv_r);
            ak = pf::taylor_derivative(r, inv_r, b.q);
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                ak.a[i] = pf::pf_select(b.neumann, ak.a[i], value.a[i]);
            }
        }
        for (int c = 0; c < K; ++c) {
            const float* mc = moments + (static_cast<std::size_t>(c) * tc.nodes + a) * kTreeTerms;
            B v = ak.a[0] * B(mc[0]);
            for (std::size_t i = 1; i < kTreeTerms; ++i) {
                v = v + ak.a[i] * B(mc[i]);
            }
            sums.part[c] = sums.part[c] + v;
        }
        if (++sums.count >= kTile) {
            sums.flush(nullptr, 0, [](std::size_t) { return B(0.0f); });  // nothing is listed
        }
    }
}

// The point forms of panel p at a batch of targets r = t - c away (r2 = |r|^2): the doublet's
// dipole and the source's monopole, or at Neumann lanes their derivatives along q.
template <Rows R>
B point_doublet(const Targets& b, const PanelRecord& p, const V& r, B r2) {
    const B inv = pf::pf_rsqrt(r2);
    const B inv3 = inv * inv * inv;
    const V area = broadcast(p.area);
    const B ar = pf::dot(area, r);
    return by_rows<R>(
        b, [&] { return ar * inv3; },
        [&] { return (pf::dot(b.q, area) - B(3.0f) * ar * pf::dot(b.q, r) * (inv * inv)) * inv3; });
}

template <Rows R>
B point_source(const Targets& b, float area, const V& r, B r2) {
    const B inv = pf::pf_rsqrt(r2);
    const B a = B(area);
    return by_rows<R>(
        b, [&] { return a * inv; },
        [&] { return B(0.0f) - a * pf::dot(b.q, r) * (inv * inv * inv); });
}

// The far(j, k) and near(j) kernels of add_panels for the doublet and source operators at a batch
// of targets (first target i0). When some lane is in a panel's near field the whole batch takes
// its exact doublet kernel, accurate at any distance; but lanes outside keep the source's point
// form, since from a sliver of width w the exact source cancels to a relative error of about
// eps r / w (on a fine wing's trailing edge, 0.2% of the lift).
template <Rows R>
auto doublet_kernels(const Data& d, const Targets& b, std::size_t i0) {
    auto far = [&d, &b](std::size_t j, B& k) {
        const PanelRecord& p = d.panels[j];
        const V r = b.t - broadcast(p.c);
        const B r2 = pf::dot(r, r);
        if (pf::pf_any(r2 <= near_limit<R>(b, p.far2))) {
            return true;
        }
        k = point_doublet<R>(b, p, r, r2);
        return false;
    };
    auto near = [&d, &b, self = lane_index(i0)](std::size_t j) {
        return near_doublet<R>(b, d.panels[j], d.lo[j], self, j);
    };
    return std::make_pair(far, near);
}

template <Rows R>
auto source_kernels(const Data& d, const Targets& b, std::size_t i0) {
    auto far = [&d, &b](std::size_t j, B& k) {
        const PanelRecord& p = d.panels[j];
        const V r = b.t - broadcast(p.c);
        const B r2 = pf::dot(r, r);
        if (pf::pf_any(r2 <= near_limit<R>(b, p.far2))) {
            return true;
        }
        k = point_source<R>(b, d.area[j], r, r2);
        return false;
    };
    auto near = [&d, &b, i0](std::size_t j) {
        const PanelRecord& p = d.panels[j];
        const V r = b.t - broadcast(p.c);
        const B r2 = pf::dot(r, r);
        return pf::pf_select(r2 <= near_limit<R>(b, p.far2),
                             near_source<R>(b, p, 1.0f / d.area[j], i0, j),
                             point_source<R>(b, d.area[j], r, r2));
    };
    return std::make_pair(far, near);
}

// A wake strip's kernel at a batch of targets, e the wake's direction.
template <Rows R>
B strip_kernel(const Targets& b, const StripRecord& st, const V& e) {
    const V da = (broadcast(st.a) - b.t) + (broadcast(st.a_lo) - b.tl);
    const V l = broadcast(st.l);
    return by_rows<R>(
        b,
        [&] {
            return pf::solid_angle_strip_r(broadcast(st.a), broadcast(st.a_lo), l,
                                           broadcast(st.l_lo), B(st.inv_l2), b.t, b.tl, e);
        },
        [&] { return pf::dot(b.q, pf::solid_angle_strip_grad_r(da, l, e)); });
}

// Adds the wake strips [w0, w1) with strengths sw (K x strips), without flushing.
template <int K, Rows R>
void add_strip_range(Sums<K>& sums, const Data& d, const Targets& b, const float* sw,
                     std::size_t w0, std::size_t w1) {
    const std::size_t ns = d.strips.size();
    const V e = broadcast(d.dir);
    for (std::size_t w = w0; w < w1; ++w) {
        const B om = strip_kernel<R>(b, d.strips[w], e);
        for (int c = 0; c < K; ++c) {
            sums.part[c] = sums.part[c] + om * B(sw[static_cast<std::size_t>(c) * ns + w]);
        }
    }
}

// Adds every wake strip.
template <int K, Rows R>
void add_strips(Sums<K>& sums, const Data& d, const Targets& b, const float* sw) {
    if (d.strips.empty()) {
        return;
    }
    add_strip_range<K, R>(sums, d, b, sw, 0, d.strips.size());
    sums.flush(nullptr, 0, [](std::size_t) { return B(0.0f); });
}

// r in the frame where the wake streams along z (rows f).
V to_frame(const V f[3], const V& r) {
    return pf::make_v3(pf::dot(f[0], r), pf::dot(f[1], r), pf::dot(f[2], r));
}

// Adds group g's wake strips by the treecode: its strip clusters' expansions (moments smo,
// (vector, node, term)), values or at Neumann lanes derivatives along q, and its near strips.
template <int K, Rows R>
void add_strip_tree(Sums<K>& sums, const Data& d, const TreeCode& tc, const float* smo,
                    std::size_t g, const Targets& b, const float* sw) {
    if (tc.strip_nodes == 0) {
        return;
    }
    const V f[3] = {broadcast(&tc.frame[0]), broadcast(&tc.frame[3]), broadcast(&tc.frame[6])};
    const V q = to_frame(f, b.q);
    for (std::uint32_t k = tc.strip_far_offset[g]; k < tc.strip_far_offset[g + 1]; ++k) {
        const std::size_t a = tc.strip_far[k];
        const V r = to_frame(f, b.t - broadcast(&tc.strip_center[4 * a]));
        const B inv_r = pf::pf_rsqrt(pf::dot(r, r));
        pf::Taylor<B> ak;
        if constexpr (R == Rows::Dirichlet) {
            ak = pf::strip_taylor(r, inv_r);
        } else if constexpr (R == Rows::Neumann) {
            ak = pf::strip_taylor_derivative(r, inv_r, q);
        } else {
            const pf::Taylor<B> value = pf::strip_taylor(r, inv_r);
            ak = pf::strip_taylor_derivative(r, inv_r, q);
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                ak.a[i] = pf::pf_select(b.neumann, ak.a[i], value.a[i]);
            }
        }
        for (int c = 0; c < K; ++c) {
            const float* mc = smo + (static_cast<std::size_t>(c) * tc.strip_nodes + a) * kTreeTerms;
            B v = ak.a[1] * B(mc[1]);  // a doublet layer has no monopole moment
            for (std::size_t i = 2; i < kTreeTerms; ++i) {
                v = v + ak.a[i] * B(mc[i]);
            }
            sums.part[c] = sums.part[c] + v;
        }
    }
    for (std::uint32_t k = tc.strip_near_offset[g]; k < tc.strip_near_offset[g + 1]; k += 2) {
        add_strip_range<K, R>(sums, d, b, sw, tc.strip_near[k], tc.strip_near[k + 1]);
    }
    sums.flush(nullptr, 0, [](std::size_t) { return B(0.0f); });
}

// Splits the target batches over threads in chunks of a few batches.
template <class F>
void for_batches(std::size_t npad, F&& f) {
    const std::size_t nb = npad / W;
    parallel_for_chunks(
        nb, std::max<std::size_t>(1, nb / (64 * static_cast<std::size_t>(num_threads()))),
        [&](std::size_t b0, std::size_t b1) {
            for (std::size_t b = b0; b < b1; ++b) {
                f(b * W);
            }
        });
}

// Runs f.template operator()<R>() for the batch's rows.
template <class F>
void with_rows(Rows rows, F&& f) {
    switch (rows) {
    case Rows::Dirichlet:
        return f.template operator()<Rows::Dirichlet>();
    case Rows::Neumann:
        return f.template operator()<Rows::Neumann>();
    case Rows::Mixed:
        return f.template operator()<Rows::Mixed>();
    }
}

template <int K>
void apply_k(const Data& d, const float* s, const float* sw, double* y) {
    for_batches(d.npad, [&](std::size_t i0) {
        const Targets b = load_targets(d, i0);
        with_rows(b.rows, [&]<Rows R>() {
            Sums<K> sums;
            auto [far, near] = doublet_kernels<R>(d, b, i0);
            add_panels(sums, s, d.n, 0, d.n, far, near);
            sums.flush(s, d.n, near);
            add_strips<K, R>(sums, d, b, sw);
            sums.store(y, d.npad, i0);
        });
    });
}

template <int K>
void source_k(const Data& d, const float* sigma, double* out) {
    for_batches(d.npad, [&](std::size_t i0) {
        const Targets b = load_targets(d, i0);
        with_rows(b.rows, [&]<Rows R>() {
            Sums<K> sums;
            auto [far, near] = source_kernels<R>(d, b, i0);
            add_panels(sums, sigma, d.n, 0, d.n, far, near);
            sums.flush(sigma, d.n, near);
            sums.store(out, d.npad, i0);
        });
    });
}

// The treecode versions: a group's far clusters by expansion, its near leaves panel by panel.
template <int K>
void apply_tree_k(const Data& d, const TreeCode& tc, const float* mo, const float* smo,
                  const float* s, const float* sw, double* y) {
    for_batches(d.npad, [&](std::size_t i0) {
        const Targets b = load_targets(d, i0);
        const std::size_t g = i0 / kTreeGroup;
        with_rows(b.rows, [&]<Rows R>() {
            Sums<K> sums;
            add_clusters<K, R>(sums, tc, mo, tc.far_offset[g], tc.far_offset[g + 1], b);
            auto [far, near] = doublet_kernels<R>(d, b, i0);
            for (std::uint32_t q = tc.near_offset[g]; q < tc.near_offset[g + 1]; q += 2) {
                add_panels(sums, s, d.n, tc.near[q], tc.near[q + 1], far, near);
            }
            sums.flush(s, d.n, near);
            add_strip_tree<K, R>(sums, d, tc, smo, g, b, sw);
            sums.store(y, d.npad, i0);
        });
    });
}

template <int K>
void source_tree_k(const Data& d, const TreeCode& tc, const float* mo, const float* sigma,
                   double* out) {
    for_batches(d.npad, [&](std::size_t i0) {
        const Targets b = load_targets(d, i0);
        const std::size_t g = i0 / kTreeGroup;
        with_rows(b.rows, [&]<Rows R>() {
            Sums<K> sums;
            add_clusters<K, R>(sums, tc, mo, tc.far_offset[g], tc.far_offset[g + 1], b);
            auto [far, near] = source_kernels<R>(d, b, i0);
            for (std::uint32_t q = tc.near_offset[g]; q < tc.near_offset[g + 1]; q += 2) {
                add_panels(sums, sigma, d.n, tc.near[q], tc.near[q + 1], far, near);
            }
            sums.flush(sigma, d.n, near);
            sums.store(out, d.npad, i0);
        });
    });
}

template <template <int> class Fn, class... Args>
void dispatch_k(int k, Args... args) {
    switch (k) {
    case 1:
        return Fn<1>::run(args...);
    case 2:
        return Fn<2>::run(args...);
    case 3:
        return Fn<3>::run(args...);
    case 4:
        return Fn<4>::run(args...);
    case 5:
        return Fn<5>::run(args...);
    case 6:
        return Fn<6>::run(args...);
    default:
        break;
    }
}

template <int K>
struct ApplyFn {
    static void run(const Data& d, const float* s, const float* sw, double* y) {
        apply_k<K>(d, s, sw, y);
    }
};
template <int K>
struct SourceFn {
    static void run(const Data& d, const float* sigma, double* b) { source_k<K>(d, sigma, b); }
};
template <int K>
struct ApplyTreeFn {
    static void run(const Data& d, const TreeCode* tc, const float* mo, const float* smo,
                    const float* s, const float* sw, double* y) {
        apply_tree_k<K>(d, *tc, mo, smo, s, sw, y);
    }
};
template <int K>
struct SourceTreeFn {
    static void run(const Data& d, const TreeCode* tc, const float* mo, const float* sigma,
                    double* b) {
        source_tree_k<K>(d, *tc, mo, sigma, b);
    }
};

void apply(const Data& d, const float* s, const float* sw, double* y, int k) {
    // Batches of up to six right-hand sides share every kernel evaluation.
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<ApplyFn>(kk, d, s + off * d.n, sw + off * d.strips.size(), y + off * d.npad);
    }
}

void source(const Data& d, const float* sigma, double* b, int k) {
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<SourceFn>(kk, d, sigma + off * d.n, b + off * d.npad);
    }
}

void apply_tree(const Data& d, const TreeCode& tc, const float* mo, const float* smo,
                const float* s, const float* sw, double* y, int k) {
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<ApplyTreeFn>(kk, d, &tc, mo + off * tc.nodes * kTreeTerms,
                                smo + off * tc.strip_nodes * kTreeTerms, s + off * d.n,
                                sw + off * d.strips.size(), y + off * d.npad);
    }
}

void source_tree(const Data& d, const TreeCode& tc, const float* mo, const float* sigma,
                 double* b, int k) {
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<SourceTreeFn>(kk, d, &tc, mo + off * tc.nodes * kTreeTerms, sigma + off * d.n,
                                 b + off * d.npad);
    }
}

// Panel j's velocity kernels at a batch of points t + tl, times its strengths: the point forms
// beyond its near field, the exact ones within (lane by lane, as in source_kernels).
V panel_velocity(const Data& d, std::size_t j, const V& t, const V& tl, const float* mu,
                 const float* sigma) {
    const PanelRecord& p = d.panels[j];
    const float a = d.area[j];
    const V area = broadcast(p.area);
    const V r = t - broadcast(p.c);
    const B r2 = pf::dot(r, r);
    V g = pf::solid_angle_grad_far(t, broadcast(p.c), area) * B(mu[j]) -
          pf::source_grad_far(t, broadcast(p.c), B(a)) * B(sigma[j]);
    const auto near = r2 <= B(p.far2);
    if (pf::pf_any(near)) {
        const float inv_a = 1.0f / a;
        const V normal =
            pf::make_v3(B(p.area[0] * inv_a), B(p.area[1] * inv_a), B(p.area[2] * inv_a));
        const Corners c = corners(p, offset(t, tl, p));
        const auto k = pf::source_doublet_d(c.d0, c.d1, c.d2, normal, area);
        const V e =
            pf::solid_angle_grad_d(c.d0, c.d1, c.d2) * B(mu[j]) - k.source_grad * B(sigma[j]);
        g = pf::make_v3(pf::pf_select(near, e.x, g.x), pf::pf_select(near, e.y, g.y),
                        pf::pf_select(near, e.z, g.z));
    }
    return g;
}

// The wake strips' velocity at a batch of points, with strengths sw.
V strips_velocity(const Data& d, const V& t, const V& tl, const float* sw) {
    V part = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
    const V e = broadcast(d.dir);
    for (std::size_t w = 0; w < d.strips.size(); ++w) {
        const StripRecord& st = d.strips[w];
        const V da = (broadcast(st.a) - t) + (broadcast(st.a_lo) - tl);
        part = part + pf::solid_angle_strip_grad_r(da, broadcast(st.l), e) * B(sw[w]);
    }
    return part;
}

// A batch's velocity in float partial sums, moved into double every kTile terms.
struct VelocitySums {
    double acc[3][W] = {};
    V part = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
    std::size_t count = 0;
    void add(const V& g) {
        part = part + g;
        if (++count >= kTile) {
            flush();
        }
    }
    void flush() {
        for (int l = 0; l < W; ++l) {
            acc[0][l] += part.x[l], acc[1][l] += part.y[l], acc[2][l] += part.z[l];
        }
        part = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
        count = 0;
    }
};

void velocity(const Data& d, const float* points, std::size_t m, const float* mu, const float* sw,
              const float* sigma, double* grad) {
    const std::size_t mpad = (m + W - 1) / W * W;
    std::vector<float> px(mpad), py(mpad), pz(mpad), lx(mpad), ly(mpad), lz(mpad);
    for (std::size_t i = 0; i < mpad; ++i) {
        const float* q = points + 6 * std::min(i, m - 1);
        px[i] = q[0], py[i] = q[1], pz[i] = q[2], lx[i] = q[3], ly[i] = q[4], lz[i] = q[5];
    }
    for_batches(mpad, [&](std::size_t i0) {
        const V t = pf::make_v3(B::load(&px[i0]), B::load(&py[i0]), B::load(&pz[i0]));
        const V tl = pf::make_v3(B::load(&lx[i0]), B::load(&ly[i0]), B::load(&lz[i0]));
        VelocitySums sums;
        for (std::size_t j = 0; j < d.n; ++j) {
            sums.add(panel_velocity(d, j, t, tl, mu, sigma));
        }
        sums.flush();
        sums.part = strips_velocity(d, t, tl, sw);
        sums.flush();
        for (int l = 0; l < W; ++l) {
            const std::size_t i = i0 + static_cast<std::size_t>(l);
            if (i < m) {
                for (int c = 0; c < 3; ++c) {
                    grad[3 * i + static_cast<std::size_t>(c)] = sums.acc[c][l];
                }
            }
        }
    });
}

// The treecode version, for groups [g0, g1) of sorted field points: each group's far clusters by
// the gradient of their expansions (moments mo: the doublet layer's less the source layer's), its
// near leaves panel by panel, and its strip clusters (moments smo) and near strips likewise.
void velocity_tree(const Data& d, const TreeCode& tc, const float* mo, const float* smo,
                   const FieldPoints& p, const FieldLists& l, std::size_t g0, std::size_t g1,
                   const float* mu, const float* sw, const float* sigma, double* grad) {
    const V fr[3] = {broadcast(&tc.frame[0]), broadcast(&tc.frame[3]), broadcast(&tc.frame[6])};
    const V e = broadcast(d.dir);
    parallel_for(g1 - g0, [&](std::size_t q) {
        const std::size_t base = (g0 + q) * kTreeGroup;
        for (std::size_t i0 = base; i0 < base + kTreeGroup; i0 += W) {
            const V t = pf::make_v3(B::load(p.x() + i0), B::load(p.y() + i0), B::load(p.z() + i0));
            const V tl =
                pf::make_v3(B::load(p.lx() + i0), B::load(p.ly() + i0), B::load(p.lz() + i0));
            VelocitySums sums;
            for (std::uint32_t f = l.far_offset[q]; f < l.far_offset[q + 1]; ++f) {
                const std::size_t a = l.far[f];
                const V r = t - broadcast(&tc.center[4 * a]);
                sums.add(pf::expansion_gradient(r, pf::pf_rsqrt(pf::dot(r, r)),
                                                mo + a * kTreeTerms));
            }
            for (std::uint32_t k = l.near_offset[q]; k < l.near_offset[q + 1]; k += 2) {
                for (std::size_t j = l.near[k]; j < l.near[k + 1]; ++j) {
                    sums.add(panel_velocity(d, j, t, tl, mu, sigma));
                }
            }
            for (std::uint32_t k = l.strip_far_offset[q]; k < l.strip_far_offset[q + 1]; ++k) {
                const std::size_t a = l.strip_far[k];
                const V r = to_frame(fr, t - broadcast(&tc.strip_center[4 * a]));
                const V gr = pf::strip_expansion_gradient(r, pf::pf_rsqrt(pf::dot(r, r)),
                                                          smo + a * kTreeTerms);
                sums.add(fr[0] * gr.x + fr[1] * gr.y + fr[2] * gr.z);
            }
            for (std::uint32_t k = l.strip_near_offset[q]; k < l.strip_near_offset[q + 1];
                 k += 2) {
                for (std::size_t w = l.strip_near[k]; w < l.strip_near[k + 1]; ++w) {
                    const StripRecord& st = d.strips[w];
                    const V da = (broadcast(st.a) - t) + (broadcast(st.a_lo) - tl);
                    sums.add(pf::solid_angle_strip_grad_r(da, broadcast(st.l), e) * B(sw[w]));
                }
            }
            sums.flush();
            for (int ln = 0; ln < W; ++ln) {
                const std::size_t s = i0 + static_cast<std::size_t>(ln) - g0 * kTreeGroup;
                for (int c = 0; c < 3; ++c) {
                    grad[3 * s + static_cast<std::size_t>(c)] = sums.acc[c][ln];
                }
            }
        }
    });
}

// ---- The block preconditioner (src/backends/blocks.hpp) ----------------------------------------

using Factors = BlockFactors;
constexpr std::size_t kRows = Factors::kRows;  // the LU's panel width too
static_assert(kRows % W == 0);

// Block b's matrix into A (column-major, ld rows): entry (r, c) the exact doublet kernel of its
// panel c at its panel r's collocation point, with the wake strips panel c feeds; zero below its
// size. A batch of its rows at a time against every column, the targets gathered.
void assemble_block(const Data& d, const BlockLayout& L, std::size_t b, float* A) {
    const std::uint32_t* P = L.panel.data() + L.offset[b];
    const std::size_t s = L.offset[b + 1] - L.offset[b], ld = Factors::rows(s);
    const bool sheets = !d.qx.empty();
    std::vector<float> g((sheets ? 10 : 6) * ld);  // the rows' targets; past s, the last's
    for (std::size_t r = 0; r < ld; ++r) {
        const std::uint32_t i = P[std::min(r, s - 1)];
        const float* from[10] = {&d.tx[i], &d.ty[i], &d.tz[i], &d.lx[i], &d.ly[i], &d.lz[i],
                                 nullptr,  nullptr,  nullptr,  nullptr};
        if (sheets) {
            from[6] = &d.qx[i], from[7] = &d.qy[i], from[8] = &d.qz[i], from[9] = &d.reach[i];
        }
        for (std::size_t f = 0; f < (sheets ? 10u : 6u); ++f) {
            g[f * ld + r] = *from[f];
        }
    }
    const V e = broadcast(d.dir);
    for (std::size_t r0 = 0; r0 < ld; r0 += W) {
        Targets t;
        auto at = [&](std::size_t f) { return B::load(&g[f * ld + r0]); };
        t.t = pf::make_v3(at(0), at(1), at(2));
        t.tl = pf::make_v3(at(3), at(4), at(5));
        t.q = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
        t.reach = B(1.0f);
        t.neumann = B(0.0f) > B(0.0f);
        if (sheets) {
            t.q = pf::make_v3(at(6), at(7), at(8));
            t.reach = at(9);
            t.neumann = pf::dot(t.q, t.q) > B(0.0f);
            t.rows = !pf::pf_any(t.neumann)    ? Rows::Dirichlet
                     : !pf::pf_any(!t.neumann) ? Rows::Neumann
                                               : Rows::Mixed;
        }
        IB self;
        for (int l = 0; l < W; ++l) {
            const std::size_t r = std::min(r0 + static_cast<std::size_t>(l), s - 1);
            self.v[l] = static_cast<std::int32_t>(P[r]);
        }
        with_rows(t.rows, [&]<Rows R>() {
            for (std::size_t c = 0; c < s; ++c) {
                const std::size_t j = P[c];
                B a = near_doublet<R>(t, d.panels[j], d.lo[j], self, j);
                for (std::uint32_t w = L.strip_offset[j]; w < L.strip_offset[j + 1]; ++w) {
                    const std::int32_t id = L.strip_of[w];
                    const auto strip = static_cast<std::size_t>(std::abs(id)) - 1;
                    const B om = strip_kernel<R>(t, d.strips[strip], e);
                    a = id > 0 ? a + om : a - om;
                }
                a.store(A + c * ld + r0);
            }
        });
    }
    for (std::size_t c = 0; c < s; ++c) {
        std::fill(A + c * ld + s, A + (c + 1) * ld, 0.0f);
    }
}

// A[r, c) -= L U over rows [r0, ld) and columns [c0, c0 + C), for the panel's columns of L and
// rows of U [k0, k1): RB batches of rows by C columns in registers.
template <int RB, int C>
void update_tile(float* A, std::size_t ld, std::size_t k0, std::size_t k1, std::size_t r,
                 std::size_t c0) {
    B acc[RB][C];
    for (int i = 0; i < RB; ++i) {
        for (int j = 0; j < C; ++j) {
            acc[i][j] = B::load(A + (c0 + j) * ld + r + i * W);
        }
    }
    for (std::size_t k = k0; k < k1; ++k) {
        B l[RB];
        for (int i = 0; i < RB; ++i) {
            l[i] = B::load(A + k * ld + r + i * W);
        }
        for (int j = 0; j < C; ++j) {
            const B u(A[(c0 + j) * ld + k]);
            for (int i = 0; i < RB; ++i) {
                acc[i][j] = acc[i][j] - l[i] * u;
            }
        }
    }
    for (int i = 0; i < RB; ++i) {
        for (int j = 0; j < C; ++j) {
            acc[i][j].store(A + (c0 + j) * ld + r + i * W);
        }
    }
}

template <int C>
void update_columns(float* A, std::size_t ld, std::size_t k0, std::size_t k1, std::size_t c0) {
    std::size_t r = k1;
    for (; r + 2 * W <= ld; r += 2 * W) {
        update_tile<2, C>(A, ld, k0, k1, r, c0);
    }
    for (; r < ld; r += W) {
        update_tile<1, C>(A, ld, k0, k1, r, c0);
    }
}

// LU with partial pivoting of the s x s matrix A (column-major, ld rows, zeros below s), in place,
// right-looking by panels of kRows columns: each panel factored column by column (rows swapped
// whole), its rows of U solved, and the rest updated by the panel's product, a tile at a time.
// Row q of the factors is A's row perm[q].
void factor(float* A, std::size_t s, std::size_t ld, std::uint16_t* perm) {
    for (std::size_t q = 0; q < s; ++q) {
        perm[q] = static_cast<std::uint16_t>(q);
    }
    for (std::size_t k0 = 0; k0 < s; k0 += kRows) {
        const std::size_t k1 = std::min(s, k0 + kRows);
        for (std::size_t k = k0; k < k1; ++k) {
            float* ak = A + k * ld;
            std::size_t p = k;
            for (std::size_t r = k + 1; r < s; ++r) {
                if (std::abs(ak[r]) > std::abs(ak[p])) {
                    p = r;
                }
            }
            if (p != k) {
                for (std::size_t c = 0; c < s; ++c) {
                    std::swap(A[c * ld + k], A[c * ld + p]);
                }
                std::swap(perm[k], perm[p]);
            }
            const float inv = ak[k] != 0.0f ? 1.0f / ak[k] : 0.0f;
            for (std::size_t r = k + 1; r < ld; ++r) {
                ak[r] *= inv;
            }
            for (std::size_t c = k + 1; c < k1; ++c) {
                float* ac = A + c * ld;
                const float u = ac[k];
                for (std::size_t r = k + 1; r < ld; ++r) {
                    ac[r] -= ak[r] * u;
                }
            }
        }
        if (k1 == s) {
            break;
        }
        for (std::size_t c = k1; c < s; ++c) {  // U's rows [k0, k1): L11 is unit lower
            float* ac = A + c * ld;
            for (std::size_t k = k0; k < k1; ++k) {
                const float* ak = A + k * ld;
                for (std::size_t r = k + 1; r < k1; ++r) {
                    ac[r] -= ak[r] * ac[k];
                }
            }
        }
        std::size_t c = k1;
        for (; c + 4 <= s; c += 4) {
            update_columns<4>(A, ld, k0, k1, c);
        }
        for (; c < s; ++c) {
            update_columns<1>(A, ld, k0, k1, c);
        }
    }
}

// Every block assembled and factored where it lies, the largest first (dynamic scheduling then
// ends evenly).
void factor_blocks(const Data& d, Factors& f) {
    const BlockLayout& L = f.layout;
    std::vector<std::uint32_t> by_size(L.blocks());
    for (std::size_t b = 0; b < by_size.size(); ++b) {
        by_size[b] = static_cast<std::uint32_t>(b);
    }
    std::ranges::stable_sort(by_size, [&](std::uint32_t a, std::uint32_t b) {
        return L.offset[a + 1] - L.offset[a] > L.offset[b + 1] - L.offset[b];
    });
    parallel_for_chunks(by_size.size(), 1, [&](std::size_t q0, std::size_t q1) {
        for (std::size_t q = q0; q < q1; ++q) {
            const std::size_t b = by_size[q], s = L.offset[b + 1] - L.offset[b];
            float* A = f.values.get() + f.at[b];
            assemble_block(d, L, b, A);
            factor(A, s, Factors::rows(s), f.perm.data() + L.offset[b]);
        }
    });
}

// x -= A[rows [r0, ld), columns [c0, c1)) x[c0, c1), a batch of rows at a time.
void subtract_columns(const float* A, std::size_t ld, std::size_t c0, std::size_t c1,
                      std::size_t r0, std::size_t r1, float* x) {
    for (std::size_t r = r0; r < r1; r += W) {
        B acc = B::load(x + r);
        for (std::size_t c = c0; c < c1; ++c) {
            acc = acc - B::load(A + c * ld + r) * B(x[c]);
        }
        acc.store(x + r);
    }
}

// Each block's rows of r (its panels' unknowns', an image taking its original's), through its
// factors, kept on its core: in panels of kRows columns, each's triangle then the rows past it.
void solve_blocks(const Data& d, const Factors& f, const double* r, double* z, int k) {
    const BlockLayout& L = f.layout;
    const std::size_t m = d.m;
    parallel_for_chunks(L.blocks(), 1, [&](std::size_t b0, std::size_t b1) {
        std::vector<float> x;
        for (std::size_t b = b0; b < b1; ++b) {
            const std::uint32_t* P = L.panel.data() + L.offset[b];
            const std::uint16_t* pm = f.perm.data() + L.offset[b];
            const std::size_t s = L.offset[b + 1] - L.offset[b], ld = Factors::rows(s);
            const float* A = f.values.get() + f.at[b];
            x.assign(ld, 0.0f);
            for (int q = 0; q < k; ++q) {
                const double* rq = r + static_cast<std::size_t>(q) * m;
                for (std::size_t i = 0; i < s; ++i) {
                    x[i] = static_cast<float>(rq[d.order[P[pm[i]]] % m]);
                }
                // L, unit lower, from the top.
                for (std::size_t c0 = 0; c0 < s; c0 += kRows) {
                    const std::size_t c1 = std::min(s, c0 + kRows);
                    for (std::size_t c = c0; c < c1; ++c) {
                        for (std::size_t i = c + 1; i < c1; ++i) {
                            x[i] -= A[c * ld + i] * x[c];
                        }
                    }
                    subtract_columns(A, ld, c0, c1, c0 + kRows, ld, x.data());
                }
                // U, from the bottom.
                for (std::size_t c0 = (s - 1) / kRows * kRows;; c0 -= kRows) {
                    const std::size_t c1 = std::min(s, c0 + kRows);
                    for (std::size_t c = c1; c-- > c0;) {
                        x[c] /= A[c * ld + c];
                        for (std::size_t i = c0; i < c; ++i) {
                            x[i] -= A[c * ld + i] * x[c];
                        }
                    }
                    subtract_columns(A, ld, c0, c1, 0, c0, x.data());
                    if (c0 == 0) {
                        break;
                    }
                }
                double* zq = z + static_cast<std::size_t>(q) * m;
                for (std::size_t i = 0; i < L.core_size[b]; ++i) {
                    zq[d.order[P[i]]] = x[i];
                }
            }
        }
    });
}

}  // namespace

#define POTFLOW_CAT2(a, b) a##b
#define POTFLOW_CAT(a, b) POTFLOW_CAT2(a, b)
#define POTFLOW_STR2(x) #x
#define POTFLOW_STR(x) POTFLOW_STR2(x)

const Kernels& POTFLOW_CAT(kernels_, POTFLOW_ISA)() {
#if defined(__aarch64__)
    static const Kernels k{"neon",        W,          apply,        source,
                           apply_tree,    source_tree, velocity,    velocity_tree,
                           factor_blocks, solve_blocks};  // NEON is baseline on arm64
#else
    static const Kernels k{POTFLOW_STR(POTFLOW_ISA), W,          apply,        source,
                           apply_tree,               source_tree, velocity,    velocity_tree,
                           factor_blocks,            solve_blocks};
#endif
    return k;
}

}  // namespace potflow::detail::cpu
