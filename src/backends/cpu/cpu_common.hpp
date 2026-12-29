// What the CPU SIMD kernels (cpu_kernels.cpp), their transposes (cpu_adjoint.cpp) and the shape
// derivatives (cpu_shape.cpp) share: the batches of targets and the kernels for one source panel
// or strip. Included once per instruction
// set by those files, which define POTFLOW_WIDTH.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <vector>

#include "backends/cpu/batch.hpp"
#include "backends/cpu/cpu_kernels.hpp"
#include "core/parallel.hpp"
#include "kernels/panel.hpp"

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
// which lanes are Neumann, and far2's factor for each (Data::reach); first: its first target, i0
// but at the rows of targets' potentials (Data::rows).
struct Targets {
    std::size_t first = 0;
    V t, tl, q;
    B reach;
    pf::Mask<W> neumann;
    Rows rows = Rows::Dirichlet;
};

Targets load_targets(const Data& d, std::size_t i0) {
    Targets b;
    b.first = d.target(i0);
    b.t = targets(d, b.first);
    b.tl = target_lo(d, b.first);
    b.q = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
    b.reach = B(1.0f);
    b.neumann = B(0.0f) > B(0.0f);
    if (!d.qx.empty() && i0 < d.npad) {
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
                                std::size_t j) {
    const V normal = pf::make_v3(B(p.area[0] * inv_a), B(p.area[1] * inv_a), B(p.area[2] * inv_a));
    const Corners c = corners(p, offset(b.t, b.tl, p));
    const auto k = pf::source_doublet_d(c.d0, c.d1, c.d2, normal, broadcast(p.area));
    return by_rows<R>(
        b, [&] { return k.source; },
        [&] {
            return pf::pf_select(lane_index(b.first) == IB(static_cast<std::int32_t>(j)),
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

// A cluster's expansion terms at a batch of targets r from its centre: their values, or at
// Neumann lanes their derivatives along q.
template <Rows R>
pf::Taylor<B> cluster_terms(const Targets& b, const V& r) {
    const B inv_r = pf::pf_rsqrt(pf::dot(r, r));
    if constexpr (R == Rows::Dirichlet) {
        return pf::taylor(r, inv_r);
    } else if constexpr (R == Rows::Neumann) {
        return pf::taylor_derivative(r, inv_r, b.q);
    } else {
        const pf::Taylor<B> value = pf::taylor(r, inv_r);
        pf::Taylor<B> ak = pf::taylor_derivative(r, inv_r, b.q);
        for (std::size_t i = 0; i < kTreeTerms; ++i) {
            ak.a[i] = pf::pf_select(b.neumann, ak.a[i], value.a[i]);
        }
        return ak;
    }
}

// A strip cluster's, with r and q in its frame (to_frame).
template <Rows R>
pf::Taylor<B> strip_cluster_terms(const Targets& b, const V& r, const V& q) {
    const B inv_r = pf::pf_rsqrt(pf::dot(r, r));
    if constexpr (R == Rows::Dirichlet) {
        return pf::strip_taylor(r, inv_r);
    } else if constexpr (R == Rows::Neumann) {
        return pf::strip_taylor_derivative(r, inv_r, q);
    } else {
        const pf::Taylor<B> value = pf::strip_taylor(r, inv_r);
        pf::Taylor<B> ak = pf::strip_taylor_derivative(r, inv_r, q);
        for (std::size_t i = 0; i < kTreeTerms; ++i) {
            ak.a[i] = pf::pf_select(b.neumann, ak.a[i], value.a[i]);
        }
        return ak;
    }
}

// The same to order p + 1 (pf::TaylorExt), for gradients' centres.
template <Rows R>
pf::TaylorExt<B> cluster_terms_ext(const Targets& b, const V& r) {
    const B inv_r = pf::pf_rsqrt(pf::dot(r, r));
    if constexpr (R == Rows::Dirichlet) {
        return pf::taylor_ext(r, inv_r);
    } else if constexpr (R == Rows::Neumann) {
        return pf::taylor_derivative_ext(r, inv_r, b.q);
    } else {
        const pf::TaylorExt<B> value = pf::taylor_ext(r, inv_r);
        pf::TaylorExt<B> ak = pf::taylor_derivative_ext(r, inv_r, b.q);
        for (std::size_t i = 0; i < kTreeExt; ++i) {
            ak.a[i] = pf::pf_select(b.neumann, ak.a[i], value.a[i]);
        }
        return ak;
    }
}
template <Rows R>
pf::TaylorExt<B> strip_cluster_terms_ext(const Targets& b, const V& r, const V& q) {
    const B inv_r = pf::pf_rsqrt(pf::dot(r, r));
    if constexpr (R == Rows::Dirichlet) {
        return pf::strip_taylor_ext(r, inv_r);
    } else if constexpr (R == Rows::Neumann) {
        return pf::strip_taylor_derivative_ext(r, inv_r, q);
    } else {
        const pf::TaylorExt<B> value = pf::strip_taylor_ext(r, inv_r);
        pf::TaylorExt<B> ak = pf::strip_taylor_derivative_ext(r, inv_r, q);
        for (std::size_t i = 0; i < kTreeExt; ++i) {
            ak.a[i] = pf::pf_select(b.neumann, ak.a[i], value.a[i]);
        }
        return ak;
    }
}

// Adds the expansions of the clusters far[f0, f1) with moments (vector, node, term): their values,
// or at Neumann lanes their derivatives along q.
template <int K, Rows R>
void add_clusters(Sums<K>& sums, const TreeCode& tc, const float* moments, std::uint32_t f0,
                  std::uint32_t f1, const Targets& b) {
    for (std::uint32_t f = f0; f < f1; ++f) {
        const std::size_t a = tc.far[f];
        const pf::Taylor<B> ak = cluster_terms<R>(b, b.t - broadcast(&tc.center[4 * a]));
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
// of targets: the exact kernels at the lanes in a panel's near field, the point
// forms at the others, lane by lane, so that a target's kernels do not depend on the batch it is
// in (its width differs between instruction sets) and are the GPUs' (a thread per target). Far
// from a sliver of width w, the exact source would cancel to a relative error of about eps r / w
// (on a fine wing's trailing edge, 0.2% of the lift).
template <Rows R>
auto doublet_kernels(const Data& d, const Targets& b) {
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
    auto near = [&d, &b, self = lane_index(b.first)](std::size_t j) {
        const PanelRecord& p = d.panels[j];
        const B exact = near_doublet<R>(b, p, d.lo[j], self, j);
        const V r = b.t - broadcast(p.c);
        const B r2 = pf::dot(r, r);
        const auto in = r2 <= near_limit<R>(b, p.far2);
        return pf::pf_any(!in) ? pf::pf_select(in, exact, point_doublet<R>(b, p, r, r2)) : exact;
    };
    return std::make_pair(far, near);
}

template <Rows R>
auto source_kernels(const Data& d, const Targets& b) {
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
    auto near = [&d, &b](std::size_t j) {
        const PanelRecord& p = d.panels[j];
        const V r = b.t - broadcast(p.c);
        const B r2 = pf::dot(r, r);
        return pf::pf_select(r2 <= near_limit<R>(b, p.far2),
                             near_source<R>(b, p, 1.0f / d.area[j], j),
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
        const pf::Taylor<B> ak =
            strip_cluster_terms<R>(b, to_frame(f, b.t - broadcast(&tc.strip_center[4 * a])), q);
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

// Panel j's velocity kernels at a batch of points t + tl, the gradients of its doublet's and its
// source's potentials: the point forms beyond its near field, the exact ones within (lane by lane,
// as in source_kernels).
struct VelocityKernels {
    V doublet, source;
};
inline VelocityKernels panel_velocity_kernels(const Data& d, std::size_t j, const V& t,
                                              const V& tl) {
    const PanelRecord& p = d.panels[j];
    const float a = d.area[j];
    const V area = broadcast(p.area);
    const V r = t - broadcast(p.c);
    const B r2 = pf::dot(r, r);
    VelocityKernels k{pf::solid_angle_grad_far(t, broadcast(p.c), area),
                      pf::source_grad_far(t, broadcast(p.c), B(a))};
    const auto near = r2 <= B(p.far2);
    if (pf::pf_any(near)) {
        const float inv_a = 1.0f / a;
        const V normal =
            pf::make_v3(B(p.area[0] * inv_a), B(p.area[1] * inv_a), B(p.area[2] * inv_a));
        const Corners c = corners(p, offset(t, tl, p));
        const auto e = pf::source_doublet_d(c.d0, c.d1, c.d2, normal, area);
        const V g = pf::solid_angle_grad_d(c.d0, c.d1, c.d2);
        const auto pick = [&](const V& in, const V& out) {
            return pf::make_v3(pf::pf_select(near, in.x, out.x), pf::pf_select(near, in.y, out.y),
                               pf::pf_select(near, in.z, out.z));
        };
        k = {pick(g, k.doublet), pick(e.source_grad, k.source)};
    }
    return k;
}

// ---- Shared by the transposes (cpu_adjoint.cpp) and the shape derivatives (cpu_shape.cpp) ----

// A batch's lanes summed in double.
inline double lanes(B x) {
    double s = 0;
    for (int l = 0; l < W; ++l) {
        s += x[l];
    }
    return s;
}

// The rows [i0, i0 + W)'s weights in k vectors of `rows`.
template <int K>
struct Weights {
    B w[K];
    Weights(const float* lambda, std::size_t rows, std::size_t i0) {
        for (int c = 0; c < K; ++c) {
            w[c] = B::load(lambda + static_cast<std::size_t>(c) * rows + i0);
        }
    }
};

// The batches (first rows) of the groups listed in [first, last), or every batch.
struct Batches {
    const std::uint32_t* first = nullptr;
    const std::uint32_t* last = nullptr;
    std::size_t base = 0;  // the first group's number (field points' chunks)
    std::size_t all = 0;   // without a list: batches [0, all)
    const Data* d = nullptr;  // with a list: listed targets' potentials (Data::rows) as well

    // f(begin, end) for each group's targets: without a list, the batches in groups of
    // kTreeGroup targets, whose float partial sums move into double after each.
    template <class F>
    void each_group(F&& f) const {
        if (first == nullptr) {
            for (std::size_t b = 0; b < all * W; b += kTreeGroup) {
                f(b, std::min(b + kTreeGroup, all * W));
            }
            return;
        }
        for (const std::uint32_t* g = first; g != last; ++g) {
            const std::size_t b = (base + *g) * kTreeGroup;
            f(b, b + kTreeGroup);
            if (d != nullptr && d->potential_row(b) >= d->npad && d->rows > d->npad) {
                f(d->potential_row(b), d->potential_row(b) + kTreeGroup);
            }
        }
    }
    // The same, with flush() after every kTile of the groups' batches and after the last: float
    // partial sums held across groups move into double then, after as many terms as the
    // operators' (Sums), so that cheap terms do not wait on lane sums.
    template <class F, class Flush>
    void each_group(F&& f, Flush&& flush) const {
        std::size_t count = 0;
        each_group([&](std::size_t b, std::size_t e) {
            f(b, e);
            count += (e - b) / W;
            if (count >= kTile) {
                flush();
                count = 0;
            }
        });
        if (count > 0) {
            flush();
        }
    }
};

// Cluster a (a strip cluster's if Strip): its moments' cotangents L[a] = sum over the batches'
// targets of lambda times its expansion's terms; with Ext, T[a] likewise of its terms of order
// p + 1 (kTreeTop a vector and node), for gradients' centres.
template <int K, bool Strip, bool Ext = false>
void cluster_transposed(const Data& d, const TreeCode& tc, std::size_t a, const Batches& batches,
                        const float* lambda, double* L, double* T = nullptr) {
    constexpr std::size_t N = Ext ? kTreeExt : kTreeTerms;
    const std::size_t nodes = Strip ? tc.strip_nodes : tc.nodes;
    const V f[3] = {broadcast(&tc.frame[0]), broadcast(&tc.frame[3]), broadcast(&tc.frame[6])};
    double acc[K][N] = {};
    B part[K][N];
    const auto clear = [&] {
        for (int c = 0; c < K; ++c) {
            for (std::size_t i = 0; i < N; ++i) {
                part[c][i] = B(0.0f);
            }
        }
    };
    clear();
    const auto flush = [&] {
        for (int c = 0; c < K; ++c) {
            for (std::size_t i = 0; i < N; ++i) {
                acc[c][i] += lanes(part[c][i]);
            }
        }
        clear();
    };
    batches.each_group(
        [&](std::size_t i_begin, std::size_t i_end) {
            for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
                const Targets b = load_targets(d, i0);
                const Weights<K> w(lambda, d.rows, i0);
                with_rows(b.rows, [&]<Rows R>() {
                    const auto ak = [&] {
                        if constexpr (Strip) {
                            const V r = to_frame(f, b.t - broadcast(&tc.strip_center[4 * a]));
                            if constexpr (Ext) {
                                return strip_cluster_terms_ext<R>(b, r, to_frame(f, b.q));
                            } else {
                                return strip_cluster_terms<R>(b, r, to_frame(f, b.q));
                            }
                        } else if constexpr (Ext) {
                            return cluster_terms_ext<R>(b, b.t - broadcast(&tc.center[4 * a]));
                        } else {
                            return cluster_terms<R>(b, b.t - broadcast(&tc.center[4 * a]));
                        }
                    }();
                    for (int c = 0; c < K; ++c) {
                        for (std::size_t i = Strip ? 1 : 0; i < N; ++i) {
                            part[c][i] = part[c][i] + w.w[c] * ak.a[i];
                        }
                    }
                });
            }
        },
        flush);
    for (int c = 0; c < K; ++c) {
        const std::size_t row = static_cast<std::size_t>(c) * nodes + a;
        for (std::size_t i = 0; i < kTreeTerms; ++i) {
            L[row * kTreeTerms + i] += acc[c][i];
        }
        if constexpr (Ext) {
            for (std::size_t i = kTreeTerms; i < N; ++i) {
                T[row * kTreeTop + i - kTreeTerms] += acc[c][i];
            }
        }
    }
}

// Field points as velocity's kernels take them: x, y, z, then their rounding errors, mpad each,
// and the weights w (3 per point) as floats, mpad each.
struct FieldBatch {
    const float* xyz;
    const float* w;
    std::size_t mpad;
    [[nodiscard]] V t(std::size_t i0) const {
        return pf::make_v3(B::load(xyz + i0), B::load(xyz + mpad + i0),
                           B::load(xyz + 2 * mpad + i0));
    }
    [[nodiscard]] V tl(std::size_t i0) const {
        return pf::make_v3(B::load(xyz + 3 * mpad + i0), B::load(xyz + 4 * mpad + i0),
                           B::load(xyz + 5 * mpad + i0));
    }
    [[nodiscard]] V weight(std::size_t i0) const {
        return pf::make_v3(B::load(w + i0), B::load(w + mpad + i0), B::load(w + 2 * mpad + i0));
    }
};

// Cluster a's (a strip cluster's if Strip) moments' cotangents: the weighted gradients of its
// expansion's terms; with Ext, T[a] those of its terms of order p + 1, as cluster_transposed's.
template <bool Strip, bool Ext = false>
void cluster_velocity_t(const TreeCode& tc, std::size_t a, const Batches& batches,
                        const FieldBatch& p, double* L, double* T = nullptr) {
    constexpr std::size_t N = Ext ? kTreeExt : kTreeTerms;
    const V f[3] = {broadcast(&tc.frame[0]), broadcast(&tc.frame[3]), broadcast(&tc.frame[6])};
    double acc[N] = {};
    B part[N];
    for (std::size_t i = 0; i < N; ++i) {
        part[i] = B(0.0f);
    }
    const auto flush = [&] {
        for (std::size_t i = 0; i < N; ++i) {
            acc[i] += lanes(part[i]);
            part[i] = B(0.0f);
        }
    };
    batches.each_group(
        [&](std::size_t i_begin, std::size_t i_end) {
            for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
                const V t = p.t(i0), w = p.weight(i0);
                const auto ak = [&] {
                    if constexpr (Strip) {
                        const V r = to_frame(f, t - broadcast(&tc.strip_center[4 * a]));
                        const B inv_r = pf::pf_rsqrt(pf::dot(r, r));
                        if constexpr (Ext) {
                            return pf::strip_taylor_derivative_ext(r, inv_r, to_frame(f, w));
                        } else {
                            return pf::strip_taylor_derivative(r, inv_r, to_frame(f, w));
                        }
                    } else {
                        const V r = t - broadcast(&tc.center[4 * a]);
                        const B inv_r = pf::pf_rsqrt(pf::dot(r, r));
                        if constexpr (Ext) {
                            return pf::taylor_derivative_ext(r, inv_r, w);
                        } else {
                            return pf::taylor_derivative(r, inv_r, w);
                        }
                    }
                }();
                for (std::size_t i = Strip ? 1 : 0; i < N; ++i) {
                    part[i] = part[i] + ak.a[i];
                }
            }
        },
        flush);
    for (std::size_t i = 0; i < kTreeTerms; ++i) {
        L[a * kTreeTerms + i] += acc[i];
    }
    if constexpr (Ext) {
        for (std::size_t i = kTreeTerms; i < N; ++i) {
            T[a * kTreeTop + i - kTreeTerms] += acc[i];
        }
    }
}

}  // namespace
}  // namespace potflow::detail::cpu
