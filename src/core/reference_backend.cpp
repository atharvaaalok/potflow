// Dense double-precision operators: every influence computed exactly once and stored, mirror
// images' added into their unknowns' columns.
#include <cmath>
#include <numbers>
#include <vector>

#include "core/backend.hpp"
#include "core/parallel.hpp"
#include "core/row_scale.hpp"
#include "kernels/dual.hpp"
#include "kernels/panel.hpp"

namespace potflow::detail {
namespace {

constexpr double kPi = std::numbers::pi;

pf::V3<double> v(const Vec3d& a) { return pf::make_v3(a.x, a.y, a.z); }
Vec3d v(const pf::V3<double>& a) { return {a.x, a.y, a.z}; }

// The shape derivatives (Backend::shape), by dual numbers over the positions that move: a panel's
// vertices, a strip's ends and direction, or a field point.
using D9 = pf::Dual<double, 9>;
using D3 = pf::Dual<double, 3>;

template <class T>
pf::V3<T> lift(const Vec3d& a) {
    return pf::make_v3(T(a.x), T(a.y), T(a.z));
}
// Position a's coordinates as variables first, first + 1, first + 2.
template <class T>
pf::V3<T> vary(const Vec3d& a, int first) {
    return pf::make_v3(T::variable(a.x, first), T::variable(a.y, first + 1),
                       T::variable(a.z, first + 2));
}

template <class T>
struct Tri {
    pf::V3<T> v0, v1, v2;
};
template <class T>
Tri<T> fixed_tri(const PanelSet& b, std::size_t j) {
    return {lift<T>(b.v0[j]), lift<T>(b.v1[j]), lift<T>(b.v2[j])};
}
template <class T>
Tri<T> varied_tri(const PanelSet& b, std::size_t j) {
    return {vary<T>(b.v0[j], 0), vary<T>(b.v1[j], 3), vary<T>(b.v2[j], 6)};
}
template <class T>
pf::V3<T> area_of(const Tri<T>& t) {
    return pf::cross(t.v1 - t.v0, t.v2 - t.v0) * T(0.5);
}

// A row as the shape derivatives weigh it: its target, Neumann scale (geometry.cpp's sheet_scale;
// zero for a Dirichlet row), the weight of its S sigma - A mu, that of the potential's there which
// trailing edges' rows add (Geometry::trailing), and that of the velocity there.
template <class T>
struct Row {
    pf::V3<T> c, q;
    bool neumann = false;
    double lambda = 0, potential = 0;
    bool has_g = false;
    Vec3d g;
};
template <class T>
Row<T> make_row(const Tri<T>& t, bool neumann, double lambda, const Vec3d* g) {
    Row<T> r;
    r.c = (t.v0 + t.v1 + t.v2) * T(1.0 / 3.0);
    r.neumann = neumann;
    if (neumann) {
        r.q = row_scale(t.v0, t.v1, t.v2);
    }
    r.lambda = lambda;
    r.has_g = g != nullptr && dot(*g, *g) > 0;
    r.g = r.has_g ? *g : Vec3d{};
    return r;
}

template <class T>
T weigh(const Vec3d& g, const pf::V3<T>& x) {
    return T(g.x) * x.x + T(g.y) * x.y + T(g.z) * x.z;
}

// Row r's terms from panel t of strengths mu and sigma, as the reference operators form them
// (self: t is the row's own panel).
template <class T>
T panel_terms(const Row<T>& r, const Tri<T>& t, bool self, double mu, double sigma) {
    const pf::V3<T> area = area_of(t);
    const pf::V3<T> normal = area * pf::pf_rsqrt(pf::dot(area, area));
    T sum = T(0.0);
    if (r.lambda != 0) {
        if (r.neumann) {
            T src = T(0.0);
            if (sigma != 0) {
                src = self ? T(2 * kPi) * pf::dot(r.q, normal)
                           : pf::dot(r.q, pf::source_doublet(r.c, t.v0, t.v1, t.v2, normal, area)
                                              .source_grad);
            }
            const T dbl = pf::dot(r.q, pf::solid_angle_grad(r.c, t.v0, t.v1, t.v2));
            sum = sum + T(r.lambda) * (src * T(sigma) - dbl * T(mu));
        }
    }
    if (const double value = r.neumann ? r.potential : r.lambda; value != 0) {
        const auto k = pf::source_doublet(r.c, t.v0, t.v1, t.v2, normal, area);
        const T dbl = self ? T(0.0) : k.omega;  // its own is -2 pi, a constant
        sum = sum + T(value) * (k.source * T(sigma) - dbl * T(mu));
    }
    if (r.has_g) {
        pf::V3<T> vel = pf::solid_angle_grad(r.c, t.v0, t.v1, t.v2) * T(mu);
        if (sigma != 0) {
            vel = vel - pf::source_doublet(r.c, t.v0, t.v1, t.v2, normal, area).source_grad *
                            T(sigma);
        }
        sum = sum + weigh(r.g, vel);
    }
    return sum;
}

// Row r's terms from a wake strip from a to b along e, of strength mu.
template <class T>
T strip_terms(const Row<T>& r, const pf::V3<T>& a, const pf::V3<T>& b, const pf::V3<T>& e,
              double mu) {
    T sum = T(0.0);
    if (r.lambda != 0) {
        const T dbl = r.neumann ? pf::dot(r.q, pf::solid_angle_strip_grad(r.c, a, b, e))
                                : pf::solid_angle_strip(r.c, a, b, e);
        sum = sum - T(r.lambda) * dbl * T(mu);
    }
    if (r.potential != 0) {
        sum = sum - T(r.potential) * pf::solid_angle_strip(r.c, a, b, e) * T(mu);
    }
    if (r.has_g) {
        sum = sum + weigh(r.g, pf::solid_angle_strip_grad(r.c, a, b, e) * T(mu));
    }
    return sum;
}

template <class T, int N>
void add_to(Vec3d& out, const pf::Dual<T, N>& x, int first) {
    out += Vec3d{x.d[first], x.d[first + 1], x.d[first + 2]};
}

class ReferenceBackend final : public Backend {
public:
    explicit ReferenceBackend(const Geometry& g)
        : g_(g), n_(g.unknowns()), all_(g.body.count()) {
        const PanelSet& b = g.body;
        a_.assign(n_ * n_, 0.0);
        s_.assign(n_ * n_, 0.0);
        parallel_for(n_, [&](std::size_t i) {
            double* arow = &a_[i * n_];
            double* srow = &s_[i * n_];
            const Wake& w = g.wake;
            const auto potential = [&](std::size_t t, double weight) {
                const pf::V3<double> p = v(b.centroid[t]);
                for (std::size_t j = 0; j < all_; ++j) {
                    const auto k = pf::source_doublet(p, v(b.v0[j]), v(b.v1[j]), v(b.v2[j]),
                                                      v(b.normal[j]), v(b.area[j]));
                    // The panel itself, seen from inside: -2 pi.
                    arow[j % n_] += weight * (j == t ? -2 * std::numbers::pi : k.omega);
                    srow[j % n_] += weight * k.source;
                }
                for (std::size_t j = 0; j < w.count(); ++j) {
                    add_strip(arow, w, j,
                              weight *
                                  pf::solid_angle_strip(p, v(w.a[j]), v(w.b[j]), v(w.direction)));
                }
            };
            if (!g.is_neumann(i)) {
                potential(i, 1.0);
                return;
            }
            const pf::V3<double> p = v(b.centroid[i]);
            {
                // Neumann: the scaled normal velocity, the panel's own ring included, and its own
                // source's from inside (2 pi along the normal; its in-plane part is normal to q).
                const pf::V3<double> q = v(g.neumann[i]);
                for (std::size_t j = 0; j < all_; ++j) {
                    const auto k = pf::source_doublet(p, v(b.v0[j]), v(b.v1[j]), v(b.v2[j]),
                                                      v(b.normal[j]), v(b.area[j]));
                    arow[j % n_] += pf::dot(q, pf::solid_angle_grad(p, v(b.v0[j]), v(b.v1[j]),
                                                                    v(b.v2[j])));
                    srow[j % n_] += j == i ? 2 * std::numbers::pi * pf::dot(q, v(b.normal[i]))
                                           : pf::dot(q, k.source_grad);
                }
                for (std::size_t j = 0; j < w.count(); ++j) {
                    add_strip(arow, w, j,
                              pf::dot(q, pf::solid_angle_strip_grad(p, v(w.a[j]), v(w.b[j]),
                                                                    v(w.direction))));
                }
            }
            g.each_potential(i, potential);
        });
    }

    [[nodiscard]] std::string name() const override { return "reference"; }
    [[nodiscard]] bool has_gradients() const override { return true; }

    void apply(const double* mu, double* y, int k) override { gemv(a_, mu, y, k); }
    void source(const double* sigma, double* b, int k) override { gemv(s_, sigma, b, k); }
    void apply_transposed(const double* lambda, double* z, int k) override {
        gemv_transposed(a_, lambda, z, k);
    }
    void source_transposed(const double* lambda, double* z, int k) override {
        gemv_transposed(s_, lambda, z, k);
    }

    void velocity_transposed(const Vec3d* points, std::size_t m, const Vec3d* w, double* z_mu,
                             double* z_sigma) override {
        const PanelSet& b = g_.body;
        parallel_for(n_, [&](std::size_t u) {
            for (std::size_t j = u; j < all_; j += n_) {  // the panel and its images
                for (std::size_t p = 0; p < m; ++p) {
                    const pf::V3<double> q = v(points[p]);
                    const auto k = pf::source_doublet(q, v(b.v0[j]), v(b.v1[j]), v(b.v2[j]),
                                                      v(b.normal[j]), v(b.area[j]));
                    z_mu[u] += dot(w[p], v(pf::solid_angle_grad(q, v(b.v0[j]), v(b.v1[j]),
                                                                v(b.v2[j]))));
                    z_sigma[u] -= dot(w[p], v(k.source_grad));
                }
            }
        });
        const Wake& wk = g_.wake;
        std::vector<double> strip(wk.count(), 0.0);
        parallel_for(wk.count(), [&](std::size_t s) {
            for (std::size_t p = 0; p < m; ++p) {
                strip[s] += dot(w[p], v(pf::solid_angle_strip_grad(v(points[p]), v(wk.a[s]),
                                                                   v(wk.b[s]),
                                                                   v(wk.direction))));
            }
        });
        for (std::size_t s = 0; s < wk.count(); ++s) {
            z_mu[wk.upper[s] % n_] += strip[s];
            if (wk.lower[s] != kNoPanel) {
                z_mu[wk.lower[s] % n_] -= strip[s];
            }
        }
    }

    void shape(const AdjointSeeds& s, ShapeGradient& out) override {
        const PanelSet& b = g_.body;
        const Wake& w = g_.wake;
        const auto strip_mu = [&](std::size_t k) {
            return s.mu[w.upper[k] % n_] - (w.lower[k] != kNoPanel ? s.mu[w.lower[k] % n_] : 0.0);
        };
        std::vector<double> potential(n_, 0.0);  // the rows' weights on each panel's potential
        for (std::size_t i = 0; i < n_; ++i) {
            g_.each_potential(
                i, [&](std::size_t t, double weight) { potential[t] += weight * s.lambda[i]; });
        }
        const auto active = [&](std::size_t i) {
            return s.lambda[i] != 0 || potential[i] != 0 ||
                   (s.g != nullptr && dot(s.g[i], s.g[i]) > 0);
        };
        const auto g_of = [&](std::size_t i) { return s.g != nullptr ? &s.g[i] : nullptr; };
        // The rows held fixed, for the panels' and strips' own derivatives.
        std::vector<Row<D9>> rows(n_);
        for (std::size_t i = 0; i < n_; ++i) {
            rows[i] = make_row(fixed_tri<D9>(b, i), g_.is_neumann(i), s.lambda[i], g_of(i));
            rows[i].potential = potential[i];
            if (rows[i].neumann) {
                rows[i].q = lift<D9>(g_.neumann[i]);
            }
        }
        // Each row's target (and scale) moving with its panel, every other panel fixed; a row's
        // own panel moves with it.
        parallel_for(n_, [&](std::size_t i) {
            if (!active(i)) {
                return;
            }
            const Tri<D9> ti = varied_tri<D9>(b, i);
            Row<D9> r = make_row(ti, g_.is_neumann(i), s.lambda[i], g_of(i));
            r.potential = potential[i];
            D9 sum = r.neumann && s.q != nullptr ? weigh(s.q[i], r.q) : D9(0.0);
            for (std::size_t j = 0; j < all_; ++j) {
                const double mu = s.mu[j % n_], sigma = s.sigma[j % n_];
                if (mu != 0 || sigma != 0) {
                    sum += panel_terms(r, j == i ? ti : fixed_tri<D9>(b, j), j == i, mu, sigma);
                }
            }
            for (std::size_t k = 0; k < w.count(); ++k) {
                sum += strip_terms(r, lift<D9>(w.a[k]), lift<D9>(w.b[k]), lift<D9>(w.direction),
                                   strip_mu(k));
            }
            for (int c = 0; c < 3; ++c) {
                add_to(out.panel[3 * i + c], sum, 3 * c);
            }
        });
        // Each panel moving, the rows and field points fixed.
        parallel_for(all_, [&](std::size_t j) {
            const double mu = s.mu[j % n_], sigma = s.sigma[j % n_];
            if (mu == 0 && sigma == 0) {
                return;
            }
            const Tri<D9> tj = varied_tri<D9>(b, j);
            D9 sum(0.0);
            for (std::size_t i = 0; i < n_; ++i) {
                if (i != j && active(i)) {
                    sum += panel_terms(rows[i], tj, false, mu, sigma);
                }
            }
            for (std::size_t p = 0; p < s.m; ++p) {
                const Row<D9> r = make_row(Tri<D9>{lift<D9>(s.points[p]), lift<D9>(s.points[p]),
                                                   lift<D9>(s.points[p])},
                                           false, 0.0, &s.points_g[p]);
                sum += panel_terms(r, tj, false, mu, sigma);
            }
            for (int c = 0; c < 3; ++c) {
                add_to(out.panel[3 * j + c], sum, 3 * c);
            }
        });
        // Each strip's ends and the direction moving.
        std::vector<Vec3d> direction(w.count());
        parallel_for(w.count(), [&](std::size_t k) {
            const double mu = strip_mu(k);
            const pf::V3<D9> a = vary<D9>(w.a[k], 0), bb = vary<D9>(w.b[k], 3);
            const pf::V3<D9> e = vary<D9>(w.direction, 6);
            D9 sum(0.0);
            for (std::size_t i = 0; i < n_; ++i) {
                if (active(i)) {
                    sum += strip_terms(rows[i], a, bb, e, mu);
                }
            }
            for (std::size_t p = 0; p < s.m; ++p) {
                const Row<D9> r = make_row(Tri<D9>{lift<D9>(s.points[p]), lift<D9>(s.points[p]),
                                                   lift<D9>(s.points[p])},
                                           false, 0.0, &s.points_g[p]);
                sum += strip_terms(r, a, bb, e, mu);
            }
            add_to(out.strip[2 * k], sum, 0);
            add_to(out.strip[2 * k + 1], sum, 3);
            add_to(direction[k], sum, 6);
        });
        for (const Vec3d& d : direction) {
            out.direction += d;
        }
        // Each field point moving.
        parallel_for(s.m, [&](std::size_t p) {
            const pf::V3<D3> q = vary<D3>(s.points[p], 0);
            const Row<D3> r = make_row(Tri<D3>{q, q, q}, false, 0.0, &s.points_g[p]);
            D3 sum(0.0);
            for (std::size_t j = 0; j < all_; ++j) {
                sum += panel_terms(r, fixed_tri<D3>(b, j), false, s.mu[j % n_], s.sigma[j % n_]);
            }
            for (std::size_t k = 0; k < w.count(); ++k) {
                sum += strip_terms(r, lift<D3>(w.a[k]), lift<D3>(w.b[k]), lift<D3>(w.direction),
                                   strip_mu(k));
            }
            add_to(out.points[p], sum, 0);
        });
    }

    void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                  const FieldMap& map, Vec3d* out) override {
        const PanelSet& b = g_.body;
        const Wake& w = g_.wake;
        parallel_for(m, [&](std::size_t i) {
            const Vec3d q = map.to_solved(points[i]);
            const pf::V3<double> p = v(q);
            pf::V3<double> sum = pf::make_v3(0.0, 0.0, 0.0);
            for (std::size_t j = 0; j < all_; ++j) {
                const auto k = pf::source_doublet(p, v(b.v0[j]), v(b.v1[j]), v(b.v2[j]),
                                                  v(b.normal[j]), v(b.area[j]));
                const auto go = pf::solid_angle_grad(p, v(b.v0[j]), v(b.v1[j]), v(b.v2[j]));
                sum = sum + go * mu[j % n_] - k.source_grad * sigma[j % n_];
            }
            for (std::size_t j = 0; j < w.count(); ++j) {
                const double mw = mu[w.upper[j] % n_] -
                                  (w.lower[j] != kNoPanel ? mu[w.lower[j] % n_] : 0.0);
                sum = sum + pf::solid_angle_strip_grad(p, v(w.a[j]), v(w.b[j]), v(w.direction)) * mw;
            }
            out[i] = map.velocity(q, v(sum));
        });
    }

private:
    // Adds strip j's influence on a row to its panels' unknowns' columns.
    void add_strip(double* row, const Wake& w, std::size_t j, double influence) const {
        row[w.upper[j] % n_] += influence;
        if (w.lower[j] != kNoPanel) {
            row[w.lower[j] % n_] -= influence;
        }
    }

    void gemv_transposed(const std::vector<double>& m, const double* x, double* y, int k) const {
        parallel_for(n_, [&](std::size_t j) {
            for (int c = 0; c < k; ++c) {
                const double* xc = x + static_cast<std::size_t>(c) * n_;
                double s = 0.0;
                for (std::size_t i = 0; i < n_; ++i) {
                    s += m[i * n_ + j] * xc[i];
                }
                y[static_cast<std::size_t>(c) * n_ + j] = s;
            }
        });
    }

    void gemv(const std::vector<double>& m, const double* x, double* y, int k) const {
        parallel_for(n_, [&](std::size_t i) {
            const double* row = &m[i * n_];
            for (int c = 0; c < k; ++c) {
                const double* xc = x + static_cast<std::size_t>(c) * n_;
                double s = 0.0;
                for (std::size_t j = 0; j < n_; ++j) {
                    s += row[j] * xc[j];
                }
                y[static_cast<std::size_t>(c) * n_ + i] = s;
            }
        });
    }

    const Geometry& g_;
    std::size_t n_, all_;        // unknowns, panels
    std::vector<double> a_, s_;  // row-major n x n
};

}  // namespace

std::unique_ptr<Backend> make_reference_backend(const Geometry& geometry) {
    return std::make_unique<ReferenceBackend>(geometry);
}

}  // namespace potflow::detail
