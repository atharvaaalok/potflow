// Dense double-precision operators: every influence computed exactly once and stored, mirror
// images' added into their unknowns' columns.
#include <cmath>
#include <numbers>
#include <vector>

#include "core/backend.hpp"
#include "core/parallel.hpp"
#include "kernels/panel.hpp"

namespace potflow::detail {
namespace {

pf::V3<double> v(const Vec3d& a) { return pf::make_v3(a.x, a.y, a.z); }
Vec3d v(const pf::V3<double>& a) { return {a.x, a.y, a.z}; }

class ReferenceBackend final : public Backend {
public:
    explicit ReferenceBackend(const Geometry& g)
        : g_(g), n_(g.unknowns()), all_(g.body.count()) {
        const PanelSet& b = g.body;
        a_.assign(n_ * n_, 0.0);
        s_.assign(n_ * n_, 0.0);
        parallel_for(n_, [&](std::size_t i) {
            const pf::V3<double> p = v(b.centroid[i]);
            double* arow = &a_[i * n_];
            double* srow = &s_[i * n_];
            const Wake& w = g.wake;
            if (g.is_neumann(i)) {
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
                return;
            }
            for (std::size_t j = 0; j < all_; ++j) {
                const auto k = pf::source_doublet(p, v(b.v0[j]), v(b.v1[j]), v(b.v2[j]),
                                                  v(b.normal[j]), v(b.area[j]));
                // The panel itself, seen from inside: -2 pi.
                arow[j % n_] += j == i ? -2 * std::numbers::pi : k.omega;
                srow[j % n_] += k.source;
            }
            for (std::size_t j = 0; j < w.count(); ++j) {
                add_strip(arow, w, j,
                          pf::solid_angle_strip(p, v(w.a[j]), v(w.b[j]), v(w.direction)));
            }
        });
    }

    [[nodiscard]] std::string name() const override { return "reference"; }

    void apply(const double* mu, double* y, int k) override { gemv(a_, mu, y, k); }
    void source(const double* sigma, double* b, int k) override { gemv(s_, sigma, b, k); }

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
