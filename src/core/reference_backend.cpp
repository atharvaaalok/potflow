// Dense double-precision operators: every influence computed exactly once and stored.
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
    explicit ReferenceBackend(const Geometry& g) : g_(g), n_(g.body.count()) {
        const PanelSet& b = g.body;
        a_.resize(n_ * n_);
        s_.resize(n_ * n_);
        parallel_for(n_, [&](std::size_t i) {
            const pf::V3<double> p = v(b.centroid[i]);
            double* arow = &a_[i * n_];
            double* srow = &s_[i * n_];
            for (std::size_t j = 0; j < n_; ++j) {
                const auto k = pf::source_doublet(p, v(b.v0[j]), v(b.v1[j]), v(b.v2[j]),
                                                  v(b.normal[j]), v(b.area[j]));
                arow[j] = k.omega;
                srow[j] = k.source;
            }
            arow[i] = -2 * std::numbers::pi;  // the panel itself, seen from inside
            const PanelSet& w = g.wake.panels;
            for (std::size_t j = 0; j < w.count(); ++j) {
                const double om = pf::solid_angle(p, v(w.v0[j]), v(w.v1[j]), v(w.v2[j]),
                                                  v(w.area[j]));
                arow[g.wake.upper[j]] += om;
                arow[g.wake.lower[j]] -= om;
            }
        });
    }

    [[nodiscard]] std::string name() const override { return "reference"; }

    void apply(const double* mu, double* y, int k) override { gemv(a_, mu, y, k); }
    void source(const double* sigma, double* b, int k) override { gemv(s_, sigma, b, k); }

    void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                  Vec3d* grad) override {
        const PanelSet& b = g_.body;
        const PanelSet& w = g_.wake.panels;
        parallel_for(m, [&](std::size_t i) {
            const pf::V3<double> p = v(points[i]);
            pf::V3<double> sum = pf::make_v3(0.0, 0.0, 0.0);
            for (std::size_t j = 0; j < n_; ++j) {
                const auto k = pf::source_doublet(p, v(b.v0[j]), v(b.v1[j]), v(b.v2[j]),
                                                  v(b.normal[j]), v(b.area[j]));
                const auto go = pf::solid_angle_grad(p, v(b.v0[j]), v(b.v1[j]), v(b.v2[j]));
                sum = sum + go * mu[j] - k.source_grad * sigma[j];
            }
            for (std::size_t j = 0; j < w.count(); ++j) {
                const double mw = mu[g_.wake.upper[j]] - mu[g_.wake.lower[j]];
                sum = sum + pf::solid_angle_grad(p, v(w.v0[j]), v(w.v1[j]), v(w.v2[j])) * mw;
            }
            grad[i] = v(sum);
        });
    }

private:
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
    std::size_t n_;
    std::vector<double> a_, s_;  // row-major n x n
};

}  // namespace

std::unique_ptr<Backend> make_reference_backend(const Geometry& geometry) {
    return std::make_unique<ReferenceBackend>(geometry);
}

}  // namespace potflow::detail
