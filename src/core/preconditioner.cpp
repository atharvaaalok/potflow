#include "core/preconditioner.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "core/kdtree.hpp"
#include "core/parallel.hpp"
#include "kernels/panel.hpp"

namespace potflow::detail {
namespace {

pf::V3<double> v(const Vec3d& a) { return pf::make_v3(a.x, a.y, a.z); }

}  // namespace

Preconditioner::Preconditioner(const Geometry& g, double radius) : n_(g.body.count()) {
    const PanelSet& b = g.body;
    const Wake& w = g.wake;
    const KdTree tree(b.centroid);
    order_ = tree.order();
    std::vector<std::uint32_t> rank(n_);
    for (std::uint32_t i = 0; i < n_; ++i) {
        rank[order_[i]] = i;
    }

    // Pattern: j near i when closer than radius times either panel's size; symmetric.
    std::vector<std::vector<std::uint32_t>> rows(n_);
    parallel_for(n_, [&](std::size_t i) {
        const std::uint32_t pi = order_[i];
        tree.for_each_within(b.centroid[pi], radius * b.size[pi],
                             [&](std::uint32_t pj) { rows[i].push_back(rank[pj]); });
    });
    for (std::uint32_t i = 0; i < n_; ++i) {
        for (std::size_t e = 0, ne = rows[i].size(); e < ne; ++e) {
            const std::uint32_t j = rows[i][e];
            if (j != i) {
                rows[j].push_back(i);
            }
        }
    }
    parallel_for(n_, [&](std::size_t i) {
        std::vector<std::uint32_t>& r = rows[i];
        std::ranges::sort(r);
        r.erase(std::unique(r.begin(), r.end()), r.end());
    });
    row_.resize(n_ + 1, 0);
    for (std::size_t i = 0; i < n_; ++i) {
        row_[i + 1] = row_[i] + rows[i].size();
    }
    col_.resize(row_[n_]);
    val_.resize(row_[n_]);
    diag_.resize(n_);

    // Wake strips by the panels whose strengths they carry: +1 upper, -1 lower.
    std::vector<std::vector<std::pair<std::uint32_t, double>>> strips_of(n_);
    for (std::uint32_t s = 0; s < w.count(); ++s) {
        strips_of[rank[w.upper[s]]].push_back({s, 1.0});
        strips_of[rank[w.lower[s]]].push_back({s, -1.0});
    }

    parallel_for(n_, [&](std::size_t i) {
        const std::uint32_t pi = order_[i];
        const pf::V3<double> x = v(b.centroid[pi]);
        std::size_t e = row_[i];
        for (std::uint32_t j : rows[i]) {
            const std::uint32_t pj = order_[j];
            double a =
                j == i ? -2 * std::numbers::pi
                       : pf::solid_angle(x, v(b.v0[pj]), v(b.v1[pj]), v(b.v2[pj]), v(b.area[pj]));
            for (const auto& [s, sign] : strips_of[j]) {
                a += sign * pf::solid_angle_strip(x, v(w.a[s]), v(w.b[s]), v(w.direction));
            }
            col_[e] = j;
            val_[e] = a;
            if (j == i) {
                diag_[i] = e;
            }
            ++e;
        }
        rows[i] = {};
    });

    // ILU(0), row by row (IKJ).
    std::vector<std::size_t> pos(n_, SIZE_MAX);
    for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t e = row_[i]; e < row_[i + 1]; ++e) {
            pos[col_[e]] = e;
        }
        for (std::size_t e = row_[i]; e < diag_[i]; ++e) {
            const std::uint32_t k = col_[e];
            const double f = val_[e] / val_[diag_[k]];
            val_[e] = f;
            for (std::size_t q = diag_[k] + 1; q < row_[k + 1]; ++q) {
                const std::size_t p = pos[col_[q]];
                if (p != SIZE_MAX) {
                    val_[p] -= f * val_[q];
                }
            }
        }
        for (std::size_t e = row_[i]; e < row_[i + 1]; ++e) {
            pos[col_[e]] = SIZE_MAX;
        }
        if (std::abs(val_[diag_[i]]) < 1e-12) {
            val_[diag_[i]] = -2 * std::numbers::pi;  // keep the factors invertible
        }
    }
}

void Preconditioner::apply(const double* r, double* z, int k) const {
    parallel_for(static_cast<std::size_t>(k), [&](std::size_t c) {
        const double* rc = r + c * n_;
        double* zc = z + c * n_;
        std::vector<double> x(n_);
        for (std::size_t i = 0; i < n_; ++i) {
            x[i] = rc[order_[i]];
        }
        for (std::size_t i = 0; i < n_; ++i) {
            double s = x[i];
            for (std::size_t e = row_[i]; e < diag_[i]; ++e) {
                s -= val_[e] * x[col_[e]];
            }
            x[i] = s;
        }
        for (std::size_t i = n_; i-- > 0;) {
            double s = x[i];
            for (std::size_t e = diag_[i] + 1; e < row_[i + 1]; ++e) {
                s -= val_[e] * x[col_[e]];
            }
            x[i] = s / val_[diag_[i]];
        }
        for (std::size_t i = 0; i < n_; ++i) {
            zc[order_[i]] = x[i];
        }
    });
}

}  // namespace potflow::detail
