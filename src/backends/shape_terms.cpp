#include "backends/shape_terms.hpp"

#include <numbers>

#include "core/parallel.hpp"
#include "core/row_scale.hpp"
#include "kernels/dual.hpp"
#include "kernels/panel.hpp"

namespace potflow::detail {

Vec3d panel_vertex(const PanelData& d, std::size_t s, int k) {
    const PanelRecord& p = d.panels[s];
    const PanelLo& lo = d.lo[s];
    const float* o = k == 0 ? p.o0 : k == 1 ? p.o1 : p.o2;
    const float* ol = k == 0 ? lo.o0 : k == 1 ? lo.o1 : lo.o2;
    return {double(p.c[0]) + o[0] + double(ol[0]), double(p.c[1]) + o[1] + double(ol[1]),
            double(p.c[2]) + o[2] + double(ol[2])};
}

void add_target_terms(const PanelData& d, const AdjointSeeds& seeds, const double* gt,
                      const double* gq, std::vector<Vec3d>& grad) {
    using D9 = pf::Dual<double, 9>;
    parallel_for(d.m, [&](std::size_t s) {
        const std::size_t i = d.order[s];
        const Vec3d t{gt[3 * s], gt[3 * s + 1], gt[3 * s + 2]};
        for (int v = 0; v < 3; ++v) {
            grad[3 * s + static_cast<std::size_t>(v)] += t * (1.0 / 3.0);
        }
        const bool neumann = !d.qx.empty() && (d.qx[s] != 0 || d.qy[s] != 0 || d.qz[s] != 0);
        const bool sheet = !d.reach.empty() && d.reach[s] > 1.0f;
        const double li = seeds.lambda != nullptr ? seeds.lambda[i] : 0.0;
        double potential = 0;  // the rows' weights on the target's potential
        if (seeds.lambda != nullptr) {
            d.each_potential(
                s, [&](std::size_t j, double w) { potential += w * seeds.lambda[d.order[j]]; });
        }
        const double mi = seeds.mu[i], si = seeds.sigma[i];
        const Vec3d gi = seeds.g != nullptr && sheet ? seeds.g[i] : Vec3d{};
        const bool own = (li != 0 && si != 0) || dot(gi, gi) > 0;
        if (!neumann && !own) {
            return;
        }
        const Vec3d x[3] = {panel_vertex(d, s, 0), panel_vertex(d, s, 1), panel_vertex(d, s, 2)};
        pf::V3<D9> v[3];
        for (int k = 0; k < 3; ++k) {
            v[k] = pf::make_v3(D9::variable(x[k].x, 3 * k), D9::variable(x[k].y, 3 * k + 1),
                               D9::variable(x[k].z, 3 * k + 2));
        }
        const pf::V3<D9> c = (v[0] + v[1] + v[2]) * D9(1.0 / 3.0);
        const pf::V3<D9> area = pf::cross(v[1] - v[0], v[2] - v[0]) * D9(0.5);
        const pf::V3<D9> normal = area * pf::pf_rsqrt(pf::dot(area, area));
        D9 f(0.0);
        if (neumann) {
            const pf::V3<D9> q = row_scale(v[0], v[1], v[2]);
            Vec3d g = gq != nullptr ? Vec3d{gq[3 * s], gq[3 * s + 1], gq[3 * s + 2]} : Vec3d{};
            if (seeds.q != nullptr) {
                g += seeds.q[i];
            }
            f = f + D9(g.x) * q.x + D9(g.y) * q.y + D9(g.z) * q.z;
            // Its own source's limit, 2 pi q.n; its own doublet's, q.grad Omega, is -2 pi.
            if (li != 0 && si != 0) {
                f = f + D9(li * si * 2 * std::numbers::pi) * pf::dot(q, normal);
            }
        }
        if (const double l = neumann ? potential : li; l != 0 && si != 0) {
            // Its own source at its centroid; its own doublet's is -2 pi.
            f = f + D9(l * si) * pf::source_doublet(c, v[0], v[1], v[2], normal, area).source;
        }
        if (dot(gi, gi) > 0) {
            // Its own doublet's velocity at its centroid (a sheet's sigma is zero).
            const pf::V3<D9> u = pf::solid_angle_grad(c, v[0], v[1], v[2]);
            f = f + D9(mi) * (D9(gi.x) * u.x + D9(gi.y) * u.y + D9(gi.z) * u.z);
        }
        for (int k = 0; k < 3; ++k) {
            grad[3 * s + static_cast<std::size_t>(k)] +=
                Vec3d{f.d[3 * k], f.d[3 * k + 1], f.d[3 * k + 2]};
        }
    });
}

void store_shape(const PanelData& d, const AdjointSeeds& seeds, const std::vector<Vec3d>& grad,
                 const double* gs, const Vec3d& moment, ShapeGradient& out) {
    for (std::size_t s = 0; s < d.n; ++s) {
        for (std::size_t k = 0; k < 3; ++k) {
            out.panel[3 * d.order[s] + k] += grad[3 * s + k];
        }
    }
    const std::size_t ns = d.strips.size();
    for (std::size_t w = 0; w < ns; ++w) {
        out.strip[2 * d.strip_order[w]] += {gs[6 * w], gs[6 * w + 1], gs[6 * w + 2]};
        out.strip[2 * d.strip_order[w] + 1] += {gs[6 * w + 3], gs[6 * w + 4], gs[6 * w + 5]};
    }
    if (ns > 0 && seeds.direction) {
        const Vec3d e{d.dir[0], d.dir[1], d.dir[2]};
        out.direction += cross(e * (1 / norm(e)), moment);
    }
}

}  // namespace potflow::detail
