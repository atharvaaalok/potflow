// Gradients of objectives through the solve (Solver::gradient): a discrete adjoint. For a solution
// mu of A(x) mu = b(x, c) and an objective J(y(x, c, mu)) of the results y, the results' own
// computation is reversed by hand (to mu's cotangent and the direct terms), then A^T lambda =
// mubar gives J's derivatives through mu as lambda . (db - dA mu): the backend's shape derivatives
// for the operators' part, and here those of the sources and the onset terms. Then back through
// the maps from the mesh given to the problem solved: the stretch for compressibility, the mirror
// images and the repair.
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "core/row_scale.hpp"
#include "core/solver_impl.hpp"
#include "kernels/dual.hpp"

namespace potflow {
namespace {

using detail::Geometry;
using detail::PanelSet;

template <class T>
T at(const std::vector<T>& v, std::size_t i) {
    return v.empty() ? T{} : v[i];
}

// Cotangents of a panel's centroid, unit normal and area vector.
struct PanelBar {
    Vec3d centroid, normal, area;
};

// Adds to vb[k] (panel j's vertex k) the derivatives through its centroid, normal and area
// (PanelSet::set).
void panel_back(const PanelSet& b, std::size_t j, const PanelBar& p, Vec3d* vb) {
    const Vec3d n = b.normal[j];
    const Vec3d ab = p.area + (p.normal - n * dot(n, p.normal)) / norm(b.area[j]);
    const Vec3d e1 = b.v1[j] - b.v0[j], e2 = b.v2[j] - b.v0[j];
    const Vec3d e1b = cross(e2, ab) * 0.5, e2b = cross(ab, e1) * 0.5, cb = p.centroid / 3.0;
    vb[0] += cb - e1b - e2b;
    vb[1] += cb + e1b;
    vb[2] += cb + e2b;
}

// Adds to vb[k] the derivatives of qb . row_scale for panel j's vertices.
void row_scale_back(const PanelSet& b, std::size_t j, const Vec3d& qb, Vec3d* vb) {
    using D = pf::Dual<double, 9>;
    const auto vary = [](const Vec3d& x, int i) {
        return pf::make_v3(D::variable(x.x, i), D::variable(x.y, i + 1), D::variable(x.z, i + 2));
    };
    const pf::V3<D> q = detail::row_scale(vary(b.v0[j], 0), vary(b.v1[j], 3), vary(b.v2[j], 6));
    const D t = q.x * qb.x + q.y * qb.y + q.z * qb.z;
    for (int k = 0; k < 3; ++k) {
        vb[k] += Vec3d{t.d[3 * k], t.d[3 * k + 1], t.d[3 * k + 2]};
    }
}

// y = c1 x + c2 a (a . x): compressible flow's maps (Impl::to_solved, to_physical and the stretch)
// with the cotangents of c1, c2 and the axis a gathered as they are reversed.
struct AxisMap {
    double c1 = 1, c2 = 0;
    Vec3d a{};
    double c1_bar = 0, c2_bar = 0;
    Vec3d a_bar{};

    // x's cotangent from y's, yb, at x.
    Vec3d back(const Vec3d& x, const Vec3d& yb) {
        const double ax = dot(a, x), ay = dot(a, yb);
        c1_bar += dot(yb, x);
        c2_bar += ay * ax;
        a_bar += (yb * ax + x * ay) * c2;
        return yb * c1 + a * (c2 * ay);
    }
};

// The derivatives of Impl::pressure's cp with respect to q2 and to M^2.
struct Slope {
    double q2, m2;
};
Slope pressure_slope(double mach, double q2, double cp) {
    if (mach == 0) {
        return {-1, 0};
    }
    const double m2 = mach * mach;
    const double t = 1 + 0.2 * m2 * (1 - q2);
    if (t <= 0) {
        return {0, 1 / (0.7 * m2 * m2)};  // vacuum
    }
    const double t25 = t * t * std::sqrt(t);
    return {-t25, (t25 * (1 - q2) - cp) / m2};
}

// The reverse of panel p's surface gradient g = sum_k w_k (mu[j_k] - mu[p]) (Geometry::grad_*),
// for its cotangent gb: into mub (unknowns') and the centroids' and p's normal's cotangents. The
// weights are weighted least squares' in p's tangent plane, g = B d with d = sum_k w_k f_k dx_k,
// f_k = mu[j_k] - mu[p], dx_k = c[j_k] - c[p], w_k = 1 / |dx_k|^2, and B = E (E^T C E)^-1 E^T for
// any orthonormal basis E of the plane, C = sum_k w_k dx_k dx_k^T. With u = B gb: d's cotangent is
// u and C's -u g^T; E's is (gb - C u) a^T + (d - C g) u_E^T (a, u_E: g's and u's coordinates in
// E), which turning the plane with p's normal gives the normal.
void stencil_back(const Geometry& g, std::size_t p, const Vec3d& gb, const std::vector<double>& mu,
                  std::vector<double>& mub, std::vector<PanelBar>& bar) {
    const std::uint32_t first = g.grad_offset[p], last = g.grad_offset[p + 1];
    if (first == last) {
        return;
    }
    const PanelSet& b = g.body;
    const std::size_t n = g.unknowns();
    double c[3][3] = {};
    Vec3d d{};
    for (std::uint32_t k = first; k < last; ++k) {
        const std::uint32_t j = g.grad_index[k];
        const Vec3d dx = b.centroid[j] - b.centroid[p];
        const double w = 1 / dot(dx, dx);
        const double x[3] = {dx.x, dx.y, dx.z};
        for (int r = 0; r < 3; ++r) {
            for (int s = 0; s < 3; ++s) {
                c[r][s] += w * x[r] * x[s];
            }
        }
        d += dx * (w * (mu[j] - mu[p]));
    }
    const auto times_c = [&](const Vec3d& v) {
        return Vec3d{c[0][0] * v.x + c[0][1] * v.y + c[0][2] * v.z,
                     c[1][0] * v.x + c[1][1] * v.y + c[1][2] * v.z,
                     c[2][0] * v.x + c[2][1] * v.y + c[2][2] * v.z};
    };
    const Vec3d np = b.normal[p];
    const Vec3d e1 = normalized(cross(np, std::abs(np.x) < 0.6 ? Vec3d{1, 0, 0} : Vec3d{0, 1, 0}));
    const Vec3d e2 = cross(np, e1);
    const Vec3d ce1 = times_c(e1), ce2 = times_c(e2);
    const double m11 = dot(e1, ce1), m12 = dot(e1, ce2), m22 = dot(e2, ce2);
    const double inv = 1 / (m11 * m22 - m12 * m12);
    const auto solve = [&](const Vec3d& v) {  // M^-1 E^T v
        const double x = dot(e1, v), y = dot(e2, v);
        return std::array<double, 2>{inv * (m22 * x - m12 * y), inv * (m11 * y - m12 * x)};
    };
    const auto a = solve(d), ub = solve(gb);
    const Vec3d gv = e1 * a[0] + e2 * a[1], u = e1 * ub[0] + e2 * ub[1];
    for (std::uint32_t k = first; k < last; ++k) {
        const std::uint32_t j = g.grad_index[k];
        const Vec3d dx = b.centroid[j] - b.centroid[p];
        const double w = 1 / dot(dx, dx), f = mu[j] - mu[p];
        const double ud = dot(u, dx), gd = dot(gv, dx);
        const double wb = (f - gd) * ud;
        const Vec3d dxb = u * (w * f) - (u * gd + gv * ud) * w - dx * (2 * w * w * wb);
        mub[j % n] += w * ud;
        mub[p] -= w * ud;
        bar[j].centroid += dxb;
        bar[p].centroid -= dxb;
    }
    const Vec3d r1 = gb - times_c(u), r2 = d - times_c(gv);
    const Vec3d eb1 = r1 * a[0] + r2 * ub[0], eb2 = r1 * a[1] + r2 * ub[1];
    bar[p].normal -= e1 * dot(eb1, np) + e2 * dot(eb2, np);
}

// The reverse of thin sheet panel i's Green-Gauss weights (Geometry::sheet_grad_*), each a number
// of halves of the edge terms out_k = (e_k x A) / |A|^2 (e_k = v[k + 1] - v[k], A the area
// vector), for their cotangents wb: into A's and the vertices' (vb).
void sheet_weights_back(const Geometry& g, std::size_t i, const Vec3d* wb, PanelBar& bar,
                        Vec3d* vb) {
    const PanelSet& b = g.body;
    Vec3d outb[3] = {};
    const std::uint32_t first = g.sheet_grad_offset[i];
    for (std::uint32_t k = first; k < g.sheet_grad_offset[i + 1]; ++k) {
        for (int edge = 0; edge < 3; ++edge) {
            outb[edge] += wb[k - first] * (0.5 * ((g.sheet_grad_halves[k] >> (2 * edge)) & 3));
        }
    }
    const Vec3d v[3] = {b.v0[i], b.v1[i], b.v2[i]};
    const Vec3d area = b.area[i];
    const double s = 1 / dot(area, area);
    for (int k = 0; k < 3; ++k) {
        const Vec3d e = v[(k + 1) % 3] - v[k];
        const Vec3d out = cross(e, area) * s;
        const Vec3d eb = cross(area, outb[k]) * s;
        bar.area += cross(outb[k], e) * s - area * (2 * s * dot(outb[k], out));
        vb[(k + 1) % 3] += eb;
        vb[k] -= eb;
    }
}

}  // namespace

void Solver::Impl::gradients(std::span<const Result* const> results,
                             std::span<const Cotangents* const> cotangents,
                             std::span<Gradient* const> out) {
    const Geometry& g = geo;
    const Geometry& s = solving();
    const PanelSet& b = g.body;
    const std::size_t n = g.unknowns(), all = b.count(), strips = g.wake.count();
    const auto kk = results.size();
    const bool sheets = g.sheet_panels > 0;
    const bool compressible = mach > 0;
    const double pi4 = 4 * std::numbers::pi;
    detail::Backend& operators = adjoint_operators();
    detail::Backend& shapes = operator_shapes();

    // Each condition's state between the passes.
    struct State {
        std::vector<double> mu, sigma;  // the problem solved's
        std::vector<double> mub, sigmab;
        std::vector<PanelBar> panel;  // physical panels'
        std::vector<Vec3d> corner;    // physical panels' vertices' (3 per panel)
        std::vector<Vec3d> induced_b;  // weights of the velocity induced at sheets' panels
        std::vector<Vec3d> local, at, at_b;  // field points: in the body frame, as solved, weights
        std::vector<Vec3d> point_b;
        AxisMap solved, physical, stretch;
        Vec3d velocity_b{}, rotation_b{}, ref_b{};
        double q_b = 0, m2_b = 0, beta_b = 0;
        // The induced drag's: the strips' ends' (physical), the wake direction's, the density's.
        std::vector<Vec3d> end_b;
        Vec3d direction_b{};
        double density_b = 0;
    };
    std::vector<State> state(kk);
    std::vector<double> rhs(kk * n, 0.0);
    for (std::size_t q = 0; q < kk; ++q) {
        const Result& r = *results[q];
        const Cotangents& ct = *cotangents[q];
        const Conditions& c = r.conditions;
        State& st = state[q];
        if (compressible) {
            st.solved = {beta, 1 - beta, axis};
            st.physical = {1 / beta, 1 / (beta * beta) - 1 / beta, axis};
            st.stretch = {1, 1 / beta - 1, axis};
        }
        st.mu.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            st.mu[i] = r.potential[i] * beta;
        }
        st.sigma.resize(n);
        sources(c, st.sigma.data());
        std::vector<Vec3d> induced;
        const Result y = finish(c, st.mu, {}, &induced);
        std::vector<double> mu(all);  // the physical potential, images' too
        for (std::size_t j = 0; j < all; ++j) {
            mu[j] = y.potential[j % n];
        }
        st.mub.assign(n, 0.0);
        st.panel.assign(all, PanelBar{});
        st.corner.assign(3 * all, Vec3d{});
        st.induced_b.assign(n, Vec3d{});

        // The induced drag (trefftz.hpp), the whole wake's over the copies.
        if (ct.induced_drag != 0 && strips > 0) {
            const double per = ct.induced_drag / static_cast<double>(copies);
            std::vector<double> mu_b(all, 0.0);
            st.end_b.assign(2 * strips, Vec3d{});
            const std::span<Vec3d> ends(st.end_b);
            st.direction_b = detail::induced_drag_back(g.wake, mu, c.density, per, mu_b,
                                                       ends.first(strips), ends.last(strips));
            for (std::size_t j = 0; j < all; ++j) {
                st.mub[j % n] += mu_b[j];
            }
            st.density_b = per * detail::induced_drag(g.wake, mu, 1.0);
        }

        // The results, reversed.
        const Vec3d ref = c.reference_point - g.origin;
        const double v2 = dot(c.velocity, c.velocity), inv_v2 = v2 > 0 ? 1 / v2 : 1.0;
        const double qd = y.dynamic_pressure;
        st.q_b = ct.dynamic_pressure;
        std::vector<Vec3d> wb;
        for (std::size_t i = 0; i < n; ++i) {
            PanelBar& pb = st.panel[i];
            const Vec3d ri = b.centroid[i] - ref, nrm = b.normal[i];
            const Vec3d on = onset(c, b.centroid[i], ref);
            const Vec3d fb = ct.force + cross(ct.moment, ri);
            const double af = dot(b.area[i], fb);
            Vec3d on_b{};
            st.mub[i] += at(ct.potential, i);
            if (g.is_sheet(i)) {
                const double cp = y.cp[i], ck = y.cp_back[i];
                const Vec3d f = b.area[i] * ((ck - cp) * qd);
                pb.centroid += cross(f, ct.moment);
                st.ref_b -= cross(f, ct.moment);
                pb.area += fb * ((ck - cp) * qd);
                st.q_b += (ck - cp) * af;
                const Vec3d &v = y.velocity[i], &vk = y.velocity_back[i];
                const double q2 = dot(v, v) * inv_v2, q2k = dot(vk, vk) * inv_v2;
                const Slope sl = pressure_slope(mach, q2, cp), slk = pressure_slope(mach, q2k, ck);
                const double cpb = at(ct.cp, i) - qd * af, ckb = at(ct.cp_back, i) + qd * af;
                st.m2_b += cpb * sl.m2 + ckb * slk.m2;
                const Vec3d vb = at(ct.velocity, i) + v * (2 * cpb * sl.q2 * inv_v2);
                const Vec3d vkb = at(ct.velocity_back, i) + vk * (2 * ckb * slk.q2 * inv_v2);
                if (v2 > 0) {
                    st.velocity_b -=
                        c.velocity * (2 * (cpb * sl.q2 * q2 + ckb * slk.q2 * q2k) / v2);
                }
                // velocity = tangential + g / 2, velocity_back = tangential - g / 2, tangential the
                // mean's part along the panel, the mean the onset plus to_physical(induced).
                const Vec3d tb = vb + vkb, gb = (vb - vkb) * 0.5;
                const Vec3d mean = on + to_physical(induced[i]);
                const Vec3d mb = tb - nrm * dot(nrm, tb);
                pb.normal -= tb * dot(mean, nrm) + mean * dot(nrm, tb);
                on_b += mb;
                st.induced_b[i] = st.physical.back(induced[i], mb);
                wb.clear();
                for (std::uint32_t k = g.sheet_grad_offset[i]; k < g.sheet_grad_offset[i + 1];
                     ++k) {
                    const std::uint32_t j = g.sheet_grad_index[k];
                    st.mub[j % n] += dot(g.sheet_grad_weight[k], gb);
                    wb.push_back(gb * mu[j]);
                }
                sheet_weights_back(g, i, wb.data(), pb, &st.corner[3 * i]);
            } else {
                const double cp = y.cp[i];
                const Vec3d f = b.area[i] * (-cp * qd);
                pb.centroid += cross(f, ct.moment);
                st.ref_b -= cross(f, ct.moment);
                pb.area += fb * (-cp * qd);
                st.q_b -= cp * af;
                const Vec3d& v = y.velocity[i];
                const double q2 = dot(v, v) * inv_v2;
                const Slope sl = pressure_slope(mach, q2, cp);
                // cp_back and velocity_back are cp and velocity on closed bodies.
                const double cpb = at(ct.cp, i) + at(ct.cp_back, i) - qd * af;
                st.m2_b += cpb * sl.m2;
                const Vec3d vb = at(ct.velocity, i) + at(ct.velocity_back, i) +
                                 v * (2 * cpb * sl.q2 * inv_v2);
                if (v2 > 0) {
                    st.velocity_b -= c.velocity * (2 * cpb * sl.q2 * q2 / v2);
                }
                // velocity = the onset's part along the panel + the surface gradient of mu.
                on_b += vb - nrm * dot(nrm, vb);
                pb.normal -= vb * dot(on, nrm) + on * dot(nrm, vb);
                stencil_back(g, i, vb, mu, st.mub, st.panel);
            }
            // onset = V - w x (centroid - ref)
            st.velocity_b += on_b;
            st.rotation_b += cross(on_b, ri);
            pb.centroid += cross(c.rotation, on_b);
            st.ref_b -= cross(c.rotation, on_b);
        }

        // Velocities in the flow: onset + to_physical(induced at the point as solved).
        const std::size_t m = ct.points.size();
        if (ct.field.size() != m) {
            throw std::invalid_argument("potflow: Cotangents::field needs one vector per point");
        }
        st.local.resize(m);
        st.at.resize(m);
        st.at_b.resize(m);
        st.point_b.assign(m, Vec3d{});
        for (std::size_t p = 0; p < m; ++p) {
            st.local[p] = ct.points[p] - g.origin;
            st.at[p] = to_solved_point(st.local[p]);
        }
        std::vector<Vec3d> field(compressible ? m : 0);
        if (compressible && m > 0) {
            backend->velocity(st.at.data(), m, st.mu.data(), st.sigma.data(), {}, field.data());
        }
        for (std::size_t p = 0; p < m; ++p) {
            const Vec3d& w = ct.field[p];
            st.velocity_b += w;
            st.rotation_b += cross(w, st.local[p] - ref);
            st.point_b[p] += cross(c.rotation, w);
            st.ref_b -= cross(c.rotation, w);
            st.at_b[p] = st.physical.back(compressible ? field[p] * kInv4Pi : Vec3d{}, w) * kInv4Pi;
        }

        // mu = the solution / beta.
        for (std::size_t i = 0; i < n; ++i) {
            st.beta_b -= st.mub[i] * y.potential[i] / beta;
            st.mub[i] /= beta;
        }
        // The flow's velocity at sheets' panels and at the points, transposed.
        std::vector<Vec3d> pts, pw;
        for (std::size_t i = 0; i < n; ++i) {
            if (g.is_sheet(i)) {
                st.induced_b[i] = st.induced_b[i] * kInv4Pi;
                pts.push_back(s.body.centroid[i]);
                pw.push_back(st.induced_b[i]);
            }
        }
        pts.insert(pts.end(), st.at.begin(), st.at.end());
        pw.insert(pw.end(), st.at_b.begin(), st.at_b.end());
        st.sigmab.assign(n, 0.0);
        if (!pts.empty()) {
            gradient_backend().velocity_transposed(pts.data(), pts.size(), pw.data(), st.mub.data(),
                                                   st.sigmab.data());
        }
        std::copy(st.mub.begin(), st.mub.end(), rhs.begin() + static_cast<std::ptrdiff_t>(q * n));
    }

    // The adjoint: A^T lambda = mubar, all conditions together.
    std::vector<double> lambda(kk * n, 0.0);
    const bool warm = inherited.k == kk && inherited.lambda.size() == lambda.size();
    if (warm) {
        lambda = inherited.lambda;
    }
    std::unique_ptr<detail::Krylov> kr =
        operators.krylov_transposed(rhs.data(), warm ? lambda.data() : nullptr,
                                    static_cast<int>(kk), detail::GmresOptions{}.restart, radius);
    std::function<detail::BlockOperator()> make;
    if (!kr && radius > 0) {
        make = [this, &operators] {
            if (detail::BlockOperator m = operators.preconditioner_transposed(radius)) {
                return m;
            }
            if (!preconditioner) {
                preconditioner = std::make_unique<detail::Preconditioner>(solving(), radius);
            }
            return detail::BlockOperator([this](const double* r, double* z, int k) {
                preconditioner->apply_transposed(r, z, k);
            });
        };
    }
    if (!kr) {
        kr = detail::make_host_krylov(
            n, static_cast<int>(kk), detail::GmresOptions{}.restart,
            [&operators](const double* x, double* y, int k) {
                operators.apply_transposed(x, y, k);
            },
            rhs.data(), lambda.data(), std::move(make));
    }
    const detail::GmresStats stats = run(*kr, static_cast<int>(kk));
    kr->solution(lambda.data());
    last.lambda = lambda;
    last.k = kk;
    std::vector<double> st_lambda(kk * n);
    operators.source_transposed(lambda.data(), st_lambda.data(), static_cast<int>(kk));

    for (std::size_t q = 0; q < kk; ++q) {
        const Conditions& c = results[q]->conditions;
        State& st = state[q];
        const double* lam = lambda.data() + q * n;
        for (std::size_t i = 0; i < n; ++i) {
            st.sigmab[i] += st_lambda[q * n + i];
        }
        // The operators' part, lambda . (dS sigma - dA mu), and the flow's velocities'.
        detail::AdjointSeeds seeds;
        seeds.lambda = lam;
        seeds.g = sheets ? st.induced_b.data() : nullptr;
        seeds.mu = st.mu.data();
        seeds.sigma = st.sigma.data();
        seeds.points = st.at.data();
        seeds.points_g = st.at_b.data();
        seeds.m = st.at.size();
        seeds.direction = !options.wake_direction;
        detail::ShapeGradient sg;
        sg.panel.assign(3 * all, Vec3d{});
        sg.strip.assign(2 * strips, Vec3d{});
        sg.points.assign(st.at.size(), Vec3d{});
        if (shapes.has_gradients()) {
            shapes.shape(seeds, sg);
        } else {
            // The operators' terms on the solver's backend, the flow field's on the CPU's.
            detail::AdjointSeeds field = seeds;
            seeds.g = nullptr;
            seeds.m = 0;
            shapes.shape(seeds, sg);
            if (field.g != nullptr || field.m > 0) {
                field.lambda = nullptr;
                gradient_backend().shape(field, sg);
            }
        }

        // The sources, sigma = -n . to_solved(onset), and sheets' rows' onset terms,
        // -4 pi q . to_solved(onset): both -v . to_solved(onset) for a vector v of the problem
        // solved's panel.
        const Vec3d ref = c.reference_point - g.origin;
        std::vector<Vec3d>& solved_corner = sg.panel;
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3d on = onset(c, b.centroid[i], ref);
            const Vec3d ts = to_solved(on);
            Vec3d on_b;
            if (s.is_sheet(i)) {
                const Vec3d v = s.sheet[i] * pi4;
                row_scale_back(s.body, i, ts * (-pi4 * lam[i]), &solved_corner[3 * i]);
                on_b = st.solved.back(on, v * -lam[i]);
            } else {
                PanelBar nb;
                nb.normal = ts * -st.sigmab[i];
                panel_back(s.body, i, nb, &solved_corner[3 * i]);
                on_b = st.solved.back(on, s.body.normal[i] * -st.sigmab[i]);
            }
            st.velocity_b += on_b;
            st.rotation_b += cross(on_b, b.centroid[i] - ref);
            st.panel[i].centroid += cross(c.rotation, on_b);
            st.ref_b -= cross(c.rotation, on_b);
        }

        // Back to the physical panels' vertices, through the stretch, and to the mesh's.
        for (std::size_t j = 0; j < all; ++j) {
            const Vec3d v[3] = {b.v0[j], b.v1[j], b.v2[j]};
            for (int k = 0; k < 3; ++k) {
                st.corner[3 * j + k] += st.stretch.back(v[k], solved_corner[3 * j + k]);
            }
            panel_back(b, j, st.panel[j], &st.corner[3 * j]);
        }
        std::vector<Vec3d> vertex(mesh.vertices.size());
        for (std::size_t j = 0; j < all; ++j) {
            for (int k = 0; k < 3; ++k) {
                vertex[mesh.faces[j][k]] += st.corner[3 * j + k];
            }
        }
        for (std::size_t w = 0; w < strips; ++w) {
            vertex[g.wake.ends[w][0]] += st.stretch.back(g.wake.a[w], sg.strip[2 * w]);
            vertex[g.wake.ends[w][1]] += st.stretch.back(g.wake.b[w], sg.strip[2 * w + 1]);
        }
        for (std::size_t w = 0; w < st.end_b.size() / 2; ++w) {
            vertex[g.wake.ends[w][0]] += st.end_b[w];
            vertex[g.wake.ends[w][1]] += st.end_b[strips + w];
        }
        Gradient& gr = *out[q];
        gr.points.resize(st.at.size());
        for (std::size_t p = 0; p < st.at.size(); ++p) {
            gr.points[p] = st.point_b[p] + st.stretch.back(st.local[p], sg.points[p]);
        }
        if (copies > 1) {
            std::vector<Vec3d> own_b(own.vertices.size());
            mirror_map.pull_back(vertex, own_b);
            vertex = std::move(own_b);
        }
        gr.vertices.assign(given_vertices, Vec3d{});
        for (std::size_t v = 0; v < vertex.size(); ++v) {
            gr.vertices[given.empty() ? v : given[v]] += vertex[v];
        }

        // The wake's direction and compressibility's axis: the freestream's unless set.
        Vec3d dir_b = sg.direction + st.direction_b;
        if (compressible) {
            dir_b += st.solved.a_bar + st.physical.a_bar + st.stretch.a_bar;
            st.beta_b += st.solved.c1_bar - st.solved.c2_bar;
            st.beta_b += -st.physical.c1_bar / (beta * beta) +
                         st.physical.c2_bar * (1 / (beta * beta) - 2 / (beta * beta * beta));
            st.beta_b -= st.stretch.c2_bar / (beta * beta);
        }
        const double speed = norm(c.velocity);
        if (!options.wake_direction && speed > 0) {
            const Vec3d e = c.velocity / speed;
            st.velocity_b += (dir_b - e * dot(e, dir_b)) / speed;
        }
        // q = density |V|^2 / 2
        st.velocity_b += c.velocity * (st.q_b * c.density);
        gr.velocity = st.velocity_b;
        gr.rotation = st.rotation_b;
        gr.reference_point = st.ref_b;
        gr.density = st.q_b * 0.5 * dot(c.velocity, c.velocity) + st.density_b;
        gr.mach = compressible ? -st.beta_b * mach / beta + st.m2_b * 2 * mach : 0.0;
        gr.iterations = stats.iterations;
        gr.residual = stats.residual;
    }
}

std::vector<Gradient> Solver::gradient(std::span<const Result> results,
                                       std::span<const Cotangents> cotangents) {
    if (cotangents.size() != results.size()) {
        throw std::invalid_argument("potflow: gradient needs one Cotangents per result");
    }
    std::vector<Gradient> out(results.size());
    std::vector<bool> done(results.size(), false);
    for (std::size_t first = 0; first < results.size(); ++first) {
        if (done[first]) {
            continue;
        }
        const Conditions& c = results[first].conditions;
        impl_->prepare(c.velocity, c.mach);
        const std::size_t n = impl_->geo.unknowns();
        std::vector<const Result*> rs;
        std::vector<const Cotangents*> cs;
        std::vector<Gradient*> gs;
        for (std::size_t i = first; i < results.size(); ++i) {
            if (done[i] || !impl_->serves(results[i].conditions)) {
                continue;
            }
            const Result& r = results[i];
            const Cotangents& ct = cotangents[i];
            if (r.potential.size() != n) {
                throw std::invalid_argument(
                    "potflow: result does not belong to this solver's mesh");
            }
            for (const std::size_t size : {ct.cp.size(), ct.cp_back.size(), ct.potential.size(),
                                            ct.velocity.size(), ct.velocity_back.size()}) {
                if (size != 0 && size != n) {
                    throw std::invalid_argument(
                        "potflow: per-face cotangents need one value per face");
                }
            }
            if (ct.field.size() != ct.points.size()) {
                throw std::invalid_argument(
                    "potflow: Cotangents::field needs one velocity weight per point");
            }
            if ((!ct.cp_back.empty() || !ct.velocity_back.empty()) && r.cp_back.empty()) {
                throw std::invalid_argument("potflow: the mesh has no thin sheets' back sides");
            }
            rs.push_back(&r);
            cs.push_back(&ct);
            gs.push_back(&out[i]);
            done[i] = true;
        }
        impl_->gradients(rs, cs, gs);
    }
    return out;
}

}  // namespace potflow
