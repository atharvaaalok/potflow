// Gradients (Solver::gradient) and their pieces: dual numbers through the kernels, transposed
// operators and preconditioners, and whole gradients against finite differences.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <vector>

#include "core/backend.hpp"
#include "core/geometry.hpp"
#include "core/mesh_repair.hpp"
#include "core/preconditioner.hpp"
#include "core/symmetry.hpp"
#include "kernels/dual.hpp"
#include "kernels/panel.hpp"
#include "potflow/shapes.hpp"

using pf::V3;

namespace {

std::vector<double> random_vector(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> v(n);
    for (double& x : v) {
        x = u(rng);
    }
    return v;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

using D12 = pf::Dual<double, 12>;

// The 12 inputs of a panel-target pair: vertices a, b, c and target p, as one array.
using Pair = std::array<double, 12>;

template <class T>
V3<T> at(const std::array<T, 12>& x, int k) {
    return pf::make_v3(x[3 * k], x[3 * k + 1], x[3 * k + 2]);
}

// Every output of the kernels for one pair, in a fixed order.
template <class T>
std::vector<T> outputs(const std::array<T, 12>& x) {
    const V3<T> a = at(x, 0), b = at(x, 1), c = at(x, 2), p = at(x, 3);
    const V3<T> area = pf::cross(b - a, c - a) * T(0.5);
    const V3<T> normal = area * pf::pf_rsqrt(pf::dot(area, area));
    const auto k = pf::source_doublet(p, a, b, c, normal, area);
    const V3<T> g = pf::solid_angle_grad(p, a, b, c);
    const V3<T> e = pf::make_v3(T(0.8), T(0.0), T(0.6));
    const T strip = pf::solid_angle_strip(p, a, b, e);
    const V3<T> sg = pf::solid_angle_strip_grad(p, a, b, e);
    return {k.omega, k.source, k.source_grad.x, k.source_grad.y, k.source_grad.z,
            g.x,     g.y,      g.z,             strip,           sg.x,
            sg.y,    sg.z,     pf::solid_angle_far(p, (a + b + c) * T(1.0 / 3.0), area)};
}

void check_pair(const Pair& x) {
    std::array<D12, 12> xd;
    for (int i = 0; i < 12; ++i) {
        xd[i] = D12::variable(x[i], i);
    }
    const std::vector<D12> out = outputs(xd);
    const double h = 1e-6;
    for (int i = 0; i < 12; ++i) {
        Pair plus = x, minus = x;
        plus[i] += h;
        minus[i] -= h;
        const std::vector<double> op = outputs(plus), om = outputs(minus);
        for (std::size_t o = 0; o < out.size(); ++o) {
            const double fd = (op[o] - om[o]) / (2 * h);
            CHECK(out[o].d[i] == doctest::Approx(fd).scale(1 + std::abs(out[o].v)).epsilon(1e-6));
        }
    }
}

}  // namespace

TEST_CASE("dual numbers through the panel kernels match finite differences") {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (int trial = 0; trial < 40; ++trial) {
        Pair x;
        for (double& v : x) {
            v = u(rng);
        }
        // Some targets close to the panel's plane, where the kernels change branches.
        if (trial % 4 == 0) {
            for (int k = 0; k < 3; ++k) {
                x[9 + k] = (x[k] + x[3 + k] + x[6 + k]) / 3;
            }
            x[11] += 1e-2;
        }
        check_pair(x);
    }
    // p's foot on the end of edge c -> a, where the edge integral changes branches, as a wing
    // tip's cap's centroids are for the panels along its edge.
    check_pair({0, 0, 0, 0.1, 1, 0.05, 1, 0, 0, 0, -0.6, 0.3});
}

TEST_CASE("repair, mirror and wakes keep the maps back to the given mesh") {
    using namespace potflow;
    // A wing whose vertices are each given twice, faces using either copy.
    TriMesh given = shapes::naca_wing("2412", 1, 4, 8, 6);
    const std::size_t nv = given.vertices.size();
    given.vertices.insert(given.vertices.end(), given.vertices.begin(), given.vertices.end());
    for (std::size_t f = 0; f < given.faces.size(); f += 2) {
        for (auto& v : given.faces[f]) {
            v += static_cast<std::uint32_t>(nv);
        }
    }
    TriMesh m = given;
    std::vector<std::uint32_t> source;
    detail::repair(m, {}, source);
    REQUIRE(source.size() == m.vertices.size());
    for (std::size_t v = 0; v < m.vertices.size(); ++v) {
        CHECK(norm(m.vertices[v] - given.vertices[source[v]]) == 0.0);
        CHECK(source[v] < nv);  // the first of the copies welded
    }

    const Plane planes[1] = {{{0, 0, 0}, {0, 1, 0}}};
    TriMesh half = shapes::naca_wing("2412", 1, 4, 8, 6);
    for (Vec3d& v : half.vertices) {
        v.y = std::abs(v.y);
    }
    const detail::Mirrored mr = detail::mirror(half, planes);
    REQUIRE(mr.source.size() == mr.all.vertices.size());
    for (std::size_t i = 0; i < mr.all.vertices.size(); ++i) {
        Vec3d x = mr.own.vertices[mr.source[i]];
        if (mr.copy[i] & 1) {
            x.y = -x.y;
        }
        CHECK(norm(mr.all.vertices[i] - x) == 0.0);
    }

    detail::WakeOptions wo;
    const detail::Geometry g = detail::build_geometry(m, true, wo);
    REQUIRE(g.wake.count() > 0);
    REQUIRE(g.wake.ends.size() == g.wake.count());
    for (std::size_t s = 0; s < g.wake.edges.size(); ++s) {
        CHECK(norm(g.wake.a[s] - (m.vertices[g.wake.ends[s][0]] - g.origin)) < 1e-15);
        CHECK(norm(g.wake.b[s] - (m.vertices[g.wake.ends[s][1]] - g.origin)) < 1e-15);
    }
}

TEST_CASE("the ILU's transposed solve is its solve's transpose") {
    using namespace potflow;
    for (const int size : {10, 60}) {  // one stage, and nested dissection's several
        TriMesh m = shapes::naca_wing("2412", 1, 4, size + 2, size);
        repair(m);
        detail::WakeOptions wo;
        const detail::Geometry g = detail::build_geometry(m, true, wo);
        const detail::Preconditioner pc(g, 2.0);
        const std::size_t n = g.unknowns();
        const int k = 3;
        const std::vector<double> x = random_vector(n * k, 5), y = random_vector(n * k, 6);
        std::vector<double> mx(n * k), my(n * k);
        pc.apply(x.data(), mx.data(), k);
        pc.apply_transposed(y.data(), my.data(), k);
        CHECK(dot(mx, y) == doctest::Approx(dot(x, my)).epsilon(1e-12));
        pc.apply_transposed(y.data(), my.data(), k);  // again, the transposed factors made
        CHECK(dot(mx, y) == doctest::Approx(dot(x, my)).epsilon(1e-12));
    }
}

namespace {

using namespace potflow;

// F = sum_i lambda_i (S sigma - A mu)_i + sum_i g_i . grad(c_i) + sum_p w_p . grad(q_p) on the
// reference backend for a geometry: what Backend::shape differentiates.
struct ShapeCase {
    std::vector<double> lambda, mu, sigma;
    std::vector<Vec3d> g, points, w;

    double value(const detail::Geometry& geo) const {
        const auto be = detail::make_reference_backend(geo);
        const std::size_t n = geo.unknowns();
        std::vector<double> sm(n), am(n);
        be->source(sigma.data(), sm.data(), 1);
        be->apply(mu.data(), am.data(), 1);
        double f = 0;
        for (std::size_t i = 0; i < n; ++i) {
            f += lambda[i] * (sm[i] - am[i]);
        }
        std::vector<Vec3d> at(n), vel(n);
        for (std::size_t i = 0; i < n; ++i) {
            at[i] = geo.body.centroid[i];
        }
        be->velocity(at.data(), n, mu.data(), sigma.data(), {}, vel.data());
        for (std::size_t i = 0; i < n; ++i) {
            f += dot(g[i], vel[i]);
        }
        std::vector<Vec3d> pv(points.size());
        be->velocity(points.data(), points.size(), mu.data(), sigma.data(), {}, pv.data());
        for (std::size_t p = 0; p < points.size(); ++p) {
            f += dot(w[p], pv[p]);
        }
        return f;
    }
};

// Checks Backend::shape for mesh m (wakes along d, attachments off) against central differences
// along random moves of the vertices inside its bounding box, of the wake direction and of the
// field points. sheet_g: velocity weights on thin sheets' panels (where sigma is zero).
void check_shape(const TriMesh& m, bool sheet_g) {
    INFO("sheet_g: ", sheet_g);
    detail::WakeOptions wo;
    wo.direction = normalized(Vec3d{1, 0, 0.1});
    wo.attach = false;
    const detail::Geometry geo = detail::build_geometry(m, true, wo);
    const std::size_t n = geo.unknowns();
    ShapeCase c;
    c.lambda = random_vector(n, 21);
    c.mu = random_vector(n, 22);
    c.sigma = random_vector(n, 23);
    c.g.assign(n, Vec3d{});
    const std::vector<double> gr = random_vector(3 * n, 24);
    for (std::size_t i = 0; i < n; ++i) {
        if (geo.is_sheet(i)) {
            c.sigma[i] = 0;
            if (sheet_g) {
                c.g[i] = {gr[3 * i], gr[3 * i + 1], gr[3 * i + 2]};
            }
        }
    }
    const std::vector<double> pr = random_vector(6 * 5, 25);
    for (std::size_t p = 0; p < 5; ++p) {
        c.points.push_back(Vec3d{pr[6 * p], pr[6 * p + 1], pr[6 * p + 2]} * 1.5);
        c.w.push_back({pr[6 * p + 3], pr[6 * p + 4], pr[6 * p + 5]});
    }
    const auto be = detail::make_reference_backend(geo);
    detail::ShapeGradient out;
    out.panel.assign(3 * geo.body.count(), Vec3d{});
    out.strip.assign(2 * geo.wake.count(), Vec3d{});
    out.points.assign(c.points.size(), Vec3d{});
    detail::AdjointSeeds seeds;
    seeds.lambda = c.lambda.data();
    seeds.g = c.g.data();
    seeds.mu = c.mu.data();
    seeds.sigma = c.sigma.data();
    seeds.points = c.points.data();
    seeds.points_g = c.w.data();
    seeds.m = c.points.size();
    be->shape(seeds, out);

    // Per vertex, through the faces and the strips' ends.
    std::vector<Vec3d> grad(m.vertices.size());
    for (std::size_t f = 0; f < m.faces.size(); ++f) {
        for (int k = 0; k < 3; ++k) {
            grad[m.faces[f][k]] += out.panel[3 * f + k];
        }
    }
    for (std::size_t s = 0; s < geo.wake.count(); ++s) {
        grad[geo.wake.ends[s][0]] += out.strip[2 * s];
        grad[geo.wake.ends[s][1]] += out.strip[2 * s + 1];
    }
    // Moves of vertices off the bounding box's faces (the body frame's origin stays put).
    Vec3d lo = m.vertices[0], hi = lo;
    for (const Vec3d& x : m.vertices) {
        lo = {std::min(lo.x, x.x), std::min(lo.y, x.y), std::min(lo.z, x.z)};
        hi = {std::max(hi.x, x.x), std::max(hi.y, x.y), std::max(hi.z, x.z)};
    }
    const std::vector<double> dr = random_vector(3 * m.vertices.size(), 26);
    std::vector<Vec3d> move(m.vertices.size());
    double predicted = 0;
    for (std::size_t v = 0; v < m.vertices.size(); ++v) {
        const Vec3d& x = m.vertices[v];
        const bool edge = x.x == lo.x || x.y == lo.y || x.z == lo.z || x.x == hi.x ||
                          x.y == hi.y || x.z == hi.z;
        if (!edge) {
            move[v] = {dr[3 * v], dr[3 * v + 1], dr[3 * v + 2]};
            predicted += dot(grad[v], move[v]);
        }
    }
    const double h = 1e-6;
    const auto at = [&](double t) {
        TriMesh mt = m;
        for (std::size_t v = 0; v < mt.vertices.size(); ++v) {
            mt.vertices[v] += move[v] * t;
        }
        return c.value(detail::build_geometry(mt, true, wo));
    };
    const double fd = (at(h) - at(-h)) / (2 * h);
    CHECK(predicted == doctest::Approx(fd).epsilon(1e-6));

    // The wake direction, turned about an axis across it.
    const Vec3d e = wo.direction, u = normalized(cross(e, Vec3d{0, 1, 0}));
    const auto turned = [&](double t) {
        detail::WakeOptions wt = wo;
        wt.direction = normalized(e + u * t);
        return c.value(detail::build_geometry(m, true, wt));
    };
    CHECK(dot(out.direction, u) ==
          doctest::Approx((turned(h) - turned(-h)) / (2 * h)).epsilon(1e-6));

    // The field points.
    ShapeCase moved = c;
    double predicted_p = 0;
    for (std::size_t p = 0; p < c.points.size(); ++p) {
        predicted_p += dot(out.points[p], c.w[p]);
    }
    const auto shifted = [&](double t) {
        for (std::size_t p = 0; p < c.points.size(); ++p) {
            moved.points[p] = c.points[p] + c.w[p] * t;
        }
        return moved.value(geo);
    };
    CHECK(predicted_p == doctest::Approx((shifted(h) - shifted(-h)) / (2 * h)).epsilon(1e-6));
}

}  // namespace

TEST_CASE("reference adjoint operators are the transposes") {
    TriMesh m = shapes::naca_wing("2412", 1, 4, 8, 6);
    repair(m);
    detail::WakeOptions wo;
    const detail::Geometry geo = detail::build_geometry(m, true, wo);
    REQUIRE(geo.neumann_rows > 0);
    const auto be = detail::make_reference_backend(geo);
    const std::size_t n = geo.unknowns();
    const int k = 2;
    const std::vector<double> x = random_vector(n * k, 7), y = random_vector(n * k, 8);
    std::vector<double> ax(n * k), aty(n * k);
    be->apply(x.data(), ax.data(), k);
    be->apply_transposed(y.data(), aty.data(), k);
    CHECK(dot(ax, y) == doctest::Approx(dot(x, aty)).epsilon(1e-12));
    be->source(x.data(), ax.data(), k);
    be->source_transposed(y.data(), aty.data(), k);
    CHECK(dot(ax, y) == doctest::Approx(dot(x, aty)).epsilon(1e-12));

    // velocity at points, against its transpose.
    std::vector<Vec3d> pts, w;
    const std::vector<double> r = random_vector(6 * 7, 9);
    for (std::size_t p = 0; p < 7; ++p) {
        pts.push_back(Vec3d{r[6 * p], r[6 * p + 1], r[6 * p + 2]} * 2.0);
        w.push_back({r[6 * p + 3], r[6 * p + 4], r[6 * p + 5]});
    }
    const std::vector<double> mu = random_vector(n, 10), sigma = random_vector(n, 11);
    std::vector<Vec3d> vel(pts.size());
    be->velocity(pts.data(), pts.size(), mu.data(), sigma.data(), {}, vel.data());
    double lhs = 0;
    for (std::size_t p = 0; p < pts.size(); ++p) {
        lhs += dot(w[p], vel[p]);
    }
    std::vector<double> zm(n, 0.0), zs(n, 0.0);
    be->velocity_transposed(pts.data(), pts.size(), w.data(), zm.data(), zs.data());
    CHECK(lhs == doctest::Approx(dot(zm, mu) + dot(zs, sigma)).epsilon(1e-12));
}

TEST_CASE("reference shape derivatives match finite differences") {
    TriMesh wing = shapes::naca_wing("2412", 1, 4, 8, 6);
    repair(wing);
    check_shape(wing, false);
    TriMesh plate = shapes::plate(1, 2, 6, 6);
    repair(plate);
    check_shape(plate, true);
}
