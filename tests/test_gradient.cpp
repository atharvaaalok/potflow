// Gradients (Solver::gradient) and their pieces: dual numbers through the kernels, transposed
// operators and preconditioners, and whole gradients against finite differences.
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "core/backend.hpp"
#include "core/geometry.hpp"
#include "core/mesh_repair.hpp"
#include "core/preconditioner.hpp"
#include "core/symmetry.hpp"
#include "kernels/dual.hpp"
#include "kernels/panel.hpp"
#include "kernels/shape.hpp"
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

TEST_CASE("the closed-form vertex derivatives match dual numbers") {
    using D9 = pf::Dual<double, 9>;
    using D6 = pf::Dual<double, 6>;
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    const auto vary = [](const pf::V3<double>& a, int first) {
        return pf::make_v3(D9::variable(a.x, first), D9::variable(a.y, first + 1),
                           D9::variable(a.z, first + 2));
    };
    const auto lift = [](const pf::V3<double>& a) {
        return pf::make_v3(D9(a.x), D9(a.y), D9(a.z));
    };
    std::string what;
    const auto close = [&what](const pf::V3<double>& g, const auto& x, int first) {
        const double scale = 1e-9 + std::abs(g.x) + std::abs(g.y) + std::abs(g.z);
        INFO(what, " value ", x.v, " first ", first, " grad ", g.x, " ", g.y, " ", g.z);
        CHECK(std::abs(g.x - x.d[first]) <= 1e-9 * scale);
        CHECK(std::abs(g.y - x.d[first + 1]) <= 1e-9 * scale);
        CHECK(std::abs(g.z - x.d[first + 2]) <= 1e-9 * scale);
    };
    for (int trial = 0; trial < 90; ++trial) {
        INFO("trial ", trial);
        pf::V3<double> v[3], p = pf::make_v3(u(rng), u(rng), u(rng)) * 1.5;
        for (auto& x : v) {
            x = pf::make_v3(u(rng), u(rng), u(rng));
        }
        const pf::V3<double> mid = (v[0] + v[1] + v[2]) * (1.0 / 3.0);
        if (trial % 6 == 0) {  // near the panel's plane
            p = mid + pf::make_v3(u(rng), u(rng), u(rng)) * 0.3;
        } else if (trial % 6 == 1) {  // in its plane, outside it (a neighbour's centroid)
            p = v[0] + (v[0] - mid) * (0.2 + std::abs(u(rng)));
        } else if (trial % 6 == 2) {  // close to an edge
            p = (v[0] + v[1]) * 0.5 + pf::make_v3(u(rng), u(rng), u(rng)) * 1e-3;
        } else if (trial % 6 == 3) {  // over a vertex
            p = v[2] + pf::cross(v[1] - v[0], v[2] - v[0]) * (0.3 * u(rng));
        }
        const pf::V3<D9> w0 = vary(v[0], 0), w1 = vary(v[1], 3), w2 = vary(v[2], 6);
        const pf::V3<D9> area = pf::cross(w1 - w0, w2 - w0) * D9(0.5);
        const pf::V3<D9> c = (w0 + w1 + w2) * D9(1.0 / 3.0);
        // The solid angle.
        const D9 om = pf::solid_angle(lift(p), w0, w1, w2, area);
        const auto g = pf::solid_angle_vertex_grad(v[0] - p, v[1] - p, v[2] - p);
        what = "solid angle";
        close(g.v0, om, 0), close(g.v1, om, 3), close(g.v2, om, 6);
        // The point forms, about the centroid.
        const pf::V3<double> cv = (v[0] + v[1] + v[2]) * (1.0 / 3.0);
        const pf::V3<double> av = pf::cross(v[1] - v[0], v[2] - v[0]) * 0.5;
        const double a = std::sqrt(pf::dot(av, av));
        const D9 pd = pf::solid_angle_far(lift(p), c, area);
        const auto gd = pf::point_doublet_vertex_grad(p - cv, av, v[0] - cv, v[1] - cv, v[2] - cv);
        what = "point doublet";
        close(gd.v0, pd, 0), close(gd.v1, pd, 3), close(gd.v2, pd, 6);
        const D9 ps = pf::source_far(lift(p), c, pf::pf_sqrt(pf::dot(area, area)));
        const auto gs =
            pf::point_source_vertex_grad(p - cv, a, av * (1 / a), v[0] - cv, v[1] - cv, v[2] - cv);
        what = "point source";
        close(gs.v0, ps, 0), close(gs.v1, ps, 3), close(gs.v2, ps, 6);
        // The exact source.
        const pf::V3<D9> nv = area * pf::pf_rsqrt(pf::dot(area, area));
        const D9 es = pf::source_doublet(lift(p), w0, w1, w2, nv, area).source;
        const auto ge0 = pf::source_vertex_grad(v[0] - p, v[1] - p, v[2] - p, av * (1 / a), av);
        what = "exact source";
        close(ge0.v0, es, 0), close(ge0.v1, es, 3), close(ge0.v2, es, 6);
        // A strip from v0 to v1 along e.
        const pf::V3<double> e = pf::make_v3(1.0, 0.2 * u(rng), 0.2 * u(rng));
        const pf::V3<double> en = e * (1 / std::sqrt(pf::dot(e, e)));
        const pf::V3<D6> sa = pf::make_v3(D6::variable(v[0].x, 0), D6::variable(v[0].y, 1),
                                          D6::variable(v[0].z, 2));
        const pf::V3<D6> sb = pf::make_v3(D6::variable(v[1].x, 3), D6::variable(v[1].y, 4),
                                          D6::variable(v[1].z, 5));
        const D6 so = pf::solid_angle_strip(pf::make_v3(D6(p.x), D6(p.y), D6(p.z)), sa, sb,
                                            pf::make_v3(D6(en.x), D6(en.y), D6(en.z)));
        const auto ge = pf::strip_end_grad(v[0] - p, v[1] - v[0], en);
        what = "strip";
        close(ge.a, so, 0), close(ge.b, so, 3);
    }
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
    REQUIRE(mr.map.source.size() == mr.all.vertices.size());
    for (std::size_t i = 0; i < mr.all.vertices.size(); ++i) {
        Vec3d x = mr.own.vertices[mr.map.source[i]];
        if (mr.map.copy[i] & 1) {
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

namespace {

// An objective linear in every output of a result, with random weights: its cotangents are the
// weights. For a mesh with sheets, the back sides' too; m field points around the body.
struct Objective {
    Cotangents ct;

    Objective(const Result& r, std::size_t m, unsigned seed) {
        const std::size_t n = r.cp.size();
        const std::vector<double> x = random_vector(16 * n + 6 * m + 8, seed);
        std::size_t k = 0;
        const auto vec = [&] {
            const Vec3d v{x[k], x[k + 1], x[k + 2]};
            k += 3;
            return v;
        };
        for (std::size_t i = 0; i < n; ++i) {
            ct.cp.push_back(x[k++]);
            ct.potential.push_back(x[k++]);
            ct.velocity.push_back(vec());
            if (!r.cp_back.empty()) {
                ct.cp_back.push_back(x[k++]);
                ct.velocity_back.push_back(vec());
            }
        }
        ct.force = vec();
        ct.moment = vec();
        ct.dynamic_pressure = x[k++];
        ct.induced_drag = x[k++];
        for (std::size_t p = 0; p < m; ++p) {
            ct.points.push_back(vec() * 1.5 + Vec3d{0.5, 0, 0});
            ct.field.push_back(vec());
        }
    }

    double operator()(Solver& s, const Result& r) const {
        double j = 0;
        for (std::size_t i = 0; i < ct.cp.size(); ++i) {
            j += ct.cp[i] * r.cp[i] + ct.potential[i] * r.potential[i] +
                 dot(ct.velocity[i], r.velocity[i]);
            if (!ct.cp_back.empty()) {
                j += ct.cp_back[i] * r.cp_back[i] + dot(ct.velocity_back[i], r.velocity_back[i]);
            }
        }
        j += dot(ct.force, r.force) + dot(ct.moment, r.moment) +
             ct.dynamic_pressure * r.dynamic_pressure + ct.induced_drag * r.induced_drag;
        const std::vector<Vec3d> v = s.velocity_at(ct.points, r);
        for (std::size_t p = 0; p < v.size(); ++p) {
            j += dot(ct.field[p], v[p]);
        }
        return j;
    }
};

// Checks Solver::gradient on the reference backend against central differences: along a random
// move of the vertices (planar_on: those on a symmetry plane y = 0 stay on it), and of each
// condition. With induced_only, of the induced drag alone (which the others would swamp).
void check_gradient(const TriMesh& mesh, SolverOptions opt, const Conditions& c, std::size_t m,
                    bool induced_only = false) {
    opt.backend = Backend::Reference;
    opt.tolerance = 1e-13;
    Solver solver(mesh, opt);
    const Result r = solver.solve(c);
    Objective j(r, m, 31);
    if (induced_only) {
        REQUIRE(r.induced_drag > 0);
        j.ct = Cotangents{};
        j.ct.induced_drag = 1;
        m = 0;
    }
    const std::vector<Gradient> gs = solver.gradient({&r, 1}, {&j.ct, 1});
    const Gradient& g = gs[0];
    REQUIRE(g.vertices.size() == mesh.vertices.size());
    const auto value = [&](const TriMesh& mm, const Conditions& cc, const Objective& jj) {
        Solver s(mm, opt);
        return jj(s, s.solve(cc));
    };
    const double h = 2.5e-6;

    // Translation: moving everything (along the symmetry plane y = 0, if any) moves nothing.
    Vec3d sum = g.reference_point;
    for (const Vec3d& v : g.vertices) {
        sum += v;
    }
    for (const Vec3d& v : g.points) {
        sum += v;
    }
    double scale = norm(g.reference_point);
    for (const Vec3d& v : g.vertices) {
        scale += norm(v);
    }
    if (!opt.symmetry_planes.empty()) {
        sum.y = 0;
    }
    CHECK(norm(sum) <= 1e-9 * scale);

    // The vertices.
    const std::vector<double> d = random_vector(3 * mesh.vertices.size(), 32);
    std::vector<Vec3d> move(mesh.vertices.size());
    double predicted = 0;
    for (std::size_t v = 0; v < move.size(); ++v) {
        move[v] = {d[3 * v], d[3 * v + 1], d[3 * v + 2]};
        if (!opt.symmetry_planes.empty() && std::abs(mesh.vertices[v].y) < 1e-9) {
            move[v].y = 0;
        }
        predicted += dot(g.vertices[v], move[v]);
    }
    const auto moved = [&](double t) {
        TriMesh mm = mesh;
        for (std::size_t v = 0; v < move.size(); ++v) {
            mm.vertices[v] += move[v] * t;
        }
        return value(mm, c, j);
    };
    CHECK(predicted == doctest::Approx((moved(h) - moved(-h)) / (2 * h)).epsilon(1e-6));

    // The conditions, one at a time.
    const auto along = [&](const char* what, double grad, const auto& change) {
        INFO(std::string(what));
        Conditions plus = c, minus = c;
        change(plus, h);
        change(minus, -h);
        const double fd = (value(mesh, plus, j) - value(mesh, minus, j)) / (2 * h);
        CHECK(grad == doctest::Approx(fd).epsilon(1e-6).scale(1 + std::abs(fd)));
    };
    const Vec3d e[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int k = 0; k < 3; ++k) {
        const Vec3d ek = e[k];
        const bool off_plane = !opt.symmetry_planes.empty() && k == 1;
        if (!off_plane) {
            along("velocity", dot(g.velocity, ek), [&](Conditions& cc, double t) {
                cc.velocity += ek * t;
            });
        }
        if (opt.symmetry_planes.empty() || k == 1) {
            along("rotation", dot(g.rotation, ek), [&](Conditions& cc, double t) {
                cc.rotation += ek * t;
            });
        }
        along("reference point", dot(g.reference_point, ek), [&](Conditions& cc, double t) {
            cc.reference_point += ek * t;
        });
    }
    along("density", g.density, [](Conditions& cc, double t) { cc.density += t; });
    if (c.mach > 0) {
        along("mach", g.mach, [](Conditions& cc, double t) { cc.mach += t; });
    }

    // The field points.
    if (m > 0) {
        double pp = 0;
        Objective jm = j;
        for (std::size_t p = 0; p < m; ++p) {
            pp += dot(g.points[p], j.ct.field[p]);
        }
        const auto shifted = [&](double t) {
            for (std::size_t p = 0; p < m; ++p) {
                jm.ct.points[p] = j.ct.points[p] + j.ct.field[p] * t;
            }
            return value(mesh, c, jm);
        };
        CHECK(pp == doctest::Approx((shifted(h) - shifted(-h)) / (2 * h)).epsilon(1e-6));
    }
}

}  // namespace

TEST_CASE("gradients: a sphere") {
    SolverOptions opt;
    opt.wakes = false;
    Conditions c;
    c.velocity = {1, 0.2, -0.1};
    c.rotation = {0.1, -0.2, 0.3};
    c.reference_point = {0.1, 0.2, 0.3};
    check_gradient(shapes::sphere(1, 1), opt, c, 3);
}

TEST_CASE("gradients: a wing with wakes") {
    const TriMesh wing = shapes::naca_wing("2412", 1, 4, 8, 6);
    Conditions c;
    c.velocity = {1, 0.05, 0.1};
    c.rotation = {0.02, -0.03, 0.01};
    c.reference_point = {0.25, 0, 0};
    SUBCASE("incompressible, free wakes") { check_gradient(wing, {}, c, 2); }
    SUBCASE("Mach 0.5") {
        c.mach = 0.5;
        check_gradient(wing, {}, c, 2);
    }
    SUBCASE("a fixed wake direction") {
        SolverOptions opt;
        opt.wake_direction = Vec3d{1, 0, 0.05};
        check_gradient(wing, opt, c, 0);
    }
}

TEST_CASE("gradients: a thin plate") {
    Conditions c;
    c.velocity = {1, 0, 0.15};
    c.reference_point = {0.25, 0, 0};
    SUBCASE("incompressible") { check_gradient(shapes::plate(1, 2, 5, 4), {}, c, 2); }
    SUBCASE("Mach 0.4") {
        c.mach = 0.4;
        check_gradient(shapes::plate(1, 2, 5, 4), {}, c, 2);
    }
}

TEST_CASE("gradients: a half wing on a symmetry plane") {
    // The wing's faces at y >= 0: its root is open, on the plane.
    const TriMesh wing = shapes::naca_wing("2412", 1, 4, 8, 6);
    TriMesh half;
    half.vertices = wing.vertices;
    for (const auto& f : wing.faces) {
        if (std::ranges::all_of(f, [&](std::uint32_t v) { return wing.vertices[v].y >= 0; })) {
            half.faces.push_back(f);
        }
    }
    SolverOptions opt;
    opt.symmetry_planes = {Plane{{0, 0, 0}, {0, 1, 0}}};
    Conditions c;
    c.velocity = {1, 0, 0.1};
    c.rotation = {0, 0.05, 0};
    check_gradient(half, opt, c, 2);
}

TEST_CASE("gradients: induced drag") {
    const TriMesh wing = shapes::naca_wing("2412", 1, 4, 8, 6);
    Conditions c;
    c.velocity = {1, 0.05, 0.1};
    c.reference_point = {0.25, 0, 0};
    SUBCASE("free wakes") { check_gradient(wing, {}, c, 0, true); }
    SUBCASE("Mach 0.5") {
        c.mach = 0.5;
        check_gradient(wing, {}, c, 0, true);
    }
    SUBCASE("a fixed wake direction") {
        SolverOptions opt;
        opt.wake_direction = Vec3d{1, 0, 0.05};
        check_gradient(wing, opt, c, 0, true);
    }
    SUBCASE("a thin plate") {
        c.velocity = {1, 0, 0.15};
        check_gradient(shapes::plate(1, 2, 5, 4), {}, c, 0, true);
    }
    SUBCASE("a half wing") {
        TriMesh half;
        half.vertices = wing.vertices;
        for (const auto& f : wing.faces) {
            if (std::ranges::all_of(f, [&](std::uint32_t v) { return wing.vertices[v].y >= 0; })) {
                half.faces.push_back(f);
            }
        }
        SolverOptions opt;
        opt.symmetry_planes = {Plane{{0, 0, 0}, {0, 1, 0}}};
        c.velocity = {1, 0, 0.1};
        check_gradient(half, opt, c, 0, true);
    }
}

// Induced drag against lifting-line theory: a rectangular wing of aspect ratio 8 has a span
// efficiency of about 0.95. Midpoint collocation in the Trefftz plane converges to it at first
// order in the spanwise panels' size, from above: 1.021, 0.988 and 0.979 at 32, 64 and 96 of them
// (about 0.96 extrapolated). A half wing on its symmetry plane has half the whole's.
TEST_CASE("induced drag from the Trefftz plane") {
    SolverOptions opt;
    Conditions c;
    c.velocity = {std::cos(0.08), 0, std::sin(0.08)};
    double e[2];
    for (int k = 0; k < 2; ++k) {
        const TriMesh wing = shapes::naca_wing("0012", 1, 8, 32 * (k + 1), 32 * (k + 1));
        Solver s(wing, opt);
        const Result r = s.solve(c);
        const double cl = r.force.z * c.velocity.x - r.force.x * c.velocity.z;
        const double q = r.dynamic_pressure * 8;
        e[k] = (cl / q) * (cl / q) / (std::numbers::pi * 8 * r.induced_drag / q);
        MESSAGE("rectangular wing, AR 8: span efficiency ", e[k]);
        if (k == 0) {
            TriMesh half;
            half.vertices = wing.vertices;
            for (const auto& f : wing.faces) {
                if (std::ranges::all_of(f,
                                        [&](std::uint32_t v) { return wing.vertices[v].y >= 0; })) {
                    half.faces.push_back(f);
                }
            }
            SolverOptions ho = opt;
            ho.symmetry_planes = {Plane{{0, 0, 0}, {0, 1, 0}}};
            Solver hs(half, ho);
            CHECK(hs.solve(c).induced_drag == doctest::Approx(r.induced_drag / 2).epsilon(2e-3));
        }
    }
    CHECK(e[0] > e[1]);
    CHECK(e[1] > 0.95);
    CHECK(e[1] < 1.0);
    Solver none(shapes::sphere(1, 1), opt);
    CHECK(none.solve(c).induced_drag == 0);
}

TEST_CASE("gradients: results sharing a problem share an adjoint solve") {
    SolverOptions opt;
    opt.backend = Backend::Reference;
    opt.wake_direction = Vec3d{1, 0, 0};
    opt.tolerance = 1e-12;
    Solver solver(shapes::naca_wing("2412", 1, 4, 8, 6), opt);
    Conditions a, b;
    a.velocity = {1, 0, 0.1};
    b.velocity = {1.2, 0, -0.05};
    b.rotation = {0, 0.1, 0};
    const Conditions cs[2] = {a, b};
    const std::vector<Result> rs = solver.solve_all(cs);
    const Objective ja(rs[0], 1, 41), jb(rs[1], 0, 42);
    const Cotangents cts[2] = {ja.ct, jb.ct};
    const std::vector<Gradient> both = solver.gradient(rs, cts);
    for (int i = 0; i < 2; ++i) {
        const Gradient one = solver.gradient({&rs[i], 1}, {&cts[i], 1})[0];
        double err = norm(one.velocity - both[i].velocity), size = norm(one.velocity);
        for (std::size_t v = 0; v < one.vertices.size(); ++v) {
            err += norm(one.vertices[v] - both[i].vertices[v]);
            size += norm(one.vertices[v]);
        }
        CHECK(err <= 1e-9 * size);
    }
}

namespace {

// <A x, y> against <x, A^T y> for a backend's operators and its flow field. The field's terms
// are each a float kernel's, some of them near-singular (points near the panels), where float
// rounding leaves a few parts in a million: to field_eps.
// The adjoint operators against the operators by the dot-product test, and with field_eps above 0
// the flow field's transpose against the flow field.
void check_transposes(detail::Backend& be, std::size_t n, double eps, double field_eps = 2e-5) {
    const int k = 2;
    const std::vector<double> x = random_vector(n * k, 7), y = random_vector(n * k, 8);
    std::vector<double> ax(n * k), aty(n * k);
    // Relative to the size of the terms, as the float kernels' sums err.
    const auto close = [&](double a, double b, const std::vector<double>& u,
                           const std::vector<double>& v) {
        double scale = 0;
        for (std::size_t i = 0; i < u.size(); ++i) {
            scale += std::abs(u[i] * v[i]);
        }
        INFO(a, " against ", b, " of terms summing to ", scale);
        CHECK(std::abs(a - b) <= eps * scale);
    };
    be.apply(x.data(), ax.data(), k);
    be.apply_transposed(y.data(), aty.data(), k);
    close(dot(ax, y), dot(x, aty), ax, y);
    be.source(x.data(), ax.data(), k);
    be.source_transposed(y.data(), aty.data(), k);
    close(dot(ax, y), dot(x, aty), ax, y);
    if (field_eps <= 0) {
        return;
    }

    std::vector<Vec3d> pts, w;
    const std::vector<double> r = random_vector(6 * 300, 9);
    for (std::size_t p = 0; p < 300; ++p) {
        pts.push_back(Vec3d{r[6 * p], r[6 * p + 1], r[6 * p + 2]} * 2.0);
        w.push_back({r[6 * p + 3], r[6 * p + 4], r[6 * p + 5]});
    }
    // The flow field's, a column at a time: unit strengths on panels across the mesh.
    std::vector<double> zm(n, 0.0), zs(n, 0.0);
    be.velocity_transposed(pts.data(), pts.size(), w.data(), zm.data(), zs.data());
    for (std::size_t j = 0; j < n; j += std::max<std::size_t>(1, n / 24)) {
        for (const bool doublet : {true, false}) {
            std::vector<double> mu(n, 0.0), sigma(n, 0.0);
            (doublet ? mu : sigma)[j] = 1;
            std::vector<Vec3d> vel(pts.size());
            be.velocity(pts.data(), pts.size(), mu.data(), sigma.data(), {}, vel.data());
            double lhs = 0, scale = 0;
            for (std::size_t p = 0; p < pts.size(); ++p) {
                lhs += dot(w[p], vel[p]);
                scale += std::abs(dot(w[p], vel[p]));
            }
            INFO("panel ", j, doublet ? " doublet" : " source");
            CHECK(std::abs(lhs - (doublet ? zm : zs)[j]) <= field_eps * scale);
        }
    }
}

}  // namespace

namespace {

// The geometries the adjoint operators are checked on: a wing (Neumann rows near its trailing
// edge), a thin plate (sheets), a half wing on a symmetry plane (mirror images) and a long wing
// (strip clusters far from targets, with the treecode), with wakes.
template <class Check>
void transposes_cases(Check&& check) {
    struct Case {
        const char* what;
        TriMesh mesh;
        bool mirrored;
    };
    TriMesh wing = shapes::naca_wing("2412", 1, 4, 16, 12);
    TriMesh half;
    half.vertices = wing.vertices;
    for (const auto& f : wing.faces) {
        if (std::ranges::all_of(f, [&](std::uint32_t v) { return wing.vertices[v].y >= 0; })) {
            half.faces.push_back(f);
        }
    }
    std::vector<Case> cases;
    cases.push_back({"wing", wing, false});
    cases.push_back({"plate", shapes::plate(1, 2, 12, 10), false});
    cases.push_back({"half wing", half, true});
    cases.push_back({"long wing", shapes::naca_wing("0012", 1, 16, 6, 64), false});
    for (Case& c : cases) {
        repair(c.mesh);
        TriMesh mesh = c.mesh;
        std::size_t copies = 1;
        if (c.mirrored) {
            const Plane planes[1] = {{{0, 0, 0}, {0, 1, 0}}};
            detail::Mirrored m = detail::mirror(mesh, planes);
            mesh = std::move(m.all);
            copies = m.copies;
        }
        detail::WakeOptions wo;
        wo.direction = normalized(Vec3d{1, 0, 0.1});
        detail::Geometry geo = detail::build_geometry(mesh, true, wo);
        geo.copies = copies;
        for (const double theta : {0.0, 0.4}) {
            INFO(std::string(c.what), " theta ", theta);
            detail::BackendOptions bo;
            bo.tree_theta = theta;
            check(geo, bo);
        }
    }
}

}  // namespace

// The block preconditioner's transpose against it, by the dot-product test.
void check_preconditioner_transposed(detail::Backend& be, std::size_t n) {
    const detail::BlockOperator m = be.preconditioner(1.0);
    const detail::BlockOperator mt = be.preconditioner_transposed(1.0);
    REQUIRE(m);
    REQUIRE(mt);
    const std::vector<double> x = random_vector(2 * n, 12);
    const std::vector<double> y = random_vector(2 * n, 13);
    std::vector<double> mx(2 * n), mty(2 * n);
    m(x.data(), mx.data(), 2);
    mt(y.data(), mty.data(), 2);
    CHECK(dot(mx, y) == doctest::Approx(dot(x, mty)).epsilon(1e-5));
}

TEST_CASE("CPU adjoint operators are the transposes") {
    transposes_cases([](const detail::Geometry& geo, const detail::BackendOptions& bo) {
        const auto be = detail::make_cpu_backend(geo, bo);
        check_transposes(*be, geo.unknowns(), 2e-7);
        if (bo.tree_theta == 0.0) {
            check_preconditioner_transposed(*be, geo.unknowns());
        }
    });
}

#if defined(POTFLOW_HAVE_METAL)
TEST_CASE("Metal adjoint operators are the transposes") {
    transposes_cases([](const detail::Geometry& geo, const detail::BackendOptions& bo) {
        std::string why;
        const auto be = detail::make_metal_backend(geo, bo, &why);
        if (!be) {
            MESSAGE("no Metal device: ", why);
            return;
        }
        REQUIRE(be->has_adjoint_operators());
        check_transposes(*be, geo.unknowns(), 2e-7, 0.0);
        if (bo.tree_theta == 0.0) {
            check_preconditioner_transposed(*be, geo.unknowns());
        }
    });
}
#endif

#if defined(POTFLOW_HAVE_CUDA)
namespace {
// The CUDA backend, or null where there is no GPU or driver (kernels that fail to load fail).
std::unique_ptr<detail::Backend> cuda_backend(const detail::Geometry& geo,
                                              const detail::BackendOptions& bo) {
    std::string why;
    auto be = detail::make_cuda_backend(geo, bo, &why);
    if (!be) {
        CHECK_MESSAGE((why.starts_with("no ") || why.find("too old") != std::string::npos), why);
    }
    return be;
}
}  // namespace

TEST_CASE("CUDA adjoint operators are the transposes") {
    transposes_cases([](const detail::Geometry& geo, const detail::BackendOptions& bo) {
        const auto be = cuda_backend(geo, bo);
        if (!be) {
            return;
        }
        REQUIRE(be->has_adjoint_operators());
        check_transposes(*be, geo.unknowns(), 2e-7, 0.0);
        if (bo.tree_theta == 0.0) {
            check_preconditioner_transposed(*be, geo.unknowns());
        }
    });
}
#endif

namespace {

double relative(const std::vector<Vec3d>& x, const std::vector<Vec3d>& y) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        num += dot(x[i] - y[i], x[i] - y[i]);
        den += dot(x[i], x[i]);
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// A fast backend for a geometry, or null where there is none (no GPU).
using MakeBackend = std::function<std::unique_ptr<detail::Backend>(const detail::Geometry&,
                                                                   const detail::BackendOptions&)>;
std::unique_ptr<detail::Backend> cpu_backend(const detail::Geometry& geo,
                                             const detail::BackendOptions& bo) {
    return detail::make_cpu_backend(geo, bo);
}

// A backend's shape derivatives for seeds. Where it has the operators' terms alone, a CPU
// backend's flow field's join them, as in Solver::gradient.
detail::ShapeGradient shape_of(detail::Backend& be, const detail::Geometry& geo,
                               const detail::BackendOptions& bo,
                               const detail::AdjointSeeds& seeds) {
    detail::ShapeGradient out;
    out.panel.assign(3 * geo.body.count(), Vec3d{});
    out.strip.assign(2 * geo.wake.count(), Vec3d{});
    out.points.assign(seeds.m, Vec3d{});
    if (be.has_gradients()) {
        be.shape(seeds, out);
        return out;
    }
    detail::AdjointSeeds operators = seeds, field = seeds;
    operators.g = nullptr;
    operators.m = 0;
    be.shape(operators, out);
    field.lambda = nullptr;
    detail::make_cpu_backend(geo, bo)->shape(field, out);
    return out;
}

// Every term depends on differences of positions alone (the treecode's through its clusters'
// centres too): moving everything together changes none, so the derivatives add up to zero. Their
// sum relative to their sizes'.
double translation(const detail::ShapeGradient& g) {
    Vec3d sum{};
    double size = 0;
    for (const std::vector<Vec3d>* v : {&g.panel, &g.strip, &g.points}) {
        for (const Vec3d& x : *v) {
            sum += x;
            size += norm(x);
        }
    }
    return norm(sum) / size;
}

// A fast backend's shape derivatives against the reference backend's, for random seeds (no
// smoothness to hide a wrong pair): each part's difference relative to its size.
void compare_shapes(const detail::Geometry& geo, const detail::BackendOptions& bo, double tol,
                    const MakeBackend& make = cpu_backend) {
    const auto fast = make(geo, bo);
    if (!fast) {
        return;
    }
    const std::size_t n = geo.unknowns();
    std::vector<double> lambda = random_vector(n, 31), mu = random_vector(n, 32),
                        sigma = random_vector(n, 33);
    std::vector<Vec3d> g(n);
    const std::vector<double> gr = random_vector(3 * n, 34);
    for (std::size_t i = 0; i < n; ++i) {
        if (geo.is_sheet(i)) {
            sigma[i] = 0;
            g[i] = {gr[3 * i], gr[3 * i + 1], gr[3 * i + 2]};
        }
    }
    std::vector<Vec3d> points, w;
    const std::vector<double> pr = random_vector(6 * 40, 35);
    for (std::size_t p = 0; p < 40; ++p) {
        points.push_back(Vec3d{pr[6 * p], pr[6 * p + 1] * 3, pr[6 * p + 2]} * 1.5);
        w.push_back({pr[6 * p + 3], pr[6 * p + 4], pr[6 * p + 5]});
    }
    detail::AdjointSeeds seeds;
    seeds.lambda = lambda.data();
    seeds.g = g.data();
    seeds.mu = mu.data();
    seeds.sigma = sigma.data();
    seeds.points = points.data();
    seeds.points_g = w.data();
    seeds.m = points.size();
    const auto ref = detail::make_reference_backend(geo);
    const detail::ShapeGradient a = shape_of(*ref, geo, bo, seeds),
                                b = shape_of(*fast, geo, bo, seeds);
    INFO(fast->name());
    CHECK(relative(a.panel, b.panel) <= tol);
    CHECK(relative(a.strip, b.strip) <= tol);
    CHECK(relative(a.points, b.points) <= tol);
    CHECK(translation(a) <= 1e-12);
    CHECK(translation(b) <= 1e-6);
    // The wake direction's, across it.
    const Vec3d e = geo.wake.direction;
    const auto across = [&](const Vec3d& x) { return x - e * dot(e, x); };
    CHECK(norm(across(a.direction - b.direction)) <= tol * norm(across(a.direction)));
}

// Small cases, every pair exact and at the default settings.
void shape_cases(const MakeBackend& make) {
    TriMesh wing = shapes::naca_wing("2412", 1, 4, 16, 12);
    repair(wing);
    TriMesh half;
    half.vertices = wing.vertices;
    for (const auto& f : wing.faces) {
        if (std::ranges::all_of(f, [&](std::uint32_t v) { return wing.vertices[v].y >= 0; })) {
            half.faces.push_back(f);
        }
    }
    TriMesh plate = shapes::plate(1, 2, 12, 10);
    repair(plate);
    struct Case {
        const char* what;
        const TriMesh* mesh;
        bool mirrored;
    };
    for (const Case& c : {Case{"wing", &wing, false}, Case{"plate", &plate, false},
                          Case{"half wing", &half, true}}) {
        TriMesh mesh = *c.mesh;
        std::size_t copies = 1;
        if (c.mirrored) {
            const Plane planes[1] = {{{0, 0, 0}, {0, 1, 0}}};
            detail::Mirrored mr = detail::mirror(mesh, planes);
            mesh = std::move(mr.all);
            copies = mr.copies;
        }
        detail::WakeOptions wo;
        wo.direction = normalized(Vec3d{1, 0, 0.1});
        wo.attach = false;
        detail::Geometry geo = detail::build_geometry(mesh, true, wo);
        geo.copies = copies;
        INFO(std::string(c.what));
        // Every pair exact: to float accuracy.
        detail::BackendOptions exact;
        exact.far_field_ratio = 1e6;
        exact.tree_theta = 0.0;
        compare_shapes(geo, exact, 2e-4, make);
        // Point forms and the field's treecode: to their accuracy.
        detail::BackendOptions defaults;
        defaults.tree_theta = 0.4;
        compare_shapes(geo, defaults, 3e-3, make);
    }
}

// Through the treecode's clusters and strip clusters.
void tree_shape_cases(const MakeBackend& make) {
    // Long enough that each tip sees the other's panels and wake strips as clusters.
    for (const bool sheet : {false, true}) {
        TriMesh mesh =
            sheet ? shapes::plate(1, 10, 6, 60) : shapes::naca_wing("0012", 1, 10, 48, 8);
        repair(mesh);
        detail::WakeOptions wo;
        wo.direction = normalized(Vec3d{1, 0, 0.1});
        wo.attach = false;
        const detail::Geometry geo = detail::build_geometry(mesh, true, wo);
        INFO("sheet: ", sheet);
        detail::BackendOptions tree;
        tree.far_field_ratio = 1e6;
        tree.tree_theta = 0.25;
        compare_shapes(geo, tree, 2e-4, make);
    }
}

}  // namespace

TEST_CASE("CPU shape derivatives match the reference's") { shape_cases(cpu_backend); }
TEST_CASE("CPU shape derivatives through the treecode match the reference's") {
    tree_shape_cases(cpu_backend);
}

#if defined(POTFLOW_HAVE_METAL)
namespace {
std::unique_ptr<detail::Backend> metal_backend(const detail::Geometry& geo,
                                               const detail::BackendOptions& bo) {
    std::string why;
    auto be = detail::make_metal_backend(geo, bo, &why);
    if (!be) {
        MESSAGE("no Metal device: ", why);
    }
    return be;
}
}  // namespace

TEST_CASE("Metal shape derivatives match the reference's") { shape_cases(metal_backend); }
TEST_CASE("Metal shape derivatives through the treecode match the reference's") {
    tree_shape_cases(metal_backend);
}
#endif

#if defined(POTFLOW_HAVE_CUDA)
TEST_CASE("CUDA shape derivatives match the reference's") { shape_cases(cuda_backend); }
TEST_CASE("CUDA shape derivatives through the treecode match the reference's") {
    tree_shape_cases(cuda_backend);
}
#endif

namespace {

// Solver::gradient on the CPU backend against the reference backend's, for an objective of the
// kind optimization uses: force, moment, smoothly weighted Cp and velocity, and field points. (Of
// one with independent random weights on every face, the adjoint is rough, and the float solve's
// rounding grows in the shape derivatives as the mesh is refined.) The derivative with respect to
// the Mach number sums the vertices' along the stretch, where float rounding cancels less well:
// to mach_tol.
void compare_gradients(const TriMesh& mesh, SolverOptions opt, const Conditions& c, double tol,
                       double mach_tol = 2e-2) {
    opt.tolerance = 1e-10;
    opt.far_field = 1e6;
    opt.tree_theta = 0.0;
    std::vector<Gradient> g;
    for (const Backend b : {Backend::Reference, Backend::Cpu}) {
        opt.backend = b;
        Solver solver(mesh, opt);
        const Result r = solver.solve(c);
        REQUIRE(r.cp.size() == mesh.faces.size());
        Cotangents ct;
        for (const auto& f : mesh.faces) {
            const Vec3d x =
                (mesh.vertices[f[0]] + mesh.vertices[f[1]] + mesh.vertices[f[2]]) * (1.0 / 3);
            ct.cp.push_back(0.1 * std::cos(2 * x.x + x.y));
            ct.velocity.push_back(Vec3d{0.2, 0, 0.1} * std::sin(x.y));
            if (!r.cp_back.empty()) {
                ct.cp_back.push_back(0.1 * x.x);
            }
        }
        ct.force = {0.1, 0.02, 1};
        ct.moment = {0, 0.3, 0};
        ct.points = {{-0.5, 0, 0.3}, {1.5, 0.5, -0.3}, {0.5, 1, 0.5}, {2, 0, -0.3}};
        ct.field.assign(ct.points.size(), Vec3d{0, 0.1, 1});
        g.push_back(solver.gradient({&r, 1}, {&ct, 1})[0]);
    }
    CHECK(relative(g[0].vertices, g[1].vertices) <= tol);
    const auto close = [&](const char* what, const Vec3d& a, const Vec3d& b) {
        INFO(std::string(what), ": ", a.x, " ", a.y, " ", a.z, " against ", b.x, " ", b.y, " ",
             b.z);
        CHECK(norm(a - b) <= 2 * tol * norm(a));
    };
    close("velocity", g[0].velocity, g[1].velocity);
    close("rotation", g[0].rotation, g[1].rotation);
    close("reference point", g[0].reference_point, g[1].reference_point);
    CHECK(g[1].mach == doctest::Approx(g[0].mach).epsilon(mach_tol));
    CHECK(g[1].density == doctest::Approx(g[0].density).epsilon(tol));
}

}  // namespace

TEST_CASE("gradients on the CPU backend match the reference backend's") {
    Conditions c;
    c.velocity = {1, 0.05, 0.08};
    c.rotation = {0.02, 0.1, -0.03};
    c.reference_point = {0.25, 0, 0};
    c.mach = 0.3;
    SolverOptions opt;
    SUBCASE("a wing, free wakes") {
        compare_gradients(shapes::naca_wing("2412", 1, 4, 16, 12), opt, c, 5e-4);
    }
    SUBCASE("a wing, a fixed wake") {
        opt.wake_direction = Vec3d{1, 0, 0};
        compare_gradients(shapes::naca_wing("2412", 1, 4, 16, 12), opt, c, 5e-4);
    }
    SUBCASE("a half wing") {
        opt.symmetry_planes = {Plane{{0, 0, 0}, {0, 1, 0}}};
        c.velocity.y = 0;
        c.rotation = {0, 0.1, 0};
        TriMesh wing = shapes::naca_wing("2412", 1, 4, 16, 12);
        TriMesh half;
        half.vertices = wing.vertices;
        for (const auto& f : wing.faces) {
            if (std::ranges::all_of(f, [&](std::uint32_t v) { return wing.vertices[v].y >= 0; })) {
                half.faces.push_back(f);
            }
        }
        compare_gradients(half, opt, c, 5e-4);
    }
    SUBCASE("a thin plate") {
        c.velocity = {1, 0, 0.1};
        compare_gradients(shapes::plate(1, 2, 12, 10), opt, c, 5e-4);
    }
}

namespace {
// Lift's gradient through the treecode, on a wing and on a row of small wings far apart that see
// each other's panels and wake strips as clusters alone: a rigid move changes no force, so the
// vertices' derivatives add up to zero. Each cluster's centre is the middle of its panels' box and
// moves with them; holding it fixed leaves out what the expansion's last order does as it moves,
// which at theta 0.7 left sums of 2.2e-4 and 2.7e-4 of the derivatives' sizes, against 1e-6 to
// 4e-6 for float's rounding.
[[maybe_unused]] void tree_rigid(Backend backend) {
    TriMesh row;
    const TriMesh small = shapes::naca_wing("2412", 1, 1, 16, 6);
    for (int k = 0; k < 8; ++k) {
        const Vec3d at{1.5 * (k % 3), 4.0 * k, 0.8 * (k % 2)};
        const auto base = static_cast<std::uint32_t>(row.vertices.size());
        for (const Vec3d& v : small.vertices) {
            row.vertices.push_back(v + at);
        }
        for (const auto& f : small.faces) {
            row.faces.push_back({f[0] + base, f[1] + base, f[2] + base});
        }
    }
    for (const bool spread : {false, true}) {
        SolverOptions opt;
        opt.backend = backend;
        opt.tree_theta = 0.7;  // the treecode at any size, and its last order large
        Solver solver(spread ? row : shapes::naca_wing("2412", 1, 6, 32, 24), opt);
        Conditions c;
        c.velocity = {1, 0, 0.08};
        const Result r = solver.solve(c);
        Cotangents ct;
        ct.force = {0, 0, 1};
        const Gradient g = solver.gradient({&r, 1}, {&ct, 1})[0];
        Vec3d sum{};
        double size = 0;
        for (const Vec3d& x : g.vertices) {
            sum += x;
            size += norm(x);
        }
        INFO("spread: ", spread);
        CHECK(norm(sum) <= 2e-5 * size);
    }
}
}  // namespace

TEST_CASE("gradients through the treecode: a rigid move changes no force") {
    tree_rigid(Backend::Cpu);
#if defined(POTFLOW_HAVE_METAL)
    tree_rigid(Backend::Metal);
#endif
#if defined(POTFLOW_HAVE_CUDA)
    const TriMesh probe = shapes::naca_wing("2412", 1, 4, 16, 12);
    if (cuda_backend(detail::build_geometry(probe, true, {}), {})) {
        tree_rigid(Backend::Cuda);
    }
#endif
}

namespace {
// A GPU backend's gradients against the CPU backend's: a wing (the GPU's terms alone) and a thin
// plate (sheets: the flow field's terms the CPU's), with forces and the velocity at points.
[[maybe_unused]] void gpu_gradients(Backend gpu) {
    for (const bool sheet : {false, true}) {
        const TriMesh mesh =
            sheet ? shapes::plate(1, 2, 12, 10) : shapes::naca_wing("2412", 1, 4, 16, 12);
        Conditions c;
        c.velocity = {1, 0, 0.08};
        Cotangents ct;
        ct.force = {0, 0, 1};
        ct.moment = {0, 0.3, 0};
        ct.points = {{1.5, 0.3, 0.2}, {-0.5, 1, -0.3}};
        ct.field = {{0.2, 0, 1}, {1, 0.5, 0}};
        std::vector<Gradient> g;
        for (const Backend b : {Backend::Cpu, gpu}) {
            SolverOptions opt;
            opt.backend = b;
            Solver solver(mesh, opt);
            const Result r = solver.solve(c);
            g.push_back(solver.gradient({&r, 1}, {&ct, 1})[0]);
        }
        INFO("sheet: ", sheet);
        CHECK(relative(g[0].vertices, g[1].vertices) <= 1e-3);
        CHECK(norm(g[0].velocity - g[1].velocity) <= 1e-3 * norm(g[0].velocity));
    }
}

// Two fresh solvers on a GPU backend give the same solve, flow field and gradient, bit for bit: on
// dense and treecode problems, with wakes, thin sheets and mirror images, field points included.
[[maybe_unused]] void gpu_repeats(Backend backend) {
    struct Case {
        std::string name;
        TriMesh mesh;
        Vec3d velocity;
        std::vector<Plane> planes;
    };
    TriMesh ground = shapes::box(4, 1, 0.2, 16);  // above a ground plane: mirror images
    for (Vec3d& v : ground.vertices) {
        v.z += 0.3;
    }
    const std::vector<Case> cases = {
        {"dense wing", shapes::naca_wing("2412", 1, 4, 16, 12), {1, 0, 0.08}, {}},
        {"wing", shapes::naca_wing("2412", 1, 6, 32, 50), {1, 0, 0.08}, {}},
        {"dense plate", shapes::plate(1, 3, 24, 40), {1, 0, 0.08}, {}},
        {"plate", shapes::plate(1, 3, 60, 110), {1, 0, 0.08}, {}},
        {"box over the ground", ground, {1, 0, 0}, {Plane{{0, 0, 0}, {0, 0, 1}}}},
    };
    const std::vector<double> r = random_vector(6 * 500, 3);
    std::vector<Vec3d> points, weights;
    for (std::size_t p = 0; p < 500; ++p) {
        points.push_back({1.5 * r[6 * p], 2 * r[6 * p + 1], 0.5 * r[6 * p + 2] + 0.6});
        weights.push_back({r[6 * p + 3], r[6 * p + 4], r[6 * p + 5]});
    }
    const auto same = [](const auto& a, const auto& b) {
        if (a.size() != b.size()) {
            return false;
        }
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
    };
    for (const Case& k : cases) {
        INFO(k.name);
        SolverOptions opt;
        opt.backend = backend;
        opt.symmetry_planes = k.planes;
        Conditions c;
        c.velocity = k.velocity;
        Cotangents ct;
        ct.force = {0, 0, 1};
        ct.points = points;
        ct.field = weights;
        std::vector<Result> res;
        std::vector<std::vector<Vec3d>> field;
        std::vector<Gradient> g;
        for (int run = 0; run < 2; ++run) {
            Solver solver(k.mesh, opt);
            res.push_back(solver.solve(c));
            field.push_back(solver.velocity_at(points, res.back()));
            g.push_back(solver.gradient({&res.back(), 1}, {&ct, 1})[0]);
        }
        CHECK(same(res[0].cp, res[1].cp));
        CHECK(same(res[0].potential, res[1].potential));
        CHECK(same(field[0], field[1]));
        CHECK(same(g[0].vertices, g[1].vertices));
        CHECK(g[0].velocity.x == g[1].velocity.x);
        CHECK(g[0].velocity.z == g[1].velocity.z);
    }
}
}  // namespace

#if defined(POTFLOW_HAVE_METAL)
TEST_CASE("gradients on Metal match the CPU backend's") { gpu_gradients(Backend::Metal); }

TEST_CASE("Metal repeats solves, flow fields and gradients bit for bit") {
    gpu_repeats(Backend::Metal);
}
#endif
#if defined(POTFLOW_HAVE_CUDA)
TEST_CASE("gradients on CUDA match the CPU backend's") {
    const TriMesh probe = shapes::naca_wing("2412", 1, 4, 16, 12);
    if (cuda_backend(detail::build_geometry(probe, true, {}), {})) {
        gpu_gradients(Backend::Cuda);
    }
}

TEST_CASE("CUDA repeats solves, flow fields and gradients bit for bit") {
    const TriMesh probe = shapes::naca_wing("2412", 1, 4, 16, 12);
    if (cuda_backend(detail::build_geometry(probe, true, {}), {})) {
        gpu_repeats(Backend::Cuda);
    }
}
#endif

TEST_CASE("Solver::moved: a design step solves and differentiates as a new solver would, bit for "
          "bit, whatever designs came before") {
    // The given vertices twisted about the quarter chord, by `deg` at y = 2.
    const auto twisted = [](std::vector<Vec3d> v, double deg) {
        for (Vec3d& p : v) {
            const double t = deg * std::numbers::pi / 180 * p.y / 2, x = p.x - 0.25;
            p = {0.25 + x * std::cos(t) + p.z * std::sin(t), p.y,
                 p.z * std::cos(t) - x * std::sin(t)};
        }
        return v;
    };
    Conditions c;
    c.velocity = {1, 0, 0.07};
    Cotangents ct;
    ct.force = {0, 0, 1};
    ct.moment = {0, 0.2, 0};
    const auto same_bits = [](const std::vector<Vec3d>& a, const std::vector<Vec3d>& b) {
        return a.size() == b.size() &&
               std::equal(a.begin(), a.end(), b.begin(), [](const Vec3d& p, const Vec3d& q) {
                   return p.x == q.x && p.y == q.y && p.z == q.z;
               });
    };
    const auto same_force = [](const Result& a, const Result& b) {
        return a.iterations == b.iterations && a.force.x == b.force.x && a.force.y == b.force.y &&
               a.force.z == b.force.z && a.cp == b.cp;
    };
    const auto check = [&](const TriMesh& given, const SolverOptions& opt) {
        Solver s(given, opt);
        const Result r = s.solve(c);
        const Gradient g = s.gradient({&r, 1}, {&ct, 1}).front();
        REQUIRE(r.iterations > 0);
        REQUIRE(g.iterations > 0);
        CHECK_THROWS_AS((void)s.moved({given.vertices.data(), given.vertices.size() - 1}),
                        std::invalid_argument);

        // Not moved: the same solve and gradient.
        Solver same = s.moved(given.vertices);
        const Result r0 = same.solve(c);
        CHECK(same_force(r0, r));
        const Gradient g0 = same.gradient({&r0, 1}, {&ct, 1}).front();
        CHECK(g0.iterations == g.iterations);
        CHECK(same_bits(g0.vertices, g.vertices));
        CHECK(same.stats().repair.welded_vertices == s.stats().repair.welded_vertices);

        // Twisted: what a new solver for the twisted mesh makes.
        TriMesh t = given;
        t.vertices = twisted(given.vertices, 0.5);
        Solver fresh(t, opt);
        Solver step = s.moved(t.vertices);
        const Result rf = fresh.solve(c), rs = step.solve(c);
        CHECK(same_force(rs, rf));
        const Gradient gf = fresh.gradient({&rf, 1}, {&ct, 1}).front();
        const Gradient gs = step.gradient({&rs, 1}, {&ct, 1}).front();
        CHECK(gs.iterations == gf.iterations);
        REQUIRE(gs.vertices.size() == given.vertices.size());
        CHECK(same_bits(gs.vertices, gf.vertices));
        CHECK(gs.velocity.x == gf.velocity.x);
        CHECK(gs.velocity.z == gf.velocity.z);
        // Reached from another design, after other gradients: the same again.
        TriMesh u = given;
        u.vertices = twisted(given.vertices, -1.5);
        Solver other(u, opt);
        const Result ro = other.solve(c);
        (void)other.gradient({&ro, 1}, {&ct, 1});
        Solver via = other.moved(t.vertices);
        const Result rv = via.solve(c);
        CHECK(same_force(rv, rf));
        CHECK(same_bits(via.gradient({&rv, 1}, {&ct, 1}).front().vertices, gf.vertices));
    };
    SUBCASE("a wing whose vertices are each given twice, welded by the repair") {
        TriMesh given = shapes::naca_wing("2412", 1, 4, 16, 12);
        const std::size_t nv = given.vertices.size();
        given.vertices.insert(given.vertices.end(), given.vertices.begin(), given.vertices.end());
        for (std::size_t f = 0; f < given.faces.size(); f += 2) {
            for (auto& v : given.faces[f]) {
                v += static_cast<std::uint32_t>(nv);
            }
        }
        check(given, {});
    }
    SUBCASE("a half wing on a symmetry plane") {
        const TriMesh wing = shapes::naca_wing("2412", 1, 4, 16, 12);
        TriMesh half;
        half.vertices = wing.vertices;
        for (const auto& f : wing.faces) {
            if (std::ranges::all_of(f, [&](std::uint32_t v) { return wing.vertices[v].y >= 0; })) {
                half.faces.push_back(f);
            }
        }
        SolverOptions opt;
        opt.symmetry_planes = {Plane{{0, 0, 0}, {0, 1, 0}}};
        check(half, opt);
    }
}
