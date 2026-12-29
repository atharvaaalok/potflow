// End-to-end checks of the solver against exact potential-flow solutions.
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <vector>

#include "exact.hpp"
#include "potflow/mesh.hpp"
#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

constexpr double kPi = std::numbers::pi;

// Exact surface Cp on the ellipsoid x^2/a^2 + y^2/b^2 + z^2/c^2 = 1 in a stream u.
double ellipsoid_cp(double a, double b, double c, Vec3d p, Vec3d u) {
    const Vec3d v = exact::ellipsoid_velocity(a, b, c, p, u);
    return 1 - dot(v, v) / dot(u, u);
}

struct Errors {
    double rms = 0, max = 0;
};

Errors cp_errors(Solver& solver, const Result& r, double a, double b, double c, Vec3d u) {
    const TriMesh& m = solver.mesh();
    Errors e;
    for (std::size_t f = 0; f < m.num_faces(); ++f) {
        const Vec3d centroid =
            (m.vertices[m.faces[f][0]] + m.vertices[m.faces[f][1]] + m.vertices[m.faces[f][2]]) /
            3.0;
        const double err = std::abs(r.cp[f] - ellipsoid_cp(a, b, c, centroid, u));
        e.rms += err * err;
        e.max = std::max(e.max, err);
    }
    e.rms = std::sqrt(e.rms / static_cast<double>(m.num_faces()));
    return e;
}

SolverOptions reference() {
    SolverOptions o;
    o.backend = Backend::Reference;
    return o;
}

// Splits the quad that faces 2q and 2q + 1 make, if they share an edge, along its other diagonal.
void flip_diagonal(TriMesh& m, std::size_t q) {
    auto& f1 = m.faces[2 * q];
    auto& f2 = m.faces[2 * q + 1];
    // f1 = (u, v, o) with edge u -> v shared: f2 holds v -> u and its own vertex w.
    for (std::size_t k = 0; k < 3; ++k) {
        const std::uint32_t u = f1[k], v = f1[(k + 1) % 3], o = f1[(k + 2) % 3];
        for (std::size_t l = 0; l < 3; ++l) {
            if (f2[l] == v && f2[(l + 1) % 3] == u) {
                const std::uint32_t w = f2[(l + 2) % 3];
                f1 = {u, w, o};
                f2 = {w, v, o};
                return;
            }
        }
    }
}

// The same for every quad that faces down (-z).
TriMesh flip_lower_diagonals(TriMesh m) {
    const auto down = [&](const std::array<std::uint32_t, 3>& f) {
        const Vec3d a = m.vertices[f[0]], b = m.vertices[f[1]], c = m.vertices[f[2]];
        return cross(b - a, c - a).z < 0;
    };
    for (std::size_t q = 0; 2 * q + 1 < m.num_faces(); ++q) {
        if (down(m.faces[2 * q]) && down(m.faces[2 * q + 1])) {
            flip_diagonal(m, q);
        }
    }
    return m;
}

}  // namespace

TEST_CASE("sphere: Cp converges to 1 - 9/4 sin^2 and the drag vanishes") {
    double prev = 1;
    for (int level : {2, 3, 4}) {
        Solver s(shapes::sphere(1.0, level), reference());
        Conditions c;
        c.velocity = {1, 0, 0};
        const Result r = s.solve(c);
        const Errors e = cp_errors(s, r, 1, 1, 1, c.velocity);
        MESSAGE("sphere level " << level << ": " << s.stats().panels << " panels, Cp rms " << e.rms
                                << " max " << e.max << ", " << r.iterations << " iterations");
        CHECK(r.residual < 1e-6);
        CHECK(e.rms < prev);
        prev = e.rms;
        CHECK(std::abs(r.force.x) < 0.02 * r.dynamic_pressure * kPi);
        CHECK(s.stats().wake_strips == 0);
    }
    CHECK(prev < 0.02);
}

TEST_CASE("triaxial ellipsoid at incidence matches Lamb's exact solution") {
    const double a = 1.0, b = 0.5, c = 0.25;
    Solver s(shapes::ellipsoid(a, b, c, 4), reference());
    Conditions cond;
    cond.velocity = normalized(Vec3d{1, 0.3, 0.2});
    const Result r = s.solve(cond);
    const Errors e = cp_errors(s, r, a, b, c, cond.velocity);
    MESSAGE("ellipsoid: Cp rms " << e.rms << " max " << e.max << ", " << r.iterations
                                 << " iterations");
    CHECK(e.rms < 0.03);
}

TEST_CASE("many conditions come from unit solves and match solving each alone") {
    Solver s(shapes::ellipsoid(1.0, 0.6, 0.4, 3), reference());
    std::vector<Conditions> many(8);
    for (std::size_t i = 0; i < many.size(); ++i) {
        const double t = 0.3 * static_cast<double>(i);
        many[i].velocity = {10 * std::cos(t), 10 * std::sin(t), 2.0 - 0.5 * static_cast<double>(i)};
        many[i].rotation = {0.1 * static_cast<double>(i), -0.2, 0.05};
        many[i].reference_point = {0.2, 0.1, -0.3};
    }
    const std::vector<Result> together = s.solve_all(many);
    for (std::size_t i : {0u, 5u, 7u}) {
        const Result alone = s.solve(many[i]);
        CHECK(together[i].force.x == doctest::Approx(alone.force.x).epsilon(1e-5).scale(1));
        CHECK(together[i].moment.z == doctest::Approx(alone.moment.z).epsilon(1e-5).scale(1));
        for (std::size_t f = 0; f < alone.cp.size(); f += 97) {
            CHECK(together[i].cp[f] == doctest::Approx(alone.cp[f]).epsilon(1e-5).scale(1));
        }
    }
}

TEST_CASE("velocity in the flow matches the exact sphere solution") {
    Solver s(shapes::sphere(1.0, 4), reference());
    Conditions c;
    c.velocity = {2, 0, 0};
    const Result r = s.solve(c);
    const std::vector<Vec3d> pts = {
        {0, 1.5, 0}, {1.2, 0.9, -0.4}, {-2.0, 0.3, 0.1}, {0.1, 0.2, -0.3}};
    const std::vector<Vec3d> v = s.velocity_at(pts, r);
    for (std::size_t i = 0; i < 3; ++i) {
        // Perturbation potential U a^3 x / (2 r^3), here with U = 2 and a = 1.
        const Vec3d p = pts[i];
        const double rr = norm(p);
        const Vec3d grad = Vec3d{1, 0, 0} / std::pow(rr, 3) - p * (3 * p.x / std::pow(rr, 5));
        CHECK(norm(v[i] - (c.velocity + grad)) < 0.005 * norm(c.velocity));
    }
    // Inside, the formulation holds the perturbation potential at zero: the onset flow remains.
    CHECK(norm(v[3] - c.velocity) < 0.005 * norm(c.velocity));
}

TEST_CASE("NACA 0012 wing: sheds a wake from its trailing edge and lifts") {
    // Chord 1, span 6: aspect ratio 6.
    Solver s(shapes::naca_wing("0012", 1.0, 6.0, 24, 24), reference());
    double cl[2];
    int idx = 0;
    for (double alpha_deg : {4.0, 8.0}) {
        const double al = alpha_deg * kPi / 180;
        Conditions c;
        c.velocity = {std::cos(al), 0, std::sin(al)};
        const Result r = s.solve(c);
        const double lift = -r.force.x * std::sin(al) + r.force.z * std::cos(al);
        cl[idx++] = lift / (r.dynamic_pressure * 6.0);
        MESSAGE("alpha " << alpha_deg << ": CL " << cl[idx - 1] << ", " << r.iterations
                         << " iterations, " << s.stats().trailing_edges << " trailing edges");
    }
    CHECK(s.stats().trailing_edges == 24);
    // Lifting-surface theory for a flat rectangular AR 6 wing gives about 4.2 per radian; 12%
    // thickness adds a few percent and pressure integration on this mesh loses a few.
    const double slope = (cl[1] - cl[0]) / (4 * kPi / 180);
    MESSAGE("lift slope " << slope << " per radian");
    CHECK(slope > 3.9);
    CHECK(slope < 4.6);
    CHECK(cl[0] / cl[1] == doctest::Approx(0.5).epsilon(0.02));  // linear in alpha
}

TEST_CASE("swept wing with long panels: every span station sheds a wake") {
    // 30 degrees of sweep and panels 0.75 chord long: the panels at a swept trailing edge reach
    // downstream of its midpoint along the flow, though they lie upstream of it across the edge.
    TriMesh m = shapes::naca_wing("0012", 1.0, 6.0, 64, 8);
    for (Vec3d& v : m.vertices) {
        v.x += std::tan(kPi / 6) * std::abs(v.y);
    }
    Solver s(m, reference());
    const double al = 4 * kPi / 180;
    Conditions c;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    const Result r = s.solve(c);
    CHECK(s.stats().trailing_edges == 8);
    const double cl = (r.force.z * std::cos(al) - r.force.x * std::sin(al)) / (r.dynamic_pressure * 6);
    MESSAGE("CL " << cl);
    CHECK(cl > 0.2);  // without its wake the wing would lift nothing
}

TEST_CASE("a wing's lift does not depend on how its quads are split near the trailing edge") {
    // The generator splits both surfaces' quads along the same diagonal, so near the trailing
    // edge, where the wing is thinner than its panels, each upper panel lies over a lower one.
    // Split the other way, every upper panel's centroid lies over a lower diagonal: with Dirichlet
    // rows there the lift fell 8.2% (16% with half the spanwise panels).
    const TriMesh alike = shapes::naca_wing("2412", 1.0, 6.0, 80, 60);
    const TriMesh crossed = flip_lower_diagonals(alike);
    REQUIRE(crossed.faces != alike.faces);
    const double al = 4 * kPi / 180;
    Conditions c;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    SolverOptions o;
    o.backend = Backend::Cpu;
    o.tree_theta = 0;
    auto lift = [&](const TriMesh& m) {
        const Result r = Solver(m, o).solve(c);
        return (r.force.z * std::cos(al) - r.force.x * std::sin(al)) / (r.dynamic_pressure * 6);
    };
    const double a = lift(alike), b = lift(crossed);
    MESSAGE("CL " << a << " alike, " << b << " crossed");
    CHECK(std::abs(b / a - 1) < 0.015);
}

TEST_CASE("a thin wing's lift does not depend on where its nodes happen to lie") {
    // A 4% thick wing whose nodes slide along its surfaces at random, each quad split along either
    // diagonal. Behind mid-chord its panels are far larger than it is thick, and rows that see the
    // jump between its surfaces alone are nearly singular: with those a third of these meshes gave
    // lifts from -0.61 to 0.46, for 0.38, converged and without a sign of trouble.
    const std::size_t chordwise = 36, spanwise = 18;
    const TriMesh regular = shapes::naca_wing("0004", 1.0, 6.0, chordwise, spanwise);
    const auto half_thickness = [](double x) {
        return 5 * 0.04 *
               (0.2969 * std::sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x * x * x -
                0.1036 * x * x * x * x);
    };
    // The shortest edge at each node.
    std::vector<double> room(regular.vertices.size(), 1e9);
    for (const auto& f : regular.faces) {
        for (std::size_t k = 0; k < 3; ++k) {
            const std::uint32_t a = f[k], b = f[(k + 1) % 3];
            const double l = norm(regular.vertices[a] - regular.vertices[b]);
            room[a] = std::min(room[a], l), room[b] = std::min(room[b], l);
        }
    }
    const double al = 5 * kPi / 180;
    Conditions c;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    SolverOptions o;
    o.backend = Backend::Cpu;
    o.tree_theta = 0;
    const auto lift = [&](const TriMesh& m) {
        const Result r = Solver(m, o).solve(c);
        CHECK(r.converged);
        return (r.force.z * std::cos(al) - r.force.x * std::sin(al)) / (r.dynamic_pressure * 6);
    };
    const double expected = lift(regular);
    for (unsigned seed = 0; seed < 12; ++seed) {
        CAPTURE(seed);
        std::mt19937 rng(seed);
        const auto uniform = [&] { return static_cast<double>(rng()) / 4294967296.0; };
        TriMesh m = regular;
        for (std::size_t v = 0; v < m.vertices.size(); ++v) {
            Vec3d& p = m.vertices[v];
            const double dx = (uniform() - 0.5) * 0.9 * room[v],
                         dy = (uniform() - 0.5) * 0.9 * room[v];
            if (p.x > 0.3 && p.x < 0.999 && std::abs(p.y) < 2.9 && p.z != 0) {
                p.x = std::min(p.x + dx, 0.9995);
                p.y += dy;
                p.z = std::copysign(half_thickness(p.x), p.z);
            }
        }
        for (std::size_t q = 0; 2 * q + 1 < m.num_faces(); ++q) {
            if (uniform() < 0.5) {
                flip_diagonal(m, q);
            }
        }
        CHECK(lift(m) == doctest::Approx(expected).epsilon(0.03));
    }
}

TEST_CASE("panels stretched along the trailing edge cost neither iterations nor accuracy") {
    // At the edge they are 500 times as long as their chord. Rows that averaged the potential over
    // the panels a span station away took 39 iterations and lost float's precision: on the finer
    // wing the lift was anywhere from -0.87 to 5.2.
    const double al = 4 * kPi / 180;
    Conditions c;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    SolverOptions o;
    o.backend = Backend::Cpu;
    double cl[2];
    int idx = 0;
    for (const int chordwise : {120, 160}) {
        const Result r = Solver(shapes::naca_wing("2412", 1.0, 6.0, chordwise, 30), o).solve(c);
        cl[idx++] =
            (r.force.z * std::cos(al) - r.force.x * std::sin(al)) / (r.dynamic_pressure * 6);
        MESSAGE("CL " << cl[idx - 1] << ", " << r.iterations << " iterations");
        CHECK(r.iterations <= 20);
    }
    CHECK(cl[1] == doctest::Approx(cl[0]).epsilon(0.005));
}

TEST_CASE("near-field preconditioning: same lifting solution in far fewer iterations") {
    const TriMesh wing = shapes::naca_wing("2412", 1.0, 5.0, 20, 16);
    Conditions c;
    const double al = 5 * kPi / 180;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    // Tighter than the default tolerance: a thin trailing edge's panels leave the forces 3e-4
    // apart at 1e-6, wherever each solve stopped, and 7e-7 at 1e-8.
    SolverOptions tight = reference();
    tight.tolerance = 1e-8;
    SolverOptions plain = tight;
    plain.preconditioner_radius = 0;
    const Result a = Solver(wing, plain).solve(c);
    const Result b = Solver(wing, tight).solve(c);
    MESSAGE("iterations: " << a.iterations << " unpreconditioned, " << b.iterations
                           << " preconditioned");
    CHECK(b.iterations <= 15);
    CHECK(b.iterations * 4 < a.iterations);
    CHECK(norm(a.force - b.force) < 1e-5 * norm(a.force));
}

TEST_CASE("a solve that runs out of iterations says so") {
    const TriMesh wing = shapes::naca_wing("0012", 1.0, 6.0, 12, 6);
    SolverOptions o = reference();
    Conditions c;
    c.velocity = {1, 0, 0.1};
    CHECK(Solver(wing, o).solve(c).converged);
    o.max_iterations = 2;
    Solver s(wing, o);
    const std::vector<Conditions> conditions(5, c);  // more than the three unit solves they share
    const Result r = s.solve(c);
    CHECK(!r.converged);
    CHECK(r.iterations == 2);
    CHECK(r.residual > o.tolerance);
    for (const Result& q : s.solve_all(conditions)) {
        CHECK(!q.converged);
    }
    Cotangents lift;
    lift.force = {0, 0, 1};
    CHECK(!s.gradient({&r, 1}, {&lift, 1})[0].converged);
}

TEST_CASE("a mesher's wing: Neumann rows at its thin trailing edge keep the preconditioner sound") {
    // Its trailing edge's panels, a mesher's triangles on either surface, nearly cancel in each
    // other's normal-velocity rows: at radius 1 (the GPUs' and CPUs' when their blocks would not
    // fit), ILU(0) found pivots near zero and GMRES took 56 iterations (76 unrounded); 192 on a
    // finer mesh, none on an aircraft. The reference backend's is the ILU, the CPU's the blocks.
    const TriMesh wing = read_mesh(POTFLOW_TEST_DATA "/gmsh_wing_2412.obj");
    Conditions c;
    const double al = 4 * kPi / 180;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    for (const Backend be : {Backend::Reference, Backend::Cpu}) {
        CAPTURE(static_cast<int>(be));
        SolverOptions o;
        o.backend = be;
        o.preconditioner_radius = 1;
        const Result near = Solver(wing, o).solve(c);
        o.preconditioner_radius = 2;
        const Result wide = Solver(wing, o).solve(c);
        MESSAGE("iterations: " << near.iterations << " at radius 1, " << wide.iterations
                               << " at radius 2");
        CHECK(near.iterations < 25);
        CHECK(norm(near.force - wide.force) < 1e-4 * norm(wide.force));
    }
}
