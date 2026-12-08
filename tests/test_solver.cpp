// End-to-end checks of the solver against exact potential-flow solutions.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <numbers>

#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

constexpr double kPi = std::numbers::pi;

// Carlson's symmetric elliptic integral R_D(x, y, z), by duplication.
double carlson_rd(double x, double y, double z) {
    double sum = 0, fac = 1;
    for (int i = 0; i < 40; ++i) {
        const double sx = std::sqrt(x), sy = std::sqrt(y), sz = std::sqrt(z);
        const double lam = sx * sy + sx * sz + sy * sz;
        sum += fac / (sz * (z + lam));
        fac *= 0.25;
        x = 0.25 * (x + lam), y = 0.25 * (y + lam), z = 0.25 * (z + lam);
    }
    return 3 * sum + fac * std::pow((x + y + 3 * z) / 5, -1.5);
}

// Exact surface Cp on the ellipsoid x^2/a^2 + y^2/b^2 + z^2/c^2 = 1 in a unit stream U (Lamb):
// the surface velocity is the tangential part of (ka Ux, kb Uy, kc Uz) with k = 2 / (2 - alpha0).
double ellipsoid_cp(double a, double b, double c, Vec3d p, Vec3d u) {
    const double ka = 2 / (2 - 2.0 / 3 * a * b * c * carlson_rd(b * b, c * c, a * a));
    const double kb = 2 / (2 - 2.0 / 3 * a * b * c * carlson_rd(c * c, a * a, b * b));
    const double kc = 2 / (2 - 2.0 / 3 * a * b * c * carlson_rd(a * a, b * b, c * c));
    const double s = 1 / std::sqrt(p.x * p.x / (a * a) + p.y * p.y / (b * b) + p.z * p.z / (c * c));
    p *= s;  // onto the surface
    const Vec3d n = normalized(Vec3d{p.x / (a * a), p.y / (b * b), p.z / (c * c)});
    const Vec3d w{ka * u.x, kb * u.y, kc * u.z};
    const Vec3d vt = w - n * dot(w, n);
    return 1 - dot(vt, vt) / dot(u, u);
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

TEST_CASE("near-field preconditioning: same lifting solution in far fewer iterations") {
    const TriMesh wing = shapes::naca_wing("2412", 1.0, 5.0, 20, 16);
    Conditions c;
    const double al = 5 * kPi / 180;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    SolverOptions plain = reference();
    plain.preconditioner_radius = 0;
    const Result a = Solver(wing, plain).solve(c);
    const Result b = Solver(wing, reference()).solve(c);
    MESSAGE("iterations: " << a.iterations << " unpreconditioned, " << b.iterations
                           << " preconditioned");
    CHECK(b.iterations <= 15);
    CHECK(b.iterations * 4 < a.iterations);
    CHECK(norm(a.force - b.force) < 1e-4 * norm(a.force));
}
