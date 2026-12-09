// Subsonic compressibility (Conditions::mach): the Prandtl-Glauert transformation in 3D, against
// exact linearized solutions and similarity rules.
#include <doctest/doctest.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "exact.hpp"
#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

constexpr double kPi = std::numbers::pi;

SolverOptions with(Backend b, std::optional<Vec3d> wake_direction = std::nullopt) {
    SolverOptions o;
    o.backend = b;
    o.wake_direction = wake_direction;
    return o;
}

// Isentropic pressure coefficient for air at freestream Mach m where the speed is sqrt(q2) times
// the freestream's (Bernoulli's at m = 0).
double isentropic_cp(double q2, double m) {
    return m == 0 ? 1 - q2 : (std::pow(1 + 0.2 * m * m * (1 - q2), 3.5) - 1) / (0.7 * m * m);
}

// Exact linearized Cp on the ellipsoid x^2/a^2 + y^2/b^2 + z^2/c^2 = 1 in a stream u at Mach m
// about the x axis: Lamb's incompressible flow about the ellipsoid stretched by 1/beta along x in
// the stream (ux, beta uy, beta uz), its perturbation velocity divided by beta^2 along x and beta
// across, and the isentropic relation for the tangential velocity.
double linearized_cp(double a, double b, double c, Vec3d p, Vec3d u, double m) {
    const double be = std::sqrt(1 - m * m);
    p *= 1 / std::sqrt(p.x * p.x / (a * a) + p.y * p.y / (b * b) + p.z * p.z / (c * c));
    const Vec3d us{u.x, be * u.y, be * u.z};
    const Vec3d d = exact::ellipsoid_velocity(a / be, b, c, {p.x / be, p.y, p.z}, us) - us;
    const Vec3d n = normalized(Vec3d{p.x / (a * a), p.y / (b * b), p.z / (c * c)});
    Vec3d v = u + Vec3d{d.x / (be * be), d.y / be, d.z / be};
    v -= n * dot(v, n);
    return isentropic_cp(dot(v, v) / dot(u, u), m);
}

// RMS Cp error against the linearized solution, and how far compressibility moves that solution.
struct Errors {
    double error, shift;
};

Errors ellipsoid_errors(Solver& s, const Result& r, double a, double b, double c, Vec3d u,
                        double m) {
    const TriMesh& mesh = s.mesh();
    double err = 0, shift = 0;
    for (std::size_t f = 0; f < mesh.num_faces(); ++f) {
        const auto& t = mesh.faces[f];
        const Vec3d p = (mesh.vertices[t[0]] + mesh.vertices[t[1]] + mesh.vertices[t[2]]) / 3.0;
        const double exact = linearized_cp(a, b, c, p, u, m);
        const Vec3d v0 = exact::ellipsoid_velocity(a, b, c, p, u);
        err += (r.cp[f] - exact) * (r.cp[f] - exact);
        shift += (exact - (1 - dot(v0, v0) / dot(u, u))) * (exact - (1 - dot(v0, v0) / dot(u, u)));
    }
    const auto nf = static_cast<double>(mesh.num_faces());
    return {std::sqrt(err / nf), std::sqrt(shift / nf)};
}

// Lift coefficient over area s at alpha degrees: from the pressures, and from the Kutta-Joukowski
// theorem with the circulation along the trailing edge x = te: a plate's potential there, or a
// closed wing's upper surface's less its lower's.
struct Lift {
    double pressure = 0, kutta_joukowski = 0, supersonic = 0;
};

Lift lift(Solver& s, double alpha_deg, double m, double s_ref, double te = 0) {
    const double al = alpha_deg * kPi / 180;
    Conditions c;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    c.mach = m;
    const Result r = s.solve(c);
    Lift out;
    out.pressure =
        (r.force.z * std::cos(al) - r.force.x * std::sin(al)) / (r.dynamic_pressure * s_ref);
    out.supersonic = r.supersonic_fraction;
    const TriMesh& mesh = s.mesh();
    for (std::size_t f = 0; f < mesh.num_faces() && te > 0; ++f) {
        for (int k = 0; k < 3; ++k) {
            const Vec3d a = mesh.vertices[mesh.faces[f][k]];
            const Vec3d b = mesh.vertices[mesh.faces[f][(k + 1) % 3]];
            if (std::abs(a.x - te) < 1e-12 && std::abs(b.x - te) < 1e-12) {
                const Vec3d third = mesh.vertices[mesh.faces[f][(k + 2) % 3]];
                const double up = cross(b - a, third - a).z > 0 ? 1 : -1;
                out.kutta_joukowski += 2 * up * r.potential[f] * std::abs(b.y - a.y) / s_ref;
            }
        }
    }
    return out;
}

// Helmbold's lift slope of a thin wing of aspect ratio ar at Mach m.
double helmbold(double ar, double m) {
    return 2 * kPi * ar / (2 + std::sqrt(ar * ar * (1 - m * m) + 4));
}

}  // namespace

TEST_CASE("compressible flow about ellipsoids matches the exact linearized solution") {
    struct Case {
        double a, b, c, mach;
        int level;
        Vec3d u;
    };
    const Vec3d oblique = normalized(Vec3d{1, 0.3, 0.2});
    for (const Case& k : {Case{1, 1, 1, 0.5, 3, {1, 0, 0}}, Case{1, 1, 1, 0.7, 3, {1, 0, 0}},
                          Case{1, 0.5, 0.25, 0.6, 4, oblique}}) {
        // The axis is the wake direction: x, also for the oblique stream.
        Solver s(k.a == k.b ? shapes::sphere(k.a, k.level)
                            : shapes::ellipsoid(k.a, k.b, k.c, k.level),
                 with(Backend::Reference, Vec3d{1, 0, 0}));
        Conditions c;
        c.velocity = k.u * 3.0;
        c.mach = k.mach;
        const Result r = s.solve(c);
        const Errors e = ellipsoid_errors(s, r, k.a, k.b, k.c, c.velocity, k.mach);
        Conditions c0 = c;
        c0.mach = 0;
        const Result r0 = s.solve(c0);
        const Errors e0 = ellipsoid_errors(s, r0, k.a, k.b, k.c, c.velocity, 0);
        MESSAGE("ellipsoid " << k.a << " " << k.b << " " << k.c << " at Mach " << k.mach
                             << ": Cp rms error " << e.error << " (incompressible " << e0.error
                             << "); compressibility moves Cp by " << e.shift
                             << " rms; supersonic on " << 100 * r.supersonic_fraction
                             << "% of the area");
        // As accurate as incompressible flow on the same panels, against a much larger change.
        CHECK(e.error < 1.15 * e0.error);
        CHECK(e.shift > 10 * e.error);
        CHECK(std::abs(r.force.x) < 1e-3 * r.dynamic_pressure);  // no drag
        // By linear theory a sphere's flow turns sonic at about Mach 0.6; the ellipsoid's later.
        CHECK((r.supersonic_fraction > 0) == (k.a == k.b && k.mach > 0.6));
        CHECK(r0.supersonic_fraction == 0);
    }
}

TEST_CASE("compressible flow: the stretched problem maps back to the field and the potential") {
    // Built by hand: incompressible flow about the sphere stretched by 1/beta along the axis (x,
    // the wake direction), in the stream with its components across x times beta.
    const double m = 0.6, be = std::sqrt(1 - m * m);
    const TriMesh sphere = shapes::sphere(1.0, 3);
    TriMesh stretched = sphere;
    for (Vec3d& v : stretched.vertices) {
        v.x /= be;
    }
    Solver s(sphere, with(Backend::Reference, Vec3d{1, 0, 0}));
    Solver hand(stretched, with(Backend::Reference));
    Conditions c;
    c.velocity = {2, 0.5, -0.4};
    c.mach = m;
    Conditions ch;
    ch.velocity = {2, 0.5 * be, -0.4 * be};
    const Result r = s.solve(c), rh = hand.solve(ch);
    for (std::size_t f = 0; f < r.potential.size(); f += 37) {
        CHECK(r.potential[f] * be == doctest::Approx(rh.potential[f]).epsilon(1e-5).scale(1));
    }
    const std::vector<Vec3d> pts = {
        {0, 1.5, 0}, {1.4, 0.9, -0.4}, {-2.0, 0.3, 0.1}, {0.1, 0.2, -0.3}};
    std::vector<Vec3d> spts;
    for (const Vec3d& p : pts) {
        spts.push_back({p.x / be, p.y, p.z});
    }
    const std::vector<Vec3d> v = s.velocity_at(pts, r), vh = hand.velocity_at(spts, rh);
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const Vec3d d = vh[i] - ch.velocity;  // the hand-built flow's perturbation velocity
        const Vec3d expect = c.velocity + Vec3d{d.x / (be * be), d.y / be, d.z / be};
        CHECK(norm(v[i] - expect) < 1e-5 * norm(c.velocity));
    }
    CHECK(norm(v[3] - c.velocity) < 1e-3 * norm(c.velocity));  // inside: the onset flow alone
}

TEST_CASE("flat plate: compressible circulation follows Goethert's similarity rule") {
    // At Mach m a plate of aspect ratio A lifts as one of aspect ratio beta A (chord 1/beta) does
    // in incompressible flow, divided by beta.
    const double m = 0.6, be = std::sqrt(1 - m * m);
    Solver s(shapes::plate(1.0, 6.0, 12, 36), with(Backend::Reference));
    Solver equivalent(shapes::plate(1.0 / be, 6.0, 12, 36), with(Backend::Reference));
    const Lift l = lift(s, 2.0, m, 6.0, 1.0);
    const Lift l0 = lift(equivalent, 2.0, 0.0, 6.0 / be, 1.0 / be);
    MESSAGE("plate at Mach " << m << ": CL " << l.kutta_joukowski
                             << " by Kutta-Joukowski, Goethert " << l0.kutta_joukowski / be
                             << "; from pressures " << l.pressure << " (supersonic on "
                             << 100 * l.supersonic << "% of the area, at the leading edge)");
    CHECK(l.kutta_joukowski == doctest::Approx(l0.kutta_joukowski / be).epsilon(1e-3));
    // The pressures lose lift only where the flow turns supersonic, at the leading edge.
    CHECK(l.supersonic > 0);
    CHECK(l.supersonic < 0.01);
    CHECK(l.pressure < l.kutta_joukowski);
    CHECK(l.pressure > 0.95 * l.kutta_joukowski);
}

TEST_CASE("cambered wing: the compressible potential is Goethert's") {
    // About the x axis, the wing at Mach m is in incompressible flow the wing stretched by 1/beta
    // along x in the onset (ux, uy, beta uz), with its potential divided by beta: the wing scaled
    // by (1, beta, beta), a beta-sized copy of that, in the same onset, has beta times the
    // potential.
    const double m = 0.6, be = std::sqrt(1 - m * m), al = 4 * kPi / 180;
    const TriMesh wing = shapes::naca_wing("2412", 1.0, 4.0, 12, 8);
    TriMesh scaled = wing;
    for (Vec3d& v : scaled.vertices) {
        v = {v.x, be * v.y, be * v.z};
    }
    SolverOptions o = with(Backend::Reference, Vec3d{1, 0, 0});
    o.tolerance = 1e-10;
    Solver s(wing, o);
    Solver equivalent(scaled, o);
    Conditions c;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    c.mach = m;
    Conditions ce;
    ce.velocity = {std::cos(al), 0, be * std::sin(al)};
    const Result r = s.solve(c), re = equivalent.solve(ce);
    REQUIRE(r.potential.size() == re.potential.size());
    double worst = 0, scale = 0;
    for (std::size_t i = 0; i < r.potential.size(); ++i) {
        worst = std::max(worst, std::abs(r.potential[i] - re.potential[i] / (be * be)));
        scale = std::max(scale, std::abs(r.potential[i]));
    }
    CHECK(worst < 1e-8 * scale);
}

TEST_CASE("thin wing: compressible lift slope follows Helmbold's equation") {
    // By the circulation: the pressures lose some lift where the leading edge's suction peak turns
    // supersonic, more the finer the panels resolve it, where linear theory fails anyway.
    // Helmbold's equation is itself approximate: it puts this wing's incompressible lift slope 5%
    // above the panels', and its Mach 0.7 ratio 1% above Goethert's rule with the panels' (1.224 at
    // 48 x 48).
    Solver s(shapes::naca_wing("0004", 1.0, 6.0, 24, 24), with(Backend::Reference));
    const double da = 1.0;
    const auto slope = [&](double m) {
        return (lift(s, da, m, 6.0, 1.0).kutta_joukowski -
                lift(s, 0.0, m, 6.0, 1.0).kutta_joukowski) /
               (da * kPi / 180);
    };
    const double s0 = slope(0);
    for (double m : {0.5, 0.7}) {
        const double ratio = slope(m) / s0, expect = helmbold(6, m) / helmbold(6, 0);
        MESSAGE("NACA 0004 wing at Mach " << m << ": lift slope " << ratio
                                          << " times incompressible; Helmbold " << expect);
        CHECK(std::abs(ratio / expect - 1) < 0.025);
    }
}

TEST_CASE("conditions at several Mach numbers: shared unit solves match solving each alone") {
    Solver s(shapes::ellipsoid(1.0, 0.6, 0.4, 3), with(Backend::Reference, Vec3d{1, 0, 0}));
    std::vector<Conditions> many(11);
    for (std::size_t i = 0; i < many.size(); ++i) {
        const double t = 0.3 * static_cast<double>(i);
        many[i].velocity = {10 * std::cos(t), 10 * std::sin(t), 2.0 - 0.5 * static_cast<double>(i)};
        many[i].rotation = {0.1 * static_cast<double>(i), -0.2, 0.05};
        many[i].reference_point = {0.2, 0.1, -0.3};
        many[i].mach = i == 3 || i == 6 ? 0.0 : (i == 9 ? 0.3 : 0.5);  // eight at Mach 0.5
    }
    const std::vector<Result> together = s.solve_all(many);
    for (std::size_t i : {0u, 3u, 7u, 9u, 10u}) {
        const Result alone = s.solve(many[i]);
        CHECK(together[i].force.x == doctest::Approx(alone.force.x).epsilon(1e-5).scale(1));
        CHECK(together[i].moment.z == doctest::Approx(alone.moment.z).epsilon(1e-5).scale(1));
        CHECK(together[i].supersonic_fraction ==
              doctest::Approx(alone.supersonic_fraction).epsilon(1e-5));
        for (std::size_t f = 0; f < alone.cp.size(); f += 97) {
            CHECK(together[i].cp[f] == doctest::Approx(alone.cp[f]).epsilon(1e-5).scale(1));
        }
    }
}

TEST_CASE("Mach numbers outside [0, 1) are refused") {
    Solver s(shapes::sphere(1.0, 1), with(Backend::Reference));
    for (double m : {1.0, 1.5, -0.1, std::numeric_limits<double>::quiet_NaN()}) {
        Conditions c;
        c.mach = m;
        CHECK_THROWS_AS(s.solve(c), std::invalid_argument);
    }
}
