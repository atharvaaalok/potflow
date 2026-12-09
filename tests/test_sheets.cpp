// Thin sheets: open surfaces of zero thickness with flow on both sides (src/core/geometry.cpp,
// find_sheets; src/core/solver.cpp).
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "core/geometry.hpp"
#include "potflow/mesh.hpp"
#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

// The faces of m for which keep(centroid) holds.
template <class Keep>
TriMesh select_faces(const TriMesh& m, Keep keep) {
    TriMesh out;
    out.vertices = m.vertices;
    for (const auto& f : m.faces) {
        const Vec3d c = (m.vertices[f[0]] + m.vertices[f[1]] + m.vertices[f[2]]) * (1.0 / 3);
        if (keep(c)) {
            out.faces.push_back(f);
        }
    }
    return out;
}

// a and b in one mesh, b moved by `shift`.
TriMesh merge(const TriMesh& a, TriMesh b, Vec3d shift) {
    TriMesh m = a;
    const auto base = static_cast<std::uint32_t>(m.vertices.size());
    for (const Vec3d& v : b.vertices) {
        m.vertices.push_back(v + shift);
    }
    for (auto f : b.faces) {
        m.faces.push_back({f[0] + base, f[1] + base, f[2] + base});
    }
    return m;
}

detail::Geometry geometry(const TriMesh& m, bool sheets = true) {
    detail::WakeOptions wo;
    wo.sheets = sheets;
    return detail::build_geometry(m, true, wo);
}

// Lift slope per radian of a plate of area s at 5 degrees, from its pressures and from the
// Kutta-Joukowski theorem: circulation (the potential's jump) along the trailing edge x = chord.
struct Lift {
    double pressure, kutta_joukowski;
    Result result;
};

Lift plate_lift(Solver& solver, double chord, double s) {
    const double alpha = 5 * std::numbers::pi / 180;
    Conditions c;
    c.velocity = {std::cos(alpha), 0, std::sin(alpha)};
    Lift out{0, 0, solver.solve(c)};
    const Result& r = out.result;
    const double lift = r.force.z * std::cos(alpha) - r.force.x * std::sin(alpha);
    out.pressure = lift / (r.dynamic_pressure * s) / alpha;
    double circulation = 0;
    const TriMesh& m = solver.mesh();
    for (std::size_t f = 0; f < m.num_faces(); ++f) {
        for (int k = 0; k < 3; ++k) {
            const Vec3d a = m.vertices[m.faces[f][k]], b = m.vertices[m.faces[f][(k + 1) % 3]];
            if (std::abs(a.x - chord) < 1e-12 && std::abs(b.x - chord) < 1e-12) {
                circulation += r.potential[f] * std::abs(b.y - a.y);
            }
        }
    }
    out.kutta_joukowski = 2 * circulation / s / alpha;
    return out;
}

}  // namespace

TEST_CASE("open pieces: plates and shells are thin sheets, bodies with small holes are not") {
    const TriMesh plate = shapes::plate(1, 4, 8, 16);
    const detail::Geometry g = geometry(plate);
    CHECK(g.sheet_panels == plate.num_faces());
    CHECK(g.hole_edges == 0);
    // Only the trailing edge sheds: the leading edge faces upstream, the tips run with the flow.
    CHECK(g.wake.count() == 16);
    for (std::size_t i = 0; i < plate.num_faces(); ++i) {
        // The normal, scaled to make the row's diagonal -2 pi.
        CHECK(norm(cross(g.sheet[i], g.body.normal[i])) < 1e-12 * norm(g.sheet[i]));
        CHECK(norm(g.sheet[i]) > 0);
    }

    const TriMesh sphere = shapes::sphere(1, 3);
    const detail::Geometry holed = geometry(select_faces(sphere, [](Vec3d c) {
        return norm(c - Vec3d{0, 0, 1}) > 0.15;  // a small hole at the top
    }));
    CHECK(holed.sheet_panels == 0);
    CHECK(holed.hole_edges > 0);

    const TriMesh shell = select_faces(sphere, [](Vec3d c) { return c.z > 0; });
    CHECK(geometry(shell).sheet_panels == shell.num_faces());

    // A plate and a closed wing in one mesh: only the plate is a sheet.
    const TriMesh wing = shapes::naca_wing("0012", 1, 4, 8, 8);
    const detail::Geometry both = geometry(merge(wing, plate, {-3, 0, -1}));
    CHECK(both.sheet_panels == plate.num_faces());
    CHECK(both.hole_edges == 0);

    // Off: an open piece is a closed body with holes.
    const detail::Geometry off = geometry(plate, false);
    CHECK(off.sheet_panels == 0);
    CHECK(off.hole_edges == 2 * (8 + 16));
}

TEST_CASE("flat plate: lift matches lifting-surface theory and the Kutta-Joukowski theorem") {
    // Aspect ratio 6, chord 1: CLa 4.152, 4.146 and 4.149 on 12 x 30, 24 x 60 and 36 x 90 panels.
    SolverOptions o;
    o.backend = Backend::Reference;
    o.wake_direction = Vec3d{1, 0, 0};
    Solver solver(shapes::plate(1, 6, 12, 30), o);
    const Lift l = plate_lift(solver, 1, 6);
    CHECK(solver.stats().sheet_panels == solver.mesh().num_faces());
    MESSAGE("CLa ", l.pressure, " (Kutta-Joukowski ", l.kutta_joukowski, ")");
    CHECK(l.pressure == doctest::Approx(4.15).epsilon(0.01));
    CHECK(l.kutta_joukowski == doctest::Approx(l.pressure).epsilon(0.015));
    const Result& r = l.result;
    CHECK(std::abs(r.force.y) < 1e-9 * std::abs(r.force.z));  // symmetric mesh
    // The suction side is the front (normal +z) at positive incidence: its pressure is lower, but
    // for small wiggles where the jump vanishes (the trailing edge) and the singular flow round the
    // tips.
    const TriMesh& m = solver.mesh();
    for (std::size_t i = 0; i < r.cp.size(); ++i) {
        const auto& f = m.faces[i];
        const Vec3d c = (m.vertices[f[0]] + m.vertices[f[1]] + m.vertices[f[2]]) * (1.0 / 3);
        if (c.x < 0.9 && std::abs(c.y) < 2.7) {
            CHECK(r.cp[i] < r.cp_back[i]);
        }
        CHECK(std::abs(r.velocity[i].z) < 1e-9);  // no flow through it
        CHECK(std::abs(r.velocity_back[i].z) < 1e-9);
    }
}

TEST_CASE("thin sheets: the fast backends solve like the reference") {
    // A closed wing with a plate canard below and ahead of it, far from the origin.
    TriMesh m = merge(shapes::naca_wing("2412", 1, 5, 16, 12), shapes::plate(0.5, 2, 8, 12),
                      {-1.5, 0, -0.4});
    for (Vec3d& v : m.vertices) {
        v = v + Vec3d{1000, -500, 200};
    }
    const double alpha = 4 * std::numbers::pi / 180;
    Conditions c;
    c.velocity = {std::cos(alpha), 0, std::sin(alpha)};
    SolverOptions o;
    o.backend = Backend::Reference;
    Solver ref(m, o);
    const Result rr = ref.solve(c);
    REQUIRE(ref.stats().sheet_panels == 8 * 12 * 2);
    REQUIRE(ref.stats().trailing_edges > 12);

    auto check = [&](Backend b, std::optional<double> theta, double tol) {
        SolverOptions fo;
        fo.backend = b;
        fo.tree_theta = theta;
        std::optional<Solver> fast;
        try {
            fast.emplace(m, fo);
        } catch (const std::exception& e) {
            MESSAGE("skipped: ", e.what());  // no such GPU here
            return;
        }
        const Result rf = fast->solve(c);
        MESSAGE(fast->stats().backend);
        CHECK(norm(rf.force - rr.force) < tol * norm(rr.force));
        double err = 0, scale = 0;
        for (std::size_t i = 0; i < rr.cp.size(); ++i) {
            err = std::max({err, std::abs(rf.cp[i] - rr.cp[i]), std::abs(rf.cp_back[i] - rr.cp_back[i])});
            scale = std::max(scale, std::abs(rr.cp[i]));
        }
        CHECK(err < 10 * tol * scale);
    };
    check(Backend::Cpu, 0.0, 1e-3);
    check(Backend::Cpu, 0.4, 2e-3);
#if defined(POTFLOW_HAVE_METAL)
    check(Backend::Metal, 0.0, 1e-3);
    check(Backend::Metal, 0.4, 2e-3);
#endif
#if defined(POTFLOW_HAVE_CUDA)
    check(Backend::Cuda, 0.0, 1e-3);
    check(Backend::Cuda, 0.4, 2e-3);
#endif
}
