// Symmetry planes (SolverOptions::symmetry_planes): a model's half, or a body on the ground, solves
// as the whole mirrored model does.
#include <doctest/doctest.h>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

// The faces of m whose centroids keep(c) accepts, with only the vertices they use.
template <class Keep>
TriMesh select_faces(const TriMesh& m, Keep keep) {
    TriMesh out;
    std::vector<std::uint32_t> index(m.vertices.size(), UINT32_MAX);
    for (const auto& f : m.faces) {
        if (!keep((m.vertices[f[0]] + m.vertices[f[1]] + m.vertices[f[2]]) * (1.0 / 3))) {
            continue;
        }
        std::array<std::uint32_t, 3> g{};
        for (int k = 0; k < 3; ++k) {
            if (index[f[k]] == UINT32_MAX) {
                index[f[k]] = static_cast<std::uint32_t>(out.vertices.size());
                out.vertices.push_back(m.vertices[f[k]]);
            }
            g[k] = index[f[k]];
        }
        out.faces.push_back(g);
    }
    return out;
}

// m and its mirror image across the plane through the origin at right angles to axis, after it;
// the solver welds the vertices they share.
TriMesh with_mirror(const TriMesh& m, Vec3d axis) {
    TriMesh out = m;
    const auto base = static_cast<std::uint32_t>(m.vertices.size());
    for (const Vec3d& v : m.vertices) {
        out.vertices.push_back(v - axis * (2 * dot(v, axis)));
    }
    for (const auto& f : m.faces) {
        out.faces.push_back({f[0] + base, f[2] + base, f[1] + base});
    }
    return out;
}

// Double precision throughout: float kernels leave a whole mirrored mesh's halves different by
// about 3e-5 of its lift, the part's results none.
SolverOptions exact(std::vector<Plane> planes = {}) {
    SolverOptions o;
    o.backend = Backend::Reference;
    o.symmetry_planes = std::move(planes);
    return o;
}

// The two solves agree on every face of the part, and the part's force along the planes (normal to
// all of them) is its share of the whole's; across a plane the whole's cancels.
void check_same(const Result& part, const Result& whole, const std::vector<Vec3d>& normals) {
    for (std::size_t f = 0; f < part.cp.size(); ++f) {
        CHECK(part.cp[f] == doctest::Approx(whole.cp[f]).epsilon(1e-5).scale(1));
        CHECK(part.potential[f] == doctest::Approx(whole.potential[f]).epsilon(1e-5).scale(1));
    }
    const double share = std::pow(2.0, static_cast<double>(normals.size()));
    const double tol = 1e-5 * (norm(whole.force) + whole.dynamic_pressure);
    for (const Vec3d e : {Vec3d{1, 0, 0}, Vec3d{0, 1, 0}, Vec3d{0, 0, 1}}) {
        bool along = true;
        for (const Vec3d& n : normals) {
            along = along && dot(e, n) == 0;
        }
        CHECK(std::abs(dot(along ? part.force * share - whole.force : whole.force, e)) < tol);
    }
}

}  // namespace

TEST_CASE(
    "half wing on its centre plane solves as the whole wing, with wakes and compressibility") {
    const TriMesh half =
        select_faces(shapes::naca_wing("2412", 1.0, 6.0, 16, 12), [](Vec3d c) { return c.y > 0; });
    Solver s(half, exact({Plane{{0, 0, 0}, {0, 1, 0}}}));
    Solver whole(with_mirror(half, {0, 1, 0}), exact());
    for (double mach : {0.0, 0.5}) {
        const double al = 5 * std::numbers::pi / 180;
        Conditions c;
        c.velocity = {20 * std::cos(al), 0, 20 * std::sin(al)};
        c.mach = mach;
        const Result r = s.solve(c), rw = whole.solve(c);
        REQUIRE(r.cp.size() == half.num_faces());
        check_same(r, rw, {{0, 1, 0}});
        CHECK(r.moment.y * 2 == doctest::Approx(rw.moment.y).epsilon(1e-5));
        const std::vector<Vec3d> pts = {{0.5, 1.0, 0.3}, {1.5, -2.0, -0.2}, {0.2, 0.1, 0.5}};
        const std::vector<Vec3d> v = s.velocity_at(pts, r), vw = whole.velocity_at(pts, rw);
        for (std::size_t i = 0; i < pts.size(); ++i) {
            CHECK(norm(v[i] - vw[i]) < 1e-5 * norm(c.velocity));
        }
    }
    CHECK(s.stats().panels == half.num_faces());
    CHECK(s.stats().trailing_edges == 6);
    CHECK(whole.stats().trailing_edges == 12);
    CHECK(s.stats().hole_edges == 0);
}

TEST_CASE("building on the ground: open or with a floor, it solves as with its mirror image") {
    // A box standing on z = 0: open at the bottom, or closed with its floor on the ground.
    TriMesh closed = shapes::box(2, 2, 1, 4);
    for (Vec3d& v : closed.vertices) {
        v.z += 0.5;
    }
    const TriMesh open = select_faces(closed, [](Vec3d c) { return c.z > 1e-9; });
    const SolverOptions ground = exact({Plane{{0, 0, 0}, {0, 0, 1}}});
    Solver s(open, ground), floored(closed, ground), whole(with_mirror(open, {0, 0, 1}), exact());
    CHECK(floored.mesh().num_faces() == open.num_faces());  // the floor is left out
    Conditions c;
    c.velocity = {10, 4, 0};  // wind along the ground
    const Result r = s.solve(c), rf = floored.solve(c), rw = whole.solve(c);
    check_same(r, rw, {{0, 0, 1}});
    check_same(rf, rw, {{0, 0, 1}});
    CHECK(r.force.z > 0);  // suction on the roof lifts it
    CHECK(s.stats().hole_edges == 0);
    CHECK(whole.stats().hole_edges == 0);
}

TEST_CASE("a quarter of a box with two symmetry planes solves as the whole box") {
    const TriMesh quarter =
        select_faces(shapes::box(2, 2, 2, 4), [](Vec3d c) { return c.y > 0 && c.z > 0; });
    Solver s(quarter, exact({Plane{{0, 0, 0}, {0, 1, 0}}, Plane{{0, 0, 0}, {0, 0, 1}}}));
    Solver whole(with_mirror(with_mirror(quarter, {0, 1, 0}), {0, 0, 1}), exact());
    Conditions c;
    c.velocity = {3, 0, 0};
    const Result r = s.solve(c), rw = whole.solve(c);
    check_same(r, rw, {{0, 1, 0}, {0, 0, 1}});
    CHECK(s.stats().panels == quarter.num_faces());
}

TEST_CASE("half plate on its centre plane: a thin sheet solves as the whole plate") {
    const TriMesh half =
        select_faces(shapes::plate(1.0, 6.0, 8, 16), [](Vec3d c) { return c.y > 0; });
    Solver s(half, exact({Plane{{0, 0, 0}, {0, 1, 0}}}));
    Solver whole(with_mirror(half, {0, 1, 0}), exact());
    const double al = 4 * std::numbers::pi / 180;
    Conditions c;
    c.velocity = {std::cos(al), 0, std::sin(al)};
    const Result r = s.solve(c), rw = whole.solve(c);
    check_same(r, rw, {{0, 1, 0}});
    for (std::size_t f = 0; f < r.cp_back.size(); ++f) {
        CHECK(r.cp_back[f] == doctest::Approx(rw.cp_back[f]).epsilon(1e-5).scale(1));
    }
    CHECK(s.stats().sheet_panels == half.num_faces());
    CHECK(s.stats().trailing_edges == 8);
}

TEST_CASE("symmetry planes: asymmetric flow and impossible set-ups are refused") {
    const TriMesh half =
        select_faces(shapes::naca_wing("0012", 1.0, 4.0, 8, 8), [](Vec3d c) { return c.y > 0; });
    const Plane centre{{0, 0, 0}, {0, 1, 0}};
    Solver s(half, exact({centre}));
    Conditions sideslip;
    sideslip.velocity = {1, 0.1, 0};
    CHECK_THROWS_AS(s.solve(sideslip), std::invalid_argument);
    Conditions roll;
    roll.rotation = {0.2, 0, 0};
    CHECK_THROWS_AS(s.solve(roll), std::invalid_argument);
    Conditions pitch;  // about the plane's normal: symmetric
    pitch.rotation = {0, 0.2, 0};
    CHECK_NOTHROW(s.solve(pitch));

    const TriMesh whole = shapes::naca_wing("0012", 1.0, 4.0, 8, 8);
    CHECK_THROWS_AS(Solver(whole, exact({centre})), std::invalid_argument);
    CHECK_THROWS_AS(Solver(half, exact({centre, Plane{{0, 0, 0}, {0, 1, 1}}})),
                    std::invalid_argument);
    SolverOptions across = exact({centre});
    across.wake_direction = Vec3d{1, 1, 0};
    CHECK_THROWS_AS(Solver(half, across), std::invalid_argument);
    CHECK_THROWS_AS(Solver(shapes::plate(1, 1, 2, 2), exact({Plane{}})),
                    std::invalid_argument);  // every face on the plane
}
