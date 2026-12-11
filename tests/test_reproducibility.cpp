// Reproducibility (docs/reproducibility.md): what repeats bit for bit.
#include <doctest/doctest.h>

#include <algorithm>
#include <vector>

#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

bool same(const Vec3d& a, const Vec3d& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
bool same(const std::vector<Vec3d>& a, const std::vector<Vec3d>& b) {
    return std::ranges::equal(a, b, [](const Vec3d& p, const Vec3d& q) { return same(p, q); });
}
// Every bit of the results.
bool same(const Result& a, const Result& b) {
    return a.iterations == b.iterations && a.cp == b.cp && a.potential == b.potential &&
           same(a.velocity, b.velocity) && same(a.force, b.force) && same(a.moment, b.moment) &&
           a.induced_drag == b.induced_drag;
}

}  // namespace

TEST_CASE("a solve and its gradient repeat bit for bit, whatever the solver solved before") {
    // A box without wakes, which needs preconditioning after its unaided start: a solve used to
    // switch it on for every later one, which then took another path to the solution.
    const TriMesh box = shapes::box(4, 1, 0.2, 16);
    SolverOptions opt;
    opt.backend = Backend::Cpu;
    opt.wakes = false;
    const Conditions c{.velocity = {1, 0, 0.1}};
    Cotangents ct;
    ct.force = {0, 0, 1};
    ct.moment = {0, 1, 0};
    Solver s(box, opt);
    const Result first = s.solve(c);
    const Gradient g = s.gradient({&first, 1}, {&ct, 1}).front();
    s.solve({.velocity = {0.2, 1, 0.3}});
    const Result again = s.solve(c);
    CHECK(first.iterations > 10);  // preconditioned
    CHECK(same(first, again));
    CHECK(same(s.gradient({&again, 1}, {&ct, 1}).front().vertices, g.vertices));
    Solver fresh(box, opt);
    const Result r = fresh.solve(c);
    CHECK(same(first, r));
    CHECK(same(fresh.gradient({&r, 1}, {&ct, 1}).front().vertices, g.vertices));
}
