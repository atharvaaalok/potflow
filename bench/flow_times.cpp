// Flow-field times: velocity_at on a million points in a box about each body (a body length beyond
// it on every side), best of 2, and its error against exact panel integrals for every pair (same
// backend, no treecode or point forms) for the same solution, at a few hundred of those points, as
// a fraction of the freestream speed: RMS, 99th percentile and maximum.
// Usage: flow_times [auto|cpu|metal|cuda] [points] [max_panels] [mesh.stl|mesh.obj ...]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    SolverOptions o;
    const std::string which = argc > 1 ? argv[1] : "auto";
    o.backend = which == "cpu"     ? Backend::Cpu
                : which == "metal" ? Backend::Metal
                : which == "cuda"  ? Backend::Cuda
                                   : Backend::Auto;
    const std::size_t points = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 1000000;
    const std::size_t max_panels = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 400000;
    const double a = 4 * std::numbers::pi / 180;
    const Vec3d wing_v{std::cos(a), 0, std::sin(a)};
    struct Case {
        std::string name;
        TriMesh mesh;
        Vec3d v;
    };
    std::vector<Case> cases = {
        {"sphere", shapes::sphere(1, 5), {1, 0, 0}},
        {"sphere", shapes::sphere(1, 6), {1, 0, 0}},
        {"sphere", shapes::sphere(1, 7), {1, 0, 0}},
        {"wing 0012", shapes::naca_wing("0012", 1, 6, 96, 96), wing_v},
        {"wing 0012", shapes::naca_wing("0012", 1, 6, 160, 200), wing_v},
        {"wing 0012", shapes::naca_wing("0012", 1, 6, 256, 320), wing_v},
    };
    for (int i = 4; i < argc; ++i) {
        const std::string path = argv[i];
        cases.push_back({path.substr(path.find_last_of('/') + 1), read_mesh(path), wing_v});
    }
    for (const Case& c : cases) {
        if (c.mesh.num_faces() > max_panels) {
            continue;
        }
        Vec3d lo = c.mesh.vertices[0], hi = lo;
        for (const Vec3d& p : c.mesh.vertices) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        const double len = norm(hi - lo);
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> ux(lo.x - len, hi.x + len);
        std::uniform_real_distribution<double> uy(lo.y - len, hi.y + len);
        std::uniform_real_distribution<double> uz(lo.z - len, hi.z + len);
        std::vector<Vec3d> pts(points);
        for (Vec3d& p : pts) {
            p = {ux(rng), uy(rng), uz(rng)};
        }
        Solver s(c.mesh, o);
        const Result r = s.solve({.velocity = c.v});
        double best = 1e30;
        std::vector<Vec3d> v;
        for (int rep = 0; rep < 2; ++rep) {
            const auto t0 = Clock::now();
            v = s.velocity_at(pts, r);
            best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
        }
        // Exact sums at every (points / check)-th point, from the same solution.
        const std::size_t check = c.mesh.num_faces() > 100000 ? 100 : 400;
        std::vector<Vec3d> some;
        for (std::size_t i = 0; i < check; ++i) {
            some.push_back(pts[i * (points / check)]);
        }
        SolverOptions ro = o;
        ro.tree_theta = 0;
        ro.far_field = 1e9;
        Solver ref(c.mesh, ro);
        const std::vector<Vec3d> exact = ref.velocity_at(some, r);
        std::vector<double> err(check);
        double sum2 = 0;
        for (std::size_t i = 0; i < check; ++i) {
            err[i] = norm(v[i * (points / check)] - exact[i]) / norm(c.v);
            sum2 += err[i] * err[i];
        }
        std::sort(err.begin(), err.end());
        std::printf("%-12s %7zu panels  %8zu points  %8.1f ms  %6.1f ns/point  error RMS %.1e  "
                    "p99 %.1e  max %.1e  %s\n",
                    c.name.c_str(), c.mesh.num_faces(), points, best * 1e3,
                    best * 1e9 / static_cast<double>(points),
                    std::sqrt(sum2 / static_cast<double>(check)), err[check * 99 / 100], err.back(),
                    s.stats().backend.c_str());
    }
}
