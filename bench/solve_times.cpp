// Whole-solve times for reference shapes: the first solve (wake detection, backend setup and the
// preconditioner included) and a second one in the same direction (the solve alone). Best of 3.
// Usage: solve_times [auto|cpu|metal|cuda] [max_panels] [preconditioner_radius] [tree_theta]
// (a radius or theta below 0: the default)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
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
    const std::size_t max_panels = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 400000;
    if (argc > 3 && std::atof(argv[3]) >= 0) {
        o.preconditioner_radius = std::atof(argv[3]);
    }
    if (argc > 4 && std::atof(argv[4]) >= 0) {
        o.tree_theta = std::atof(argv[4]);
    }
    const double a = 4 * std::numbers::pi / 180;
    const Vec3d wing_v{std::cos(a), 0, std::sin(a)};
    struct Case {
        const char* name;
        TriMesh mesh;
        Vec3d v;
    };
    const std::vector<Case> cases = {
        {"sphere", shapes::sphere(1, 4), {1, 0, 0}},
        {"sphere", shapes::sphere(1, 5), {1, 0, 0}},
        {"sphere", shapes::sphere(1, 6), {1, 0, 0}},
        {"wing 0012", shapes::naca_wing("0012", 1, 6, 48, 64), wing_v},
        {"wing 0012", shapes::naca_wing("0012", 1, 6, 96, 96), wing_v},
        {"wing 0012", shapes::naca_wing("0012", 1, 6, 160, 200), wing_v},
        {"wing 0012", shapes::naca_wing("0012", 1, 6, 256, 320), wing_v},
    };
    for (const Case& c : cases) {
        if (c.mesh.num_faces() > max_panels) {
            continue;
        }
        double first = 1e30, again = 1e30;
        int iterations = 0;
        std::string backend;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = Clock::now();
            Solver s(c.mesh, o);
            const Result r1 = s.solve({.velocity = c.v});
            const auto t1 = Clock::now();
            const Result r2 = s.solve({.velocity = c.v * 2.0});
            const auto t2 = Clock::now();
            first = std::min(first, std::chrono::duration<double>(t1 - t0).count());
            again = std::min(again, std::chrono::duration<double>(t2 - t1).count());
            iterations = r2.iterations;
            backend = s.stats().backend;
        }
        std::printf("%-10s %7zu panels  %3d it  first %9.1f ms  again %9.1f ms  %s\n", c.name,
                    c.mesh.num_faces(), iterations, first * 1e3, again * 1e3, backend.c_str());
    }
}
