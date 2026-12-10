// Gradient times for reference shapes, against the solves': the first solve (setup included), a
// repeat solve, and Solver::gradient of a lift-and-moment objective after it (the adjoint solve and
// the shape pass); then the gradient after a design step, from Solver::moved with the mesh
// stretched by 0.1% along x, whose adjoint solve starts from the first's. Best of 3.
// Usage: gradient_times [cpu|metal|cuda|reference] [max_panels] [tree_theta] (theta below 0: the default)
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
    const std::string which = argc > 1 ? argv[1] : "cpu";
    o.backend = which == "reference" ? Backend::Reference
                : which == "metal"   ? Backend::Metal
                : which == "cuda"    ? Backend::Cuda
                                     : Backend::Cpu;
    const std::size_t max_panels = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 400000;
    if (argc > 3 && std::atof(argv[3]) >= 0) {
        o.tree_theta = std::atof(argv[3]);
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
        {"plate", shapes::plate(1, 6, 48, 96), wing_v},
        {"plate", shapes::plate(1, 6, 96, 192), wing_v},
    };
    Cotangents lift;
    lift.force = {-std::sin(a), 0, std::cos(a)};
    lift.moment = {0, 0.1, 0};
    for (const Case& c : cases) {
        if (c.mesh.num_faces() > max_panels) {
            continue;
        }
        double first = 1e30, again = 1e30, gradient = 1e30, step = 1e30;
        int iterations = 0, adjoint = 0, step_adjoint = 0;
        std::vector<Vec3d> stretched = c.mesh.vertices;
        for (Vec3d& p : stretched) {
            p.x *= 1.001;
        }
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = Clock::now();
            Solver s(c.mesh, o);
            const Result r1 = s.solve({.velocity = c.v});
            const auto t1 = Clock::now();
            const Result r2 = s.solve({.velocity = c.v * 2.0});
            const auto t2 = Clock::now();
            const std::vector<Gradient> g = s.gradient({&r1, 1}, {&lift, 1});
            const auto t3 = Clock::now();
            Solver moved = s.moved(stretched);
            const Result r3 = moved.solve({.velocity = c.v});
            const auto t4 = Clock::now();
            const std::vector<Gradient> g3 = moved.gradient({&r3, 1}, {&lift, 1});
            step = std::min(step, std::chrono::duration<double>(Clock::now() - t4).count());
            step_adjoint = g3[0].iterations;
            first = std::min(first, std::chrono::duration<double>(t1 - t0).count());
            again = std::min(again, std::chrono::duration<double>(t2 - t1).count());
            gradient = std::min(gradient, std::chrono::duration<double>(t3 - t2).count());
            iterations = r1.iterations;
            adjoint = g[0].iterations;
        }
        std::printf(
            "%-10s %7zu panels  %3d it  first %9.1f ms  again %9.1f ms  gradient %9.1f ms (%3d "
            "it, %.2fx first)  after a step %9.1f ms (%3d it, %.2fx)\n",
            c.name, c.mesh.num_faces(), iterations, first * 1e3, again * 1e3, gradient * 1e3,
            adjoint, gradient / first, step * 1e3, step_adjoint, step / first);
    }
}
