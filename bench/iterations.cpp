// GMRES iteration counts against preconditioner radius, for lifting and non-lifting bodies.
#include <cmath>
#include <cstdio>
#include <numbers>

#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

int main() {
    const double al = 4 * std::numbers::pi / 180;
    struct Case {
        const char* name;
        TriMesh mesh;
        bool wakes;
        Vec3d v;
    };
    const Case cases[] = {
        {"sphere-1280", shapes::sphere(1, 3), false, {1, 0, 0}},
        {"wing-0012 no wake", shapes::naca_wing("0012", 1, 6, 24, 24), false, {1, 0, 0}},
        {"wing-0012",
         shapes::naca_wing("0012", 1, 6, 24, 24),
         true,
         {std::cos(al), 0, std::sin(al)}},
        {"wing-0012 fine",
         shapes::naca_wing("0012", 1, 6, 48, 48),
         true,
         {std::cos(al), 0, std::sin(al)}},
    };
    for (const Case& c : cases) {
        std::printf("%-18s", c.name);
        for (double radius : {0.0, 1.5, 2.0, 3.0}) {
            SolverOptions o;
            o.backend = Backend::Reference;
            o.wakes = c.wakes;
            o.preconditioner_radius = radius;
            Conditions cond;
            cond.velocity = c.v;
            const Result r = Solver(c.mesh, o).solve(cond);
            std::printf("  r%-4g %3d it", radius, r.iterations);
        }
        std::printf("\n");
    }
}
