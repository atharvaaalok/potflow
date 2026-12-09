// Compares a fast backend with the double-precision reference on reference shapes, and times both.
// Usage: compare_backends [cpu|metal|cuda] [far_field ...]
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

struct Case {
    const char* name;
    TriMesh mesh;
    Conditions cond;
};

int main(int argc, char** argv) {
    int first = 1;
    Backend fast = Backend::Cpu;
    if (argc > 1 && std::string(argv[1]) == "metal") {
        fast = Backend::Metal;
        first = 2;
    } else if (argc > 1 && std::string(argv[1]) == "cuda") {
        fast = Backend::Cuda;
        first = 2;
    } else if (argc > 1 && std::string(argv[1]) == "cpu") {
        first = 2;
    }
    std::vector<double> ratios;
    for (int i = first; i < argc; ++i) {
        ratios.push_back(std::atof(argv[i]));
    }
    if (ratios.empty()) {
        ratios = {5, 10, 20};
    }
    const double al = 6 * std::numbers::pi / 180;
    std::vector<Case> cases;
    cases.push_back({"sphere-5120", shapes::sphere(1, 4), {}});
    cases.push_back({"ellipsoid-5120", shapes::ellipsoid(1, 0.5, 0.25, 4), {}});
    cases.back().cond.velocity = normalized(Vec3d{1, 0.3, 0.2});
    cases.push_back({"wing-0012", shapes::naca_wing("0012", 1, 6, 24, 24), {}});
    cases.back().cond.velocity = {std::cos(al), 0, std::sin(al)};
    for (Case& c : cases) {
        SolverOptions ro;
        ro.backend = Backend::Reference;
        Solver ref(c.mesh, ro);
        auto t0 = Clock::now();
        const Result rr = ref.solve(c.cond);
        const double tref = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("%-15s n=%zu reference: %.3f s, %d it\n", c.name, ref.stats().panels, tref,
                    rr.iterations);
        double wetted = 0;
        for (const auto& f : c.mesh.faces) {
            const Vec3d &a = c.mesh.vertices[f[0]], &b = c.mesh.vertices[f[1]],
                        &d = c.mesh.vertices[f[2]];
            wetted += 0.5 * norm(cross(b - a, d - a));
        }
        for (double ratio : ratios) {
            SolverOptions o;
            o.backend = fast;
            o.far_field = ratio;
            Solver s(c.mesh, o);
            t0 = Clock::now();
            const Result r = s.solve(c.cond);
            const double t = std::chrono::duration<double>(Clock::now() - t0).count();
            double max_err = 0, rms = 0;
            for (std::size_t f = 0; f < r.cp.size(); ++f) {
                const double e = std::abs(r.cp[f] - rr.cp[f]);
                max_err = std::max(max_err, e);
                rms += e * e;
            }
            rms = std::sqrt(rms / static_cast<double>(r.cp.size()));
            // Force difference as a coefficient on the wetted area.
            const double df = norm(r.force - rr.force) / (r.dynamic_pressure * wetted);
            std::printf("   %s far=%-4g %.4f s (%5.1fx) %3d it  dCp max %.2e rms %.2e  dCF %.2e\n",
                        s.stats().backend.c_str(), ratio, t, tref / t, r.iterations, max_err, rms,
                        df);
        }
    }
}
