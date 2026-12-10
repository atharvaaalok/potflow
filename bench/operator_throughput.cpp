// Throughput of one backend's operators: panel-panel interactions per second for one pass.
// Usage: operator_throughput [backend=cpu|metal|cuda|reference] [subdivisions ...]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "core/backend.hpp"
#include "core/parallel.hpp"
#include "potflow/shapes.hpp"

using namespace potflow;
using Clock = std::chrono::steady_clock;

// Best time of `reps` runs after three warm-up runs (GPU clocks ramp up, caches fill).
template <class F>
double best_of(int reps, F&& f) {
    for (int r = 0; r < 3; ++r) {
        f();
    }
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        f();
        best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
    }
    return best;
}

int main(int argc, char** argv) {
    const std::string which = argc > 1 ? argv[1] : "cpu";
    std::vector<int> levels;
    for (int i = 2; i < argc; ++i) {
        levels.push_back(std::atoi(argv[i]));
    }
    if (levels.empty()) {
        levels = {4, 5, 6};
    }
    std::printf("threads %d\n", detail::num_threads());
    for (int level : levels) {
        const TriMesh mesh = shapes::sphere(1, level);
        const detail::Geometry g = detail::build_geometry(mesh, false, {});
        const std::size_t n = g.body.count();
        auto t0 = Clock::now();
        std::unique_ptr<detail::Backend> b;
        if (which == "reference") {
            b = detail::make_reference_backend(g);
        } else if (which == "metal") {
#if defined(POTFLOW_HAVE_METAL)
            b = detail::make_metal_backend(g, {});
#endif
        } else if (which == "cuda") {
#if defined(POTFLOW_HAVE_CUDA)
            std::string why;
            b = detail::make_cuda_backend(g, {}, &why);
            if (!b) {
                std::printf("cuda: %s\n", why.c_str());
            }
#endif
        } else {
            b = detail::make_cpu_backend(g, {});
        }
        if (!b) {
            std::printf("backend %s unavailable\n", which.c_str());
            return 1;
        }
        const double setup = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("%s n=%zu setup %.3f s\n", b->name().c_str(), n, setup);
        for (int k : {1, 6}) {
            std::vector<double> x(n * k, 1.0), y(n * k);
            const double pairs = double(n) * double(n);
            const double ta = best_of(10, [&] { b->apply(x.data(), y.data(), k); });
            const double ts = best_of(10, [&] { b->source(x.data(), y.data(), k); });
            std::printf(
                "  k=%d apply %8.2f ms (%6.1f G pairs/s)  source %8.2f ms (%6.1f G pairs/s)\n", k,
                ta * 1e3, pairs / ta * 1e-9, ts * 1e3, pairs / ts * 1e-9);
            // The transposes, for gradients' adjoint solves, where the backend has them.
            try {
                const double tat = best_of(10, [&] { b->apply_transposed(x.data(), y.data(), k); });
                const double tst =
                    best_of(10, [&] { b->source_transposed(x.data(), y.data(), k); });
                std::printf("      transposed %8.2f ms (%4.2fx)           %8.2f ms (%4.2fx)\n",
                            tat * 1e3, tat / ta, tst * 1e3, tst / ts);
            } catch (const std::exception&) {
            }
        }
    }
}
