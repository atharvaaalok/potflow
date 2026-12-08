// The CPU backend: float SIMD kernels on Morton-sorted panels, threaded over target batches.
#include <cstdlib>
#include <string>

#include "backends/cpu/cpu_kernels.hpp"
#include "core/backend.hpp"

namespace potflow::detail {
namespace cpu {

const Kernels& best_kernels() {
    const char* force = std::getenv("POTFLOW_CPU_ISA");
    const std::string want = force ? force : "";
#if defined(__x86_64__) || defined(_M_X64)
    const bool avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                        __builtin_cpu_supports("avx512vl");
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (want == "generic") {
        return kernels_generic();
    }
    if (avx512 && (want.empty() || want == "avx512")) {
        return kernels_avx512();
    }
    if (avx2 && (want.empty() || want == "avx2" || want == "avx512")) {
        return kernels_avx2();
    }
#endif
    return kernels_generic();
}

}  // namespace cpu

namespace {

class CpuBackend final : public Backend {
public:
    CpuBackend(const Geometry& g, const BackendOptions& options)
        : k_(cpu::best_kernels()),
          d_(make_panel_data(g, options.far_field_ratio, static_cast<std::size_t>(k_.width))) {}

    [[nodiscard]] std::string name() const override { return std::string("cpu-") + k_.isa; }

    void apply(const double* mu, double* y, int k) override {
        to_sorted(mu, k);
        sw_.resize(static_cast<std::size_t>(k) * d_.strips.size() + 1);
        strip_strengths(d_, s_.data(), k, sw_.data());
        out_.resize(static_cast<std::size_t>(k) * d_.npad);
        k_.apply(d_, s_.data(), sw_.data(), out_.data(), k);
        from_sorted(y, k);
    }

    void source(const double* sigma, double* b, int k) override {
        to_sorted(sigma, k);
        out_.resize(static_cast<std::size_t>(k) * d_.npad);
        k_.source(d_, s_.data(), out_.data(), k);
        from_sorted(b, k);
    }

    void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                  Vec3d* grad) override {
        if (m == 0) {
            return;
        }
        to_sorted(mu, 1);
        sw_.resize(d_.strips.size() + 1);
        strip_strengths(d_, s_.data(), 1, sw_.data());
        std::vector<float> sig(d_.n), pts(3 * m);
        gather_sorted(d_, sigma, 1, sig.data());
        for (std::size_t i = 0; i < m; ++i) {
            pts[3 * i] = static_cast<float>(points[i].x);
            pts[3 * i + 1] = static_cast<float>(points[i].y);
            pts[3 * i + 2] = static_cast<float>(points[i].z);
        }
        std::vector<double> g(3 * m);
        k_.velocity(d_, pts.data(), m, s_.data(), sw_.data(), sig.data(), g.data());
        for (std::size_t i = 0; i < m; ++i) {
            grad[i] = {g[3 * i], g[3 * i + 1], g[3 * i + 2]};
        }
    }

private:
    void to_sorted(const double* x, int k) {
        s_.resize(static_cast<std::size_t>(k) * d_.n);
        gather_sorted(d_, x, k, s_.data());
    }
    void from_sorted(double* y, int k) const {
        for (int c = 0; c < k; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * d_.n;
            const std::size_t pad = static_cast<std::size_t>(c) * d_.npad;
            for (std::size_t s = 0; s < d_.n; ++s) {
                y[off + d_.order[s]] = out_[pad + s];
            }
        }
    }
    const cpu::Kernels& k_;
    PanelData d_;
    std::vector<float> s_, sw_;
    std::vector<double> out_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(const Geometry& geometry, const BackendOptions& options) {
    return std::make_unique<CpuBackend>(geometry, options);
}

}  // namespace potflow::detail
