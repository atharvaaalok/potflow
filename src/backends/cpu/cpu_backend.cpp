// The CPU backend: float SIMD kernels on k-d-sorted panels, threaded over target batches; dense, or
// with a treecode for the far field.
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
    // The treecode pays off from a few thousand panels (M4 Max, solves: 2.2 times as fast at 6.4k
    // panels, 3.9 at 37k, 9.3 at 129k; about even at 5k).
    static constexpr std::size_t kTreeMinPanels = 6000;

    CpuBackend(const Geometry& g, const BackendOptions& options)
        : CpuBackend(g, options, tree_theta_for(options, g.body.count(), kTreeMinPanels)) {}

    CpuBackend(const Geometry& g, const BackendOptions& options, double theta)
        : k_(cpu::best_kernels()),
          d_(make_panel_data(g, options.far_field_ratio,
                             theta > 0 ? kTreeGroup : static_cast<std::size_t>(k_.width))) {
        if (theta > 0) {
            tree_ = std::make_unique<TreeCode>(make_treecode(d_, theta));
        }
    }

    [[nodiscard]] std::string name() const override {
        return std::string("cpu-") + k_.isa + (tree_ ? "-tree" : "");
    }

    void apply(const double* mu, double* y, int k) override {
        to_sorted(mu, k);
        sw_.resize(static_cast<std::size_t>(k) * d_.strips.size() + 1);
        strip_strengths(d_, s_.data(), k, sw_.data());
        out_.resize(static_cast<std::size_t>(k) * d_.npad);
        if (tree_) {
            moments_.resize(static_cast<std::size_t>(k) * tree_->nodes * kTreeTerms);
            tree_moments(d_, *tree_, s_.data(), k, true, moments_.data(), work_);
            k_.apply_tree(d_, *tree_, moments_.data(), s_.data(), sw_.data(), out_.data(), k);
        } else {
            k_.apply(d_, s_.data(), sw_.data(), out_.data(), k);
        }
        from_sorted(y, k);
    }

    void source(const double* sigma, double* b, int k) override {
        to_sorted(sigma, k);
        out_.resize(static_cast<std::size_t>(k) * d_.npad);
        if (tree_) {
            moments_.resize(static_cast<std::size_t>(k) * tree_->nodes * kTreeTerms);
            tree_moments(d_, *tree_, s_.data(), k, false, moments_.data(), work_);
            k_.source_tree(d_, *tree_, moments_.data(), s_.data(), out_.data(), k);
        } else {
            k_.source(d_, s_.data(), out_.data(), k);
        }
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
    std::unique_ptr<TreeCode> tree_;
    std::vector<float> s_, sw_, moments_;
    std::vector<double> work_;
    std::vector<double> out_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(const Geometry& geometry, const BackendOptions& options) {
    return std::make_unique<CpuBackend>(geometry, options);
}

}  // namespace potflow::detail
