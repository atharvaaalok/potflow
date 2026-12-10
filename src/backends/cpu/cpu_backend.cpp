// The CPU backend: float SIMD kernels on k-d-sorted panels, threaded over target batches; dense, or
// with a treecode for the far field.
#include <unistd.h>

#include <cstdlib>
#include <string>

#include "backends/cpu/cpu_kernels.hpp"
#include "core/backend.hpp"
#include "core/parallel.hpp"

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

// The machine's memory in bytes; 0 if unknown.
std::size_t physical_memory() {
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && size > 0) {
        return static_cast<std::size_t>(pages) * static_cast<std::size_t>(size);
    }
#endif
    return 0;
}

class CpuBackend final : public Backend {
public:
    // The treecode pays off from a few thousand panels (M4 Max, solves: 2.2 times as fast at 6.4k
    // panels, 3.9 at 37k, 9.3 at 129k; about even at 5k).
    static constexpr std::size_t kTreeMinPanels = 6000;

    CpuBackend(const Geometry& g, const BackendOptions& options)
        : CpuBackend(g, options, tree_theta_for(options, g.body.count(), kTreeMinPanels)) {}

    CpuBackend(const Geometry& g, const BackendOptions& options, double theta)
        : field_theta_(field_theta(options)), k_(cpu::best_kernels()),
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
            strip_moments_.resize(static_cast<std::size_t>(k) * tree_->strip_nodes * kTreeTerms);
            strip_moments(d_, *tree_, sw_.data(), k, strip_moments_.data());
            k_.apply_tree(d_, *tree_, moments_.data(), strip_moments_.data(), s_.data(),
                          sw_.data(), out_.data(), k);
        } else {
            k_.apply(d_, s_.data(), sw_.data(), out_.data(), k);
        }
        scatter_sorted(d_, out_.data(), k, y);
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
        scatter_sorted(d_, out_.data(), k, b);
    }

    // The block preconditioner (src/backends/blocks.hpp), assembled and factored on all cores;
    // none (the host's ILU) if its factors would take more than a quarter of the memory.
    BlockOperator preconditioner(double radius) override {
        if (!blocks_ || blocks_->reach != radius) {
            blocks_.reset();
            auto f = std::make_unique<cpu::BlockFactors>();
            f->reach = radius;
            f->layout = make_blocks(d_, kBlockCore, radius, kBlockCap);
            const BlockLayout& L = f->layout;
            f->at.assign(L.blocks() + 1, 0);
            for (std::size_t b = 0; b < L.blocks(); ++b) {
                const std::size_t s = L.offset[b + 1] - L.offset[b];
                f->at[b + 1] = f->at[b] + cpu::BlockFactors::rows(s) * s;
            }
            const std::size_t memory = physical_memory();
            if (memory == 0 || f->at.back() * sizeof(float) <= memory / 4) {
                f->values = std::make_unique_for_overwrite<float[]>(f->at.back());
                f->perm.resize(L.panel.size());
                k_.factor_blocks(d_, *f);
            }
            blocks_ = std::move(f);
        }
        if (!blocks_->values) {
            return {};
        }
        return [this](const double* r, double* z, int k) {
            k_.solve_blocks(d_, *blocks_, r, z, k);
        };
    }

    // The block preconditioner's transpose, for the adjoint, from the same factors.
    BlockOperator preconditioner_transposed(double radius) override {
        if (!preconditioner(radius)) {
            return {};
        }
        return [this](const double* r, double* z, int k) {
            const BlockLayout& L = blocks_->layout;
            const std::size_t total = L.panel.size();
            block_buffer_.resize(static_cast<std::size_t>(k) * total);
            k_.adjoint().solve_blocks(d_, *blocks_, r, block_buffer_.data(), k);
            for (std::size_t q = 0; q < static_cast<std::size_t>(k); ++q) {
                double* zq = z + q * d_.m;
                const double* bq = block_buffer_.data() + q * total;
                std::fill(zq, zq + d_.m, 0.0);
                for (std::size_t e = 0; e < total; ++e) {
                    zq[d_.order[L.panel[e]] % d_.m] += bq[e];
                }
            }
        };
    }

    void apply_transposed(const double* lambda, double* z, int k) override {
        transposed(lambda, z, k, true);
    }
    void source_transposed(const double* lambda, double* z, int k) override {
        transposed(lambda, z, k, false);
    }

    void velocity_transposed(const Vec3d* points, std::size_t m, const Vec3d* w, double* z_mu,
                             double* z_sigma) override {
        if (m == 0) {
            return;
        }
        const cpu::AdjointKernels& ak = k_.adjoint();
        std::vector<double> zm(d_.n, 0.0), zs(d_.n, 0.0), zw(d_.strips.size(), 0.0);
        if (const TreeCode* t = field_tree()) {
            const FieldPoints p = sort_points(points, m);
            std::vector<double> L(t->nodes * kTreeTerms, 0.0), SL(t->strip_nodes * kTreeTerms, 0.0);
            constexpr std::size_t kChunk = 1 << 15;  // as velocity_tree's
            const std::size_t groups = p.mpad / kTreeGroup;
            std::vector<double> ws;
            for (std::size_t g0 = 0; g0 < groups; g0 += kChunk) {
                const std::size_t g1 = std::min(groups, g0 + kChunk);
                const FieldLists l = field_lists(d_, *t, p, g0, g1);
                const InverseLists v = invert_lists(d_, *t, l, g1 - g0);
                ws.assign(3 * (g1 - g0) * kTreeGroup, 0.0);
                for (std::size_t s = g0 * kTreeGroup; s < std::min(g1 * kTreeGroup, m); ++s) {
                    const Vec3d& x = w[p.order[s]];
                    double* o = &ws[3 * (s - g0 * kTreeGroup)];
                    o[0] = x.x, o[1] = x.y, o[2] = x.z;
                }
                ak.velocity_tree(d_, *t, p, v, g0, g1, ws.data(), zm.data(), zs.data(),
                                 zw.data(), L.data(), SL.data());
            }
            std::vector<double> source(d_.n, 0.0);
            tree_moments_transposed(d_, *t, L.data(), 1, zm.data(), source.data());
            for (std::size_t j = 0; j < d_.n; ++j) {
                zs[j] -= source[j];  // the moments are the doublets' less the sources'
            }
            strip_moments_transposed(d_, *t, SL.data(), 1, zw.data());
        } else {
            std::vector<float> pts(6 * m);
            std::vector<double> ws(3 * m);
            for (std::size_t i = 0; i < m; ++i) {
                split(points[i], &pts[6 * i], &pts[6 * i + 3]);
                ws[3 * i] = w[i].x, ws[3 * i + 1] = w[i].y, ws[3 * i + 2] = w[i].z;
            }
            ak.velocity(d_, pts.data(), m, ws.data(), zm.data(), zs.data(), zw.data());
        }
        strip_strengths_transposed(d_, zw.data(), 1, zm.data());
        std::vector<double> om(d_.m), os(d_.m);
        gather_sorted_transposed(d_, zm.data(), 1, om.data());
        gather_sorted_transposed(d_, zs.data(), 1, os.data());
        for (std::size_t i = 0; i < d_.m; ++i) {
            z_mu[i] += om[i];
            z_sigma[i] += os[i];
        }
    }

    void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                  const FieldMap& map, Vec3d* v) override {
        if (m == 0) {
            return;
        }
        to_sorted(mu, 1);
        sw_.resize(d_.strips.size() + 1);
        strip_strengths(d_, s_.data(), 1, sw_.data());
        std::vector<float> sig(d_.n);
        gather_sorted(d_, sigma, 1, sig.data());
        if (const TreeCode* t = field_tree()) {
            velocity_tree(*t, points, m, sig, map, v);
            return;
        }
        std::vector<Vec3d> q(m);
        std::vector<float> pts(6 * m);
        for (std::size_t i = 0; i < m; ++i) {
            q[i] = map.to_solved(points[i]);
            split(q[i], &pts[6 * i], &pts[6 * i + 3]);
        }
        std::vector<double> g(3 * m);
        k_.velocity(d_, pts.data(), m, s_.data(), sw_.data(), sig.data(), g.data());
        for (std::size_t i = 0; i < m; ++i) {
            v[i] = map.velocity(q[i], {g[3 * i], g[3 * i + 1], g[3 * i + 2]});
        }
    }

private:
    // Field points in Morton order, in groups that share interaction lists, a chunk of groups at a
    // time (to bound the lists' memory), against the clusters of the doublet layer less those of
    // the source layer.
    void velocity_tree(const TreeCode& t, const Vec3d* points, std::size_t m,
                       const std::vector<float>& sigma, const FieldMap& map, Vec3d* v) {
        const FieldPoints p = sort_points(points, m, map);
        const std::size_t size = t.nodes * kTreeTerms;
        std::vector<float> mo(size), ms(size);
        tree_moments(d_, t, s_.data(), 1, true, mo.data(), work_);
        tree_moments(d_, t, sigma.data(), 1, false, ms.data(), work_);
        for (std::size_t i = 0; i < size; ++i) {
            mo[i] -= ms[i];
        }
        strip_moments_.resize(t.strip_nodes * kTreeTerms);
        strip_moments(d_, t, sw_.data(), 1, strip_moments_.data());
        constexpr std::size_t kChunk = 1 << 15;  // groups: a million points
        const std::size_t groups = p.mpad / kTreeGroup;
        std::vector<double> g(3 * std::min(groups, kChunk) * kTreeGroup);
        for (std::size_t g0 = 0; g0 < groups; g0 += kChunk) {
            const std::size_t g1 = std::min(groups, g0 + kChunk);
            const FieldLists l = field_lists(d_, t, p, g0, g1);
            k_.velocity_tree(d_, t, mo.data(), strip_moments_.data(), p, l, g0, g1, s_.data(),
                             sw_.data(), sigma.data(), g.data());
            parallel_for(std::min(g1 * kTreeGroup, m) - g0 * kTreeGroup, [&](std::size_t k) {
                const std::size_t s = g0 * kTreeGroup + k;
                const Vec3d q{double(p.x()[s]) + double(p.lx()[s]),
                              double(p.y()[s]) + double(p.ly()[s]),
                              double(p.z()[s]) + double(p.lz()[s])};
                v[p.order[s]] = map.velocity(q, {g[3 * k], g[3 * k + 1], g[3 * k + 2]});
            });
        }
    }

    // The tree for the flow field: the operators', else one of its own without their lists, made
    // on first use; null if dense sums were asked for.
    const TreeCode* field_tree() {
        if (tree_ || field_theta_ <= 0) {
            return tree_.get();
        }
        if (!field_tree_) {
            field_tree_ = std::make_unique<TreeCode>(make_treecode(d_, field_theta_, kTreeBasis));
        }
        return field_tree_.get();
    }

    // z = A^T lambda (doublet) or S^T lambda.
    void transposed(const double* lambda, double* z, int k, bool doublet) {
        const cpu::AdjointKernels& ak = k_.adjoint();
        const auto kk = static_cast<std::size_t>(k);
        std::vector<float> lam(kk * d_.npad);
        scatter_sorted_transposed(d_, lambda, k, lam.data());
        std::vector<double> zs(kk * d_.n, 0.0), zw(kk * d_.strips.size(), 0.0);
        if (tree_) {
            if (!inverse_) {
                inverse_ = std::make_unique<InverseLists>(
                    invert_lists(d_, *tree_, *tree_, d_.npad / kTreeGroup));
            }
            std::vector<double> L(kk * tree_->nodes * kTreeTerms, 0.0);
            if (doublet) {
                std::vector<double> SL(kk * tree_->strip_nodes * kTreeTerms, 0.0);
                ak.apply_tree(d_, *tree_, *inverse_, lam.data(), zs.data(), zw.data(), L.data(),
                              SL.data(), k);
                strip_moments_transposed(d_, *tree_, SL.data(), k, zw.data());
            } else {
                ak.source_tree(d_, *tree_, *inverse_, lam.data(), zs.data(), L.data(), k);
            }
            tree_moments_transposed(d_, *tree_, L.data(), k, doublet ? zs.data() : nullptr,
                                    doublet ? nullptr : zs.data());
        } else if (doublet) {
            ak.apply(d_, lam.data(), zs.data(), zw.data(), k);
        } else {
            ak.source(d_, lam.data(), zs.data(), k);
        }
        if (doublet) {
            strip_strengths_transposed(d_, zw.data(), k, zs.data());
        }
        gather_sorted_transposed(d_, zs.data(), k, z);
    }

    void to_sorted(const double* x, int k) {
        s_.resize(static_cast<std::size_t>(k) * d_.n);
        gather_sorted(d_, x, k, s_.data());
    }
    double field_theta_;
    const cpu::Kernels& k_;
    PanelData d_;
    std::unique_ptr<TreeCode> tree_, field_tree_;
    std::unique_ptr<InverseLists> inverse_;  // tree_'s lists turned around, made when needed
    std::unique_ptr<cpu::BlockFactors> blocks_;
    std::vector<float> s_, sw_, moments_, strip_moments_;
    std::vector<double> work_;
    std::vector<double> out_, block_buffer_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(const Geometry& geometry, const BackendOptions& options) {
    return std::make_unique<CpuBackend>(geometry, options);
}

}  // namespace potflow::detail
