// The CPU backend: float SIMD kernels on k-d-sorted panels, threaded over target batches; dense, or
// with a treecode for the far field.
#include <unistd.h>

#include <cstdlib>
#include <string>

#include "backends/cpu/cpu_kernels.hpp"
#include "core/backend.hpp"
#include "core/parallel.hpp"
#include "core/row_scale.hpp"
#include "kernels/dual.hpp"
#include "kernels/panel.hpp"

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
    [[nodiscard]] bool has_gradients() const override { return true; }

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

    // The shape derivatives, as the kernels evaluate each term (cpu_shape.cpp), and the terms the
    // kernels leave out here: each target's own panel, the target moving with it, and a thin
    // sheet's Neumann scale q (row_scale) moving with its panel. The wake direction's follows from
    // the others: the operators and the flow field turn with the geometry (the treecode's frozen
    // centres aside, at its accuracy), so the derivatives of a rotation sum to the turn of the
    // weighted velocities, sum_x x x g_x + e x g_e = sum_p v_p x w_p.
    void shape(const AdjointSeeds& seeds, ShapeGradient& out) override {
        using D9 = pf::Dual<double, 9>;
        const cpu::ShapeKernels& sk = k_.shape();
        const std::size_t n = d_.n, m = d_.m, ns = d_.strips.size();
        std::vector<float> lam(d_.npad), mu(n), sigma(n), sw(ns + 1);
        scatter_sorted_transposed(d_, seeds.lambda, 1, lam.data());
        gather_sorted(d_, seeds.mu, 1, mu.data());
        gather_sorted(d_, seeds.sigma, 1, sigma.data());
        strip_strengths(d_, mu.data(), 1, sw.data());
        cpu::ShapeSeeds base{lam.data(), mu.data(), sigma.data(), sw.data()};

        // The wake direction's derivative comes from the rotation identity, interaction by
        // interaction: turning everything about any point leaves a term unchanged, so turning all
        // but the wake direction changes a strip's term as turning that direction back would,
        // and a panel's not at all. With `moment` the sum over the strips' terms of each one's
        // derivatives' moments about a point of its own (a strip's end a, a cluster's centre) and
        // of w x v at the field's points, its derivative across e is e x moment.
        Vec3d moment{};

        // The operators.
        std::vector<double> gt(3 * m, 0.0), gq(3 * m, 0.0), gv(9 * n, 0.0), gs(6 * ns + 1, 0.0);
        std::vector<double> tq(3 * m, 0.0);
        std::vector<double> L, SL;
        std::vector<float> mo, smo;
        cpu::ShapeSeeds op = base;
        if (tree_) {
            moments_of(*tree_, mu, sigma, false, mo, smo, sw);
            op.moments = mo.data();
            op.strip_moments = smo.data();
            if (!inverse_) {
                inverse_ = std::make_unique<InverseLists>(
                    invert_lists(d_, *tree_, *tree_, d_.npad / kTreeGroup));
            }
            L.assign(tree_->nodes * kTreeTerms, 0.0);
            SL.assign(tree_->strip_nodes * kTreeTerms, 0.0);
        }
        sk.targets(d_, tree_.get(), op, gt.data(), d_.qx.empty() ? nullptr : gq.data(),
                   tq.data());
        for (std::size_t s = 0; s < m; ++s) {
            moment += Vec3d{tq[3 * s], tq[3 * s + 1], tq[3 * s + 2]};
        }
        sk.sources(d_, tree_.get(), inverse_.get(), op, gv.data(), gs.data(), L.data(),
                   SL.data());

        // The flow field at the thin sheets' centroids (all of them, as Solver's finish asks for
        // them) and at the points.
        std::vector<std::uint32_t> sheets;  // sorted positions, in their panels' order
        if (seeds.g != nullptr) {
            for (std::size_t i = 0; i < m; ++i) {
                const std::uint32_t s = d_.rank[i];
                if (!d_.reach.empty() && d_.reach[s] > 1.0f) {
                    sheets.push_back(s);
                }
            }
        }
        std::vector<Vec3d> at(sheets.size()), wt(sheets.size()), gx_sheets, gx_points;
        std::vector<std::int32_t> self(sheets.size());
        for (std::size_t k = 0; k < sheets.size(); ++k) {
            const std::uint32_t s = sheets[k];
            at[k] = target(s);
            wt[k] = seeds.g[d_.order[s]];
            self[k] = static_cast<std::int32_t>(s);
        }
        std::vector<double> Lf, SLf;
        const TreeCode* ft = (sheets.empty() && seeds.m == 0) ? nullptr : field_tree();
        if (ft != nullptr) {
            Lf.assign(ft->nodes * kTreeTerms, 0.0);
            SLf.assign(ft->strip_nodes * kTreeTerms, 0.0);
        }
        std::vector<float> fmo, fsmo;
        cpu::ShapeSeeds field = base;
        if (ft != nullptr) {
            moments_of(*ft, mu, sigma, true, fmo, fsmo, sw);
            field.moments = fmo.data();
            field.strip_moments = fsmo.data();
        }
        if (!sheets.empty()) {
            field_shape(ft, at.data(), at.size(), wt.data(), self.data(), field, gx_sheets, gv,
                        gs, Lf, SLf, moment);
        }
        if (seeds.m > 0) {
            field_shape(ft, seeds.points, seeds.m, seeds.points_g, nullptr, field, gx_points, gv,
                        gs, Lf, SLf, moment);
        }

        // The strips' ends' parts so far, of pairs: their moments about a, (b - a) x d/db.
        for (std::size_t w = 0; w < ns; ++w) {
            const StripRecord& r = d_.strips[w];
            const Vec3d l{r.l[0] + double(r.l_lo[0]), r.l[1] + double(r.l_lo[1]),
                          r.l[2] + double(r.l_lo[2])};
            moment += cross(l, Vec3d{gs[6 * w + 3], gs[6 * w + 4], gs[6 * w + 5]});
        }

        // The far field, through the moments: the operators' L weighs lambda's S sigma - A mu,
        // the field's its velocity, A mu - S sigma.
        if (tree_ && ft == tree_.get()) {
            for (std::size_t i = 0; i < L.size(); ++i) {
                L[i] -= Lf[i];
            }
            for (std::size_t i = 0; i < SL.size(); ++i) {
                SL[i] -= SLf[i];
            }
        } else if (ft != nullptr) {
            for (double& x : Lf) {
                x = -x;
            }
            for (double& x : SLf) {
                x = -x;
            }
            tree_moments_shape(d_, *ft, Lf.data(), mu.data(), sigma.data(), gv.data());
            moment += strip_moments_shape(d_, *ft, SLf.data(), sw.data(), gs.data());
        }
        if (tree_) {
            tree_moments_shape(d_, *tree_, L.data(), mu.data(), sigma.data(), gv.data());
            moment += strip_moments_shape(d_, *tree_, SL.data(), sw.data(), gs.data());
        }

        // Per sorted panel's vertices: the sources' side, each target (its panel's centroid) and
        // Neumann scale, and its own panel's terms.
        std::vector<Vec3d> grad(3 * n);
        for (std::size_t j = 0; j < 3 * n; ++j) {
            grad[j] = {gv[3 * j], gv[3 * j + 1], gv[3 * j + 2]};
        }
        for (std::size_t k = 0; k < sheets.size(); ++k) {
            for (int v = 0; v < 3; ++v) {
                grad[3 * sheets[k] + static_cast<std::size_t>(v)] += gx_sheets[k] * (1.0 / 3.0);
            }
        }
        parallel_for(m, [&](std::size_t s) {
            const std::size_t i = d_.order[s];
            const Vec3d t{gt[3 * s], gt[3 * s + 1], gt[3 * s + 2]};
            for (int v = 0; v < 3; ++v) {
                grad[3 * s + static_cast<std::size_t>(v)] += t * (1.0 / 3.0);
            }
            const bool neumann =
                !d_.qx.empty() && (d_.qx[s] != 0 || d_.qy[s] != 0 || d_.qz[s] != 0);
            const bool sheet = !d_.reach.empty() && d_.reach[s] > 1.0f;
            const double li = seeds.lambda[i], mi = seeds.mu[i], si = seeds.sigma[i];
            const Vec3d gi = seeds.g != nullptr && sheet ? seeds.g[i] : Vec3d{};
            const bool own = (li != 0 && si != 0) || dot(gi, gi) > 0;
            if (!neumann && !own) {
                return;
            }
            const Vec3d x[3] = {vertex(s, 0), vertex(s, 1), vertex(s, 2)};
            pf::V3<D9> v[3];
            for (int k = 0; k < 3; ++k) {
                v[k] = pf::make_v3(D9::variable(x[k].x, 3 * k), D9::variable(x[k].y, 3 * k + 1),
                                   D9::variable(x[k].z, 3 * k + 2));
            }
            const pf::V3<D9> c = (v[0] + v[1] + v[2]) * D9(1.0 / 3.0);
            const pf::V3<D9> area = pf::cross(v[1] - v[0], v[2] - v[0]) * D9(0.5);
            const pf::V3<D9> normal = area * pf::pf_rsqrt(pf::dot(area, area));
            D9 f(0.0);
            if (neumann) {
                const pf::V3<D9> q = row_scale(v[0], v[1], v[2]);
                const Vec3d g{gq[3 * s], gq[3 * s + 1], gq[3 * s + 2]};
                f = f + D9(g.x) * q.x + D9(g.y) * q.y + D9(g.z) * q.z;
                // Its own source's limit, 2 pi q.n; its own doublet's, q.grad Omega, is -2 pi.
                if (li != 0 && si != 0) {
                    f = f + D9(li * si * 2 * std::numbers::pi) * pf::dot(q, normal);
                }
            } else if (li != 0 && si != 0) {
                // Its own source at its centroid; its own doublet's is -2 pi.
                f = f + D9(li * si) * pf::source_doublet(c, v[0], v[1], v[2], normal, area).source;
            }
            if (dot(gi, gi) > 0) {
                // Its own doublet's velocity at its centroid (a sheet's sigma is zero).
                const pf::V3<D9> u = pf::solid_angle_grad(c, v[0], v[1], v[2]);
                f = f + D9(mi) * (D9(gi.x) * u.x + D9(gi.y) * u.y + D9(gi.z) * u.z);
            }
            for (int k = 0; k < 3; ++k) {
                grad[3 * s + static_cast<std::size_t>(k)] +=
                    Vec3d{f.d[3 * k], f.d[3 * k + 1], f.d[3 * k + 2]};
            }
        });

        // Into the geometry's order.
        for (std::size_t s = 0; s < n; ++s) {
            for (std::size_t k = 0; k < 3; ++k) {
                out.panel[3 * d_.order[s] + k] += grad[3 * s + k];
            }
        }
        for (std::size_t w = 0; w < ns; ++w) {
            out.strip[2 * d_.strip_order[w]] += {gs[6 * w], gs[6 * w + 1], gs[6 * w + 2]};
            out.strip[2 * d_.strip_order[w] + 1] += {gs[6 * w + 3], gs[6 * w + 4], gs[6 * w + 5]};
        }
        for (std::size_t p = 0; p < seeds.m; ++p) {
            out.points[p] += gx_points[p];
        }
        if (ns > 0 && seeds.direction) {
            Vec3d e{d_.dir[0], d_.dir[1], d_.dir[2]};
            out.direction += cross(e * (1 / norm(e)), moment);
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

    // Sorted target s's position, and vertex k of sorted panel s, to about 48 bits.
    [[nodiscard]] Vec3d target(std::size_t s) const {
        return {double(d_.tx[s]) + d_.lx[s], double(d_.ty[s]) + d_.ly[s],
                double(d_.tz[s]) + d_.lz[s]};
    }
    [[nodiscard]] Vec3d vertex(std::size_t s, int k) const {
        const PanelRecord& p = d_.panels[s];
        const PanelLo& lo = d_.lo[s];
        const float* o = k == 0 ? p.o0 : k == 1 ? p.o1 : p.o2;
        const float* ol = k == 0 ? lo.o0 : k == 1 ? lo.o1 : lo.o2;
        return {double(p.c[0]) + o[0] + double(ol[0]), double(p.c[1]) + o[1] + double(ol[1]),
                double(p.c[2]) + o[2] + double(ol[2])};
    }

    // Tree t's moments of the strengths: S sigma's less A mu's for the operators, the reverse for
    // the flow field (velocity_tree's), and the strips'.
    void moments_of(const TreeCode& t, const std::vector<float>& mu,
                    const std::vector<float>& sigma, bool field, std::vector<float>& mo,
                    std::vector<float>& smo, const std::vector<float>& sw) {
        const std::size_t size = t.nodes * kTreeTerms;
        std::vector<float> ms(size);
        mo.resize(size);
        tree_moments(d_, t, mu.data(), 1, true, mo.data(), work_);
        tree_moments(d_, t, sigma.data(), 1, false, ms.data(), work_);
        for (std::size_t i = 0; i < size; ++i) {
            mo[i] = field ? mo[i] - ms[i] : ms[i] - mo[i];
        }
        smo.resize(t.strip_nodes * kTreeTerms + 1);
        strip_moments(d_, t, sw.data(), 1, smo.data());
    }

    // The flow field's shape derivatives at points (in the problem solved) weighted by w, self[i]
    // the sorted panel whose centroid point i is (null: none), by tree t (dense if null): gx gets
    // the points', gv and gs gain the sources', and Lf and SLf t's clusters'.
    void field_shape(const TreeCode* t, const Vec3d* points, std::size_t count, const Vec3d* w,
                     const std::int32_t* self, const cpu::ShapeSeeds& seeds,
                     std::vector<Vec3d>& gx, std::vector<double>& gv, std::vector<double>& gs,
                     std::vector<double>& Lf, std::vector<double>& SLf, Vec3d& moment) {
        const cpu::ShapeKernels& sk = k_.shape();
        gx.assign(count, Vec3d{});
        if (t == nullptr) {
            const std::size_t pad = (count + static_cast<std::size_t>(k_.width) - 1) /
                                    static_cast<std::size_t>(k_.width) *
                                    static_cast<std::size_t>(k_.width);
            std::vector<float> xyz(6 * pad), wf(3 * pad, 0.0f);
            std::vector<std::int32_t> sf(pad, -1);
            for (std::size_t i = 0; i < pad; ++i) {
                float hi[3], lo[3];
                split(points[std::min(i, count - 1)], hi, lo);
                for (std::size_t c = 0; c < 3; ++c) {
                    xyz[c * pad + i] = hi[c];
                    xyz[(c + 3) * pad + i] = lo[c];
                }
                if (i < count) {
                    wf[i] = static_cast<float>(w[i].x);
                    wf[pad + i] = static_cast<float>(w[i].y);
                    wf[2 * pad + i] = static_cast<float>(w[i].z);
                    sf[i] = self != nullptr ? self[i] : -1;
                }
            }
            const cpu::FieldChunk f{xyz.data(), wf.data(), sf.data(), pad};
            std::vector<double> g(3 * pad, 0.0), tq(3 * pad, 0.0);
            sk.field_points(d_, nullptr, nullptr, f, seeds, g.data(), tq.data());
            for (std::size_t i = 0; i < count; ++i) {
                gx[i] = {g[3 * i], g[3 * i + 1], g[3 * i + 2]};
                moment += {tq[3 * i], tq[3 * i + 1], tq[3 * i + 2]};
            }
            sk.field_sources(d_, nullptr, nullptr, f, seeds, gv.data(), gs.data(), nullptr,
                             nullptr);
            return;
        }
        const FieldPoints p = sort_points(points, count);
        constexpr std::size_t kChunk = 1 << 15;  // as velocity_tree's
        const std::size_t groups = p.mpad / kTreeGroup;
        for (std::size_t g0 = 0; g0 < groups; g0 += kChunk) {
            const std::size_t g1 = std::min(groups, g0 + kChunk);
            const FieldLists l = field_lists(d_, *t, p, g0, g1);
            const InverseLists v = invert_lists(d_, *t, l, g1 - g0);
            const std::size_t cnt = (g1 - g0) * kTreeGroup, first = g0 * kTreeGroup;
            std::vector<float> xyz(6 * cnt), wf(3 * cnt, 0.0f);
            std::vector<std::int32_t> sf(cnt, -1);
            for (std::size_t c = 0; c < 6; ++c) {
                std::copy_n(p.xyz + c * p.mpad + first, cnt, xyz.data() + c * cnt);
            }
            const std::size_t last = std::min(first + cnt, count);
            for (std::size_t s = first; s < last; ++s) {
                const std::uint32_t o = p.order[s];
                wf[s - first] = static_cast<float>(w[o].x);
                wf[cnt + s - first] = static_cast<float>(w[o].y);
                wf[2 * cnt + s - first] = static_cast<float>(w[o].z);
                sf[s - first] = self != nullptr ? self[o] : -1;
            }
            const cpu::FieldChunk f{xyz.data(), wf.data(), sf.data(), cnt};
            std::vector<double> g(3 * cnt, 0.0), tq(3 * cnt, 0.0);
            sk.field_points(d_, t, &l, f, seeds, g.data(), tq.data());
            for (std::size_t s = first; s < last; ++s) {
                const std::size_t k = s - first;
                gx[p.order[s]] = {g[3 * k], g[3 * k + 1], g[3 * k + 2]};
                moment += {tq[3 * k], tq[3 * k + 1], tq[3 * k + 2]};
            }
            sk.field_sources(d_, t, &v, f, seeds, gv.data(), gs.data(), Lf.data(), SLf.data());
        }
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
