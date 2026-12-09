#include "potflow/solver.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <string>

#include "core/backend.hpp"
#include "core/geometry.hpp"
#include "core/gmres.hpp"
#include "core/parallel.hpp"
#include "core/preconditioner.hpp"

namespace potflow {
namespace {

constexpr double kInv4Pi = 0.25 / std::numbers::pi;

}  // namespace

constexpr std::size_t kGpuMinPanels = 5000;

struct Solver::Impl {
    TriMesh mesh;
    SolverOptions options;
    RepairReport repair;

    // Built for one wake direction at a time; geometry without wakes serves every direction.
    bool built = false;
    Vec3d wake_dir{};
    detail::Geometry geo;
    std::unique_ptr<detail::Backend> backend;
    std::unique_ptr<detail::Preconditioner> preconditioner;  // the host's, built when needed
    double radius = 0;  // preconditioner radius for this backend
    // Wakes couple the surfaces strongly enough that lifting cases always need preconditioning;
    // other bodies get it once they turn out to need it (see solve_mu).
    bool needs_preconditioner = false;

    void build(const Vec3d& dir) {
        detail::WakeOptions w;
        w.direction = dir;
        w.min_angle_deg = options.trailing_edge_angle;
        w.sheets = options.thin_sheets;
        geo = detail::build_geometry(mesh, options.wakes, w, options.feature_angle);
        detail::BackendOptions bo;
        bo.far_field_ratio = options.far_field;
        bo.tree_theta = options.tree_theta;
        backend.reset();
        // Thin sheets' rows are on every backend but CUDA, so far.
        if (geo.sheet_panels > 0 && options.backend == Backend::Cuda) {
            throw std::runtime_error("potflow: thin sheets are not on the CUDA backend yet");
        }
        switch (options.backend) {
        case Backend::Reference:
            backend = detail::make_reference_backend(geo);
            break;
        case Backend::Cpu:
            backend = detail::make_cpu_backend(geo, bo);
            break;
        case Backend::Metal: {
            std::string why = "this build has no Metal backend";
#if defined(POTFLOW_HAVE_METAL)
            backend = detail::make_metal_backend(geo, bo, &why);
#endif
            if (!backend) {
                throw std::runtime_error("potflow: Metal backend unavailable: " + why);
            }
            break;
        }
        case Backend::Cuda: {
            std::string why = "this build has no CUDA backend";
#if defined(POTFLOW_HAVE_CUDA)
            backend = detail::make_cuda_backend(geo, bo, &why);
#endif
            if (!backend) {
                throw std::runtime_error("potflow: CUDA backend unavailable: " + why);
            }
            break;
        }
        case Backend::Auto:
            // Below a few thousand panels launch latency outweighs a GPU's throughput (M4 Max:
            // even at 5k panels, 2.5-4.5x faster at 13k-33k).
            if (geo.body.count() >= kGpuMinPanels) {
#if defined(POTFLOW_HAVE_CUDA)
                if (geo.sheet_panels == 0) {  // thin sheets are not on CUDA yet
                    backend = detail::make_cuda_backend(geo, bo);
                }
#endif
#if defined(POTFLOW_HAVE_METAL)
                if (!backend) {
                    backend = detail::make_metal_backend(geo, bo);
                }
#endif
            }
            if (!backend) {
                backend = detail::make_cpu_backend(geo, bo);
            }
            break;
        default:
            throw std::runtime_error("potflow: this backend is not available in this build");
        }
        // GPU iterations cost little next to a wider preconditioner's set-up (M4 Max, 37k-panel
        // wing: radius 1 takes 28 iterations instead of 21, and the first solve 117 ms instead of
        // 189; on NVIDIA GPUs the radius is the blocks' reach, src/backends/blocks.hpp). CPU
        // iterations cost more (129k-panel wing: radius 2 takes 27 iterations instead of
        // 32; 2.16 s for the first solve and 1.88 for the next instead of 2.38 and 2.33).
        const std::string name = backend->name();
        const bool gpu = name.starts_with("cuda") || name.starts_with("metal");
        radius = options.preconditioner_radius.value_or(gpu ? 1.0 : 2.0);
        preconditioner.reset();
        // Wakes couple surfaces strongly, and a sheet's condition (its normal velocity) is less
        // well conditioned than a closed body's.
        needs_preconditioner = geo.wake.count() > 0 || geo.sheet_panels > 0;
        built = true;
        wake_dir = dir;
    }

    // Whether the geometry (its wakes) depends on the freestream direction.
    [[nodiscard]] bool direction_dependent() const {
        return options.wakes && !options.wake_direction && geo.sharp_edges > 0;
    }

    // Makes the geometry right for a freestream direction.
    void prepare(const Vec3d& velocity) {
        Vec3d dir =
            options.wake_direction ? normalized(*options.wake_direction) : normalized(velocity);
        if (norm(dir) == 0) {
            dir = {1, 0, 0};
        }
        if (!built || (direction_dependent() && norm(dir - wake_dir) > 1e-9)) {
            build(dir);
        }
    }

    // Onset flow seen by the body at a body-frame point: V - w x (r - r_ref).
    static Vec3d onset(const Conditions& c, const Vec3d& r_local, const Vec3d& ref_local) {
        return c.velocity - cross(c.rotation, r_local - ref_local);
    }

    // sigma (n) <- the source strengths for a condition: minus the onset flow's normal component
    // on closed bodies; none on thin sheets.
    void sources(const Conditions& c, double* sigma) const {
        const detail::PanelSet& b = geo.body;
        const Vec3d ref = c.reference_point - geo.origin;
        for (std::size_t i = 0; i < b.count(); ++i) {
            sigma[i] = geo.is_sheet(i) ? 0.0 : -dot(b.normal[i], onset(c, b.centroid[i], ref));
        }
    }

    // Smooth closed bodies converge in a handful of iterations without preconditioning, faster than
    // building it; bodies with thin regions do not.
    static constexpr int kUnaidedIterations = 10;

    // GMRES on the backend's device if it can (with its own preconditioner), else on the host with
    // the ILU.
    std::unique_ptr<detail::Krylov> krylov(const std::vector<double>& rhs, double* mu, int k,
                                           int restart) {
        if (auto device = backend->krylov(rhs.data(), k, restart, radius)) {
            return device;
        }
        std::function<detail::BlockOperator()> make;
        if (radius > 0) {
            make = [this] {
                if (!preconditioner) {
                    preconditioner = std::make_unique<detail::Preconditioner>(geo, radius);
                }
                return detail::BlockOperator([this](const double* r, double* z, int kk) {
                    preconditioner->apply(r, z, kk);
                });
            };
        }
        return detail::make_host_krylov(
            geo.body.count(), k, restart,
            [this](const double* x, double* y, int kk) { backend->apply(x, y, kk); }, rhs.data(),
            mu, std::move(make));
    }

    // Solves A mu = S sigma for the given conditions' onset flows (all sharing the current
    // geometry), k = conditions.size() right-hand sides solved together.
    std::vector<double> solve_mu(std::span<const Conditions> conds, detail::GmresStats& stats) {
        const detail::PanelSet& b = geo.body;
        const std::size_t n = b.count();
        const auto k = static_cast<int>(conds.size());
        std::vector<double> sigma(n * conds.size()), rhs(n * conds.size()),
            mu(n * conds.size(), 0.0);
        for (std::size_t c = 0; c < conds.size(); ++c) {
            sources(conds[c], sigma.data() + c * n);
        }
        backend->source(sigma.data(), rhs.data(), k);
        // A sheet's row: its (scaled) normal velocity from the panels equals minus the onset
        // flow's, times 4 pi as the operators are.
        for (std::size_t c = 0; c < conds.size() && geo.sheet_panels > 0; ++c) {
            const Vec3d ref = conds[c].reference_point - geo.origin;
            for (std::size_t i = 0; i < n; ++i) {
                if (geo.is_sheet(i)) {
                    rhs[c * n + i] -=
                        4 * std::numbers::pi * dot(geo.sheet[i], onset(conds[c], b.centroid[i], ref));
                }
            }
        }
        detail::GmresOptions go;
        go.tolerance = options.tolerance;
        go.max_iterations = options.max_iterations;
        const std::unique_ptr<detail::Krylov> kr = krylov(rhs, mu.data(), k, go.restart);
        if (needs_preconditioner && kr->precondition()) {
            stats = detail::gmres(*kr, k, go);
        } else {
            const bool can_precondition = radius > 0;
            if (can_precondition) {
                go.max_iterations = std::min(go.max_iterations, kUnaidedIterations);
            }
            stats = detail::gmres(*kr, k, go);
            if (!stats.converged && can_precondition && stats.iterations < options.max_iterations &&
                kr->precondition()) {
                // Continue from the current iterate, preconditioned from now on.
                needs_preconditioner = true;
                go.max_iterations = options.max_iterations - stats.iterations;
                const detail::GmresStats more = detail::gmres(*kr, k, go);
                stats.iterations += more.iterations;
                stats.residual = more.residual;
                stats.converged = more.converged;
            }
        }
        kr->solution(mu.data());
        return mu;
    }

    Result finish(const Conditions& c, std::vector<double> mu, const detail::GmresStats& stats) {
        const detail::PanelSet& b = geo.body;
        const std::size_t n = b.count();
        Result r;
        r.conditions = c;
        r.iterations = stats.iterations;
        r.residual = stats.residual;
        r.cp.resize(n);
        r.velocity.resize(n);
        const bool sheets = geo.sheet_panels > 0;
        if (sheets) {
            r.cp_back.resize(n);
            r.velocity_back.resize(n);
        }
        const double v2 = dot(c.velocity, c.velocity);
        const double inv_v2 = v2 > 0 ? 1.0 / v2 : 1.0;
        r.dynamic_pressure = 0.5 * c.density * v2;
        const Vec3d ref = c.reference_point - geo.origin;
        // On a sheet the potential jumps by mu, so the tangential velocity by its gradient: each
        // side's is the mean of the two, the flow's at the sheet, plus or minus half of that.
        std::vector<Vec3d> mean(sheets ? n : 0);
        if (sheets) {
            std::vector<Vec3d> at;
            for (std::size_t i = 0; i < n; ++i) {
                if (geo.is_sheet(i)) {
                    at.push_back(b.centroid[i]);
                }
            }
            std::vector<Vec3d> grad(at.size());
            std::vector<double> sigma(n);
            sources(c, sigma.data());
            backend->velocity(at.data(), at.size(), mu.data(), sigma.data(), grad.data());
            for (std::size_t i = 0, q = 0; i < n; ++i) {
                if (geo.is_sheet(i)) {
                    mean[i] = onset(c, b.centroid[i], ref) + grad[q++] * kInv4Pi;
                }
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            Vec3d g{};
            for (std::uint32_t k = geo.grad_offset[i]; k < geo.grad_offset[i + 1]; ++k) {
                g += geo.grad_weight[k] * (mu[geo.grad_index[k]] - mu[i]);
            }
            Vec3d f;
            if (geo.is_sheet(i)) {
                g = {};
                for (std::uint32_t k = geo.sheet_grad_offset[i]; k < geo.sheet_grad_offset[i + 1];
                     ++k) {
                    g += geo.sheet_grad_weight[k] * mu[geo.sheet_grad_index[k]];
                }
                const Vec3d tangential = mean[i] - b.normal[i] * dot(mean[i], b.normal[i]);
                r.velocity[i] = tangential + g * 0.5;
                r.velocity_back[i] = tangential - g * 0.5;
                r.cp[i] = 1.0 - dot(r.velocity[i], r.velocity[i]) * inv_v2;
                r.cp_back[i] = 1.0 - dot(r.velocity_back[i], r.velocity_back[i]) * inv_v2;
                f = b.area[i] * ((r.cp_back[i] - r.cp[i]) * r.dynamic_pressure);
            } else {
                const Vec3d on = onset(c, b.centroid[i], ref);
                r.velocity[i] = on - b.normal[i] * dot(on, b.normal[i]) + g;
                r.cp[i] = 1.0 - dot(r.velocity[i], r.velocity[i]) * inv_v2;
                f = b.area[i] * (-r.cp[i] * r.dynamic_pressure);
                if (sheets) {
                    r.velocity_back[i] = r.velocity[i];
                    r.cp_back[i] = r.cp[i];
                }
            }
            r.force += f;
            r.moment += cross(b.centroid[i] - ref, f);
        }
        r.potential = std::move(mu);
        return r;
    }
};

Solver::Solver(TriMesh mesh, SolverOptions options) : impl_(std::make_unique<Impl>()) {
    impl_->options = options;
    if (options.repair_mesh) {
        impl_->repair = potflow::repair(mesh);
    }
    if (mesh.num_faces() == 0) {
        throw std::invalid_argument("potflow: the mesh has no faces");
    }
    impl_->mesh = std::move(mesh);
}

Solver::~Solver() = default;
Solver::Solver(Solver&&) noexcept = default;
Solver& Solver::operator=(Solver&&) noexcept = default;

Result Solver::solve(const Conditions& conditions) {
    return std::move(solve_all(std::span<const Conditions>(&conditions, 1)).front());
}

std::vector<Result> Solver::solve_all(std::span<const Conditions> conditions) {
    std::vector<Result> results(conditions.size());
    std::vector<bool> done(conditions.size(), false);
    for (std::size_t first = 0; first < conditions.size(); ++first) {
        if (done[first]) {
            continue;
        }
        impl_->prepare(conditions[first].velocity);
        // Conditions that share this geometry: all of them, unless the wakes follow the
        // freestream; then those streaming the same way.
        const bool any_direction = !impl_->direction_dependent();
        std::vector<std::size_t> group;
        for (std::size_t i = first; i < conditions.size(); ++i) {
            if (done[i]) {
                continue;
            }
            const Vec3d dir = normalized(conditions[i].velocity);
            if (any_direction || norm(dir - impl_->wake_dir) <= 1e-9) {
                group.push_back(i);
            }
        }
        bool rotating = false;
        for (std::size_t i : group) {
            rotating = rotating || norm(conditions[i].rotation) > 0;
        }
        const std::size_t basis = rotating ? 6 : 3;
        const std::size_t n = impl_->geo.body.count();
        detail::GmresStats stats;
        if (group.size() <= basis) {
            std::vector<Conditions> cs;
            for (std::size_t i : group) {
                cs.push_back(conditions[i]);
            }
            const std::vector<double> mu = impl_->solve_mu(cs, stats);
            for (std::size_t g = 0; g < group.size(); ++g) {
                results[group[g]] = impl_->finish(
                    conditions[group[g]],
                    std::vector<double>(mu.begin() + static_cast<std::ptrdiff_t>(g * n),
                                        mu.begin() + static_cast<std::ptrdiff_t>((g + 1) * n)),
                    stats);
            }
        } else {
            // Unit freestreams along x, y, z and unit rotations about the body-frame origin.
            std::vector<Conditions> unit(basis);
            const Vec3d axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            for (std::size_t a = 0; a < basis; ++a) {
                unit[a].velocity = a < 3 ? axes[a] : Vec3d{};
                unit[a].rotation = a < 3 ? Vec3d{} : axes[a - 3];
                unit[a].reference_point = impl_->geo.origin;
            }
            const std::vector<double> mu_unit = impl_->solve_mu(unit, stats);
            for (std::size_t i : group) {
                const Conditions& c = conditions[i];
                // Onset V - w x (r - ref) = (V + w x (ref - o)) - w x (r - o).
                const Vec3d u =
                    c.velocity + cross(c.rotation, c.reference_point - impl_->geo.origin);
                double coef[6] = {u.x, u.y, u.z, c.rotation.x, c.rotation.y, c.rotation.z};
                std::vector<double> mu(n, 0.0);
                for (std::size_t a = 0; a < basis; ++a) {
                    for (std::size_t j = 0; j < n; ++j) {
                        mu[j] += coef[a] * mu_unit[a * n + j];
                    }
                }
                results[i] = impl_->finish(c, std::move(mu), stats);
            }
        }
        for (std::size_t i : group) {
            done[i] = true;
        }
    }
    return results;
}

std::vector<Vec3d> Solver::velocity_at(std::span<const Vec3d> points, const Result& result) {
    const Conditions& c = result.conditions;
    impl_->prepare(c.velocity);
    const detail::Geometry& g = impl_->geo;
    const std::size_t n = g.body.count();
    if (result.potential.size() != n) {
        throw std::invalid_argument("potflow: result does not belong to this solver's mesh");
    }
    const Vec3d ref = c.reference_point - g.origin;
    std::vector<double> sigma(n);
    impl_->sources(c, sigma.data());
    std::vector<Vec3d> local(points.size()), grad(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        local[i] = points[i] - g.origin;
    }
    impl_->backend->velocity(local.data(), local.size(), result.potential.data(), sigma.data(),
                             grad.data());
    for (std::size_t i = 0; i < points.size(); ++i) {
        grad[i] = Impl::onset(c, local[i], ref) + grad[i] * kInv4Pi;
    }
    return grad;
}

const TriMesh& Solver::mesh() const { return impl_->mesh; }

Stats Solver::stats() const {
    Stats s;
    s.panels = impl_->mesh.num_faces();
    s.repair = impl_->repair;
    if (impl_->built) {
        s.wake_strips = impl_->geo.wake.count();
        s.trailing_edges = impl_->geo.wake.edges.size();
        s.sheet_panels = impl_->geo.sheet_panels;
        s.hole_edges = impl_->geo.hole_edges;
        s.backend = impl_->backend->name();
    }
    return s;
}

}  // namespace potflow
