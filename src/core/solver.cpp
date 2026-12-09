#include "potflow/solver.hpp"

#include <algorithm>
#include <cmath>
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
// The CPU treecode's default opening angle and the size from which it pays off (M4 Max, solves:
// 2.2 times as fast at 6.4k panels, 3.9 at 37k, 9.3 at 129k; about even at 5k).
constexpr double kTreeTheta = 0.4;
constexpr std::size_t kTreeMinPanels = 6000;

struct Solver::Impl {
    TriMesh mesh;
    SolverOptions options;
    RepairReport repair;

    // Built for one wake direction at a time; geometry without wakes serves every direction.
    bool built = false;
    Vec3d wake_dir{};
    detail::Geometry geo;
    std::unique_ptr<detail::Backend> backend;
    std::unique_ptr<detail::Preconditioner> preconditioner;
    double radius = 0;  // preconditioner radius for this backend

    void build(const Vec3d& dir) {
        detail::WakeOptions w;
        w.direction = dir;
        w.min_angle_deg = options.trailing_edge_angle;
        geo = detail::build_geometry(mesh, options.wakes, w, options.feature_angle);
        detail::BackendOptions bo;
        bo.far_field_ratio = options.far_field;
        bo.tree_theta = options.tree_theta.value_or(
            geo.body.count() >= kTreeMinPanels ? kTreeTheta : 0.0);
        backend.reset();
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
                backend = detail::make_cuda_backend(geo, bo);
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
        // GPU and treecode iterations cost little next to a large preconditioner's set-up (L40S,
        // 37k-panel wing: radius 1 takes 28 iterations instead of 21 but solves in 240 ms instead
        // of 755; M4 Max treecode: 488 ms instead of 627).
        const std::string name = backend->name();
        const bool cheap = name.starts_with("cuda") || name.starts_with("metal") ||
                           name.ends_with("-tree");
        radius = options.preconditioner_radius.value_or(cheap ? 1.0 : 2.0);
        // Wakes couple the surfaces strongly enough that lifting cases always need preconditioning;
        // other bodies get it only if they turn out to need it (see solve_mu).
        preconditioner.reset();
        if (radius > 0 && geo.wake.count() > 0) {
            make_preconditioner();
        }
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

    // Solves A mu = S sigma for the given conditions' onset flows (all sharing the current
    // geometry), k = conditions.size() right-hand sides solved together.
    void make_preconditioner() {
        preconditioner = std::make_unique<detail::Preconditioner>(geo, radius);
    }

    // Smooth closed bodies converge in a handful of iterations without preconditioning, faster than
    // building it; bodies with thin regions do not.
    static constexpr int kUnaidedIterations = 10;

    std::vector<double> solve_mu(std::span<const Conditions> conds, detail::GmresStats& stats) {
        const detail::PanelSet& b = geo.body;
        const std::size_t n = b.count();
        const auto k = static_cast<int>(conds.size());
        std::vector<double> sigma(n * conds.size()), rhs(n * conds.size()),
            mu(n * conds.size(), 0.0);
        for (std::size_t c = 0; c < conds.size(); ++c) {
            const Vec3d ref = conds[c].reference_point - geo.origin;
            for (std::size_t i = 0; i < n; ++i) {
                sigma[c * n + i] = -dot(b.normal[i], onset(conds[c], b.centroid[i], ref));
            }
        }
        backend->source(sigma.data(), rhs.data(), k);
        const detail::BlockOperator apply = [this](const double* x, double* y, int kk) {
            backend->apply(x, y, kk);
        };
        const detail::BlockOperator precondition = [this](const double* r, double* z, int kk) {
            preconditioner->apply(r, z, kk);
        };
        detail::GmresOptions go;
        go.tolerance = options.tolerance;
        go.max_iterations = options.max_iterations;
        if (preconditioner) {
            stats = detail::gmres(n, k, apply, rhs.data(), mu.data(), go, precondition);
            return mu;
        }
        const bool can_precondition = radius > 0;
        if (can_precondition) {
            go.max_iterations = std::min(go.max_iterations, kUnaidedIterations);
        }
        stats = detail::gmres(n, k, apply, rhs.data(), mu.data(), go);
        if (!stats.converged && can_precondition && stats.iterations < options.max_iterations) {
            // Continue from the current iterate, preconditioned from now on.
            make_preconditioner();
            go.max_iterations = options.max_iterations - stats.iterations;
            const detail::GmresStats more =
                detail::gmres(n, k, apply, rhs.data(), mu.data(), go, precondition);
            stats.iterations += more.iterations;
            stats.residual = more.residual;
            stats.converged = more.converged;
        }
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
        const double v2 = dot(c.velocity, c.velocity);
        const double inv_v2 = v2 > 0 ? 1.0 / v2 : 1.0;
        r.dynamic_pressure = 0.5 * c.density * v2;
        const Vec3d ref = c.reference_point - geo.origin;
        for (std::size_t i = 0; i < n; ++i) {
            Vec3d g{};
            for (std::uint32_t k = geo.grad_offset[i]; k < geo.grad_offset[i + 1]; ++k) {
                g += geo.grad_weight[k] * (mu[geo.grad_index[k]] - mu[i]);
            }
            const Vec3d on = onset(c, b.centroid[i], ref);
            const Vec3d vel = on - b.normal[i] * dot(on, b.normal[i]) + g;
            r.velocity[i] = vel;
            r.cp[i] = 1.0 - dot(vel, vel) * inv_v2;
            const Vec3d f = b.area[i] * (-r.cp[i] * r.dynamic_pressure);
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
    for (std::size_t i = 0; i < n; ++i) {
        sigma[i] = -dot(g.body.normal[i], Impl::onset(c, g.body.centroid[i], ref));
    }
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
        s.backend = impl_->backend->name();
    }
    return s;
}

}  // namespace potflow
