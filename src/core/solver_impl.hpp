// The solver's state (Solver::Impl), shared by solver.cpp and gradient.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/backend.hpp"
#include "core/geometry.hpp"
#include "core/gmres.hpp"
#include "core/preconditioner.hpp"
#include "core/symmetry.hpp"
#include "core/trefftz.hpp"
#include "potflow/solver.hpp"

namespace potflow {

inline constexpr double kInv4Pi = 0.25 / std::numbers::pi;

inline constexpr std::size_t kGpuMinPanels = 5000;

struct Solver::Impl {
    TriMesh mesh;  // as solved: with symmetry planes, own and its mirror images
    SolverOptions options;
    RepairReport repair;
    // With symmetry planes: the mesh the results follow, and how many copies of it mesh holds
    // (its faces come first).
    TriMesh own;
    std::size_t copies = 1;
    [[nodiscard]] std::size_t own_faces() const { return mesh.num_faces() / copies; }
    // For gradients, the way back to the mesh given: its vertex count, the vertex each repaired
    // one is (empty without repair), and with symmetry planes how mesh's come from own's.
    std::size_t given_vertices = 0;
    std::vector<std::uint32_t> given;
    detail::MirrorMap mirror_map;

    // Built for one wake direction at a time; geometry without wakes serves every direction.
    bool built = false;
    Vec3d wake_dir{};
    detail::Geometry geo;
    std::unique_ptr<detail::Backend> backend;
    // For gradients on backends without them yet (gradient_backend): a CPU backend, made when
    // needed.
    std::unique_ptr<detail::Backend> adjoint_backend;
    std::unique_ptr<detail::Preconditioner> preconditioner;  // the host's, built when needed
    double radius = 0;  // preconditioner radius for this backend
    // Wakes couple the surfaces strongly enough that lifting cases always need preconditioning;
    // other bodies get it once they turn out to need it (see solve_mu).
    bool needs_preconditioner = false;

    // Compressibility. The linearized flow at Mach number M about an axis e (the wake direction),
    // beta^2 phi_ee + phi_tt = 0 with t across e, is incompressible flow about the body stretched
    // by 1/beta along e, beta = sqrt(1 - M^2), whose potential is beta phi, in the onset flow with
    // its components across e scaled by beta: then zero normal mass flux on the body,
    // (V + (beta^2 phi_e, phi_t)).n = 0, is that flow's zero normal velocity. `flow` is the
    // stretched geometry the backend works on (geo, the physical one, when mach is 0).
    double mach = 0, beta = 1;
    Vec3d axis{};
    detail::Geometry flow;

    // Warm starts for adjoint solves: the last one's solutions (k systems of unknowns() values),
    // and those of the solver this one was moved from (Solver::moved), from which this one's
    // start when they hold as many systems. Solves start from zero, so that their results are
    // functions of the mesh and the conditions alone: from another design's solution GMRES stops
    // at the same residual with 4-8 times the error (in a wing's induced drag), and the error
    // depends on where it started, which an optimizer's line search sees as noise.
    struct Adjoints {
        std::vector<double> lambda;
        std::size_t k = 0;
    };
    Adjoints last, inherited;
    [[nodiscard]] const detail::Geometry& solving() const { return mach > 0 ? flow : geo; }

    void build(const Vec3d& dir) {
        detail::WakeOptions w;
        w.direction = dir;
        w.min_angle_deg = options.trailing_edge_angle;
        w.sheets = options.thin_sheets;
        geo = detail::build_geometry(mesh, options.wakes, w, options.feature_angle);
        geo.copies = copies;
        backend.reset();
        adjoint_backend.reset();
        preconditioner.reset();
        mach = 0, beta = 1;
        flow = {};
        // Wakes couple surfaces strongly, and a sheet's condition (its normal velocity) is less
        // well conditioned than a closed body's.
        needs_preconditioner = geo.wake.count() > 0 || geo.sheet_panels > 0;
        built = true;
        wake_dir = dir;
    }

    [[nodiscard]] detail::BackendOptions backend_options() const {
        detail::BackendOptions bo;
        bo.far_field_ratio = options.far_field;
        bo.tree_theta = options.tree_theta;
        return bo;
    }

    // The backend for the geometry solved.
    void make_backend() {
        const detail::Geometry& g = solving();
        const detail::BackendOptions bo = backend_options();
        switch (options.backend) {
        case Backend::Reference:
            backend = detail::make_reference_backend(g);
            break;
        case Backend::Cpu:
            backend = detail::make_cpu_backend(g, bo);
            break;
        case Backend::Metal: {
            std::string why = "this build has no Metal backend";
#if defined(POTFLOW_HAVE_METAL)
            backend = detail::make_metal_backend(g, bo, &why);
#endif
            if (!backend) {
                throw std::runtime_error("potflow: Metal backend unavailable: " + why);
            }
            break;
        }
        case Backend::Cuda: {
            std::string why = "this build has no CUDA backend";
#if defined(POTFLOW_HAVE_CUDA)
            backend = detail::make_cuda_backend(g, bo, &why);
#endif
            if (!backend) {
                throw std::runtime_error("potflow: CUDA backend unavailable: " + why);
            }
            break;
        }
        case Backend::Auto:
            // Below a few thousand panels launch latency outweighs a GPU's throughput (M4 Max:
            // even at 5k panels, 2.5-4.5x faster at 13k-33k).
            if (g.body.count() >= kGpuMinPanels) {
#if defined(POTFLOW_HAVE_CUDA)
                backend = detail::make_cuda_backend(g, bo);
#endif
#if defined(POTFLOW_HAVE_METAL)
                if (!backend) {
                    backend = detail::make_metal_backend(g, bo);
                }
#endif
            }
            if (!backend) {
                backend = detail::make_cpu_backend(g, bo);
            }
            break;
        default:
            throw std::runtime_error("potflow: this backend is not available in this build");
        }
        // The fast backends' radius is their blocks' reach (src/backends/blocks.hpp). The
        // reference backend's is the ILU's, which takes more iterations at 1 (129k-panel wing:
        // 32 against 27 at 2).
        const std::string name = backend->name();
        const bool blocks = !name.starts_with("reference");
        radius = options.preconditioner_radius.value_or(blocks ? 1.0 : 2.0);
    }

    // The backend gradients take the flow field's transpose and shape derivatives from: the
    // solver's own, or (GPUs, for now) a CPU backend for the same geometry, which discretizes it
    // alike; and the ones their adjoint solve's operators and the operators' shape derivatives
    // come from, the solver's own where it has them.
    detail::Backend& adjoint_operators() {
        return backend->has_adjoint_operators() ? *backend : gradient_backend();
    }
    detail::Backend& operator_shapes() {
        return backend->has_operator_shapes() ? *backend : gradient_backend();
    }
    detail::Backend& gradient_backend() {
        if (backend->has_gradients()) {
            return *backend;
        }
        if (!adjoint_backend) {
            adjoint_backend = detail::make_cpu_backend(solving(), backend_options());
        }
        return *adjoint_backend;
    }

    // Whether the geometry (its wakes) depends on the freestream direction.
    [[nodiscard]] bool direction_dependent() const {
        return options.wakes && !options.wake_direction && geo.sharp_edges > 0;
    }

    // The direction wakes stream along, and compressibility's axis, for a freestream.
    [[nodiscard]] Vec3d direction(const Vec3d& velocity) const {
        const Vec3d dir =
            options.wake_direction ? normalized(*options.wake_direction) : normalized(velocity);
        return norm(dir) == 0 ? Vec3d{1, 0, 0} : dir;
    }

    // Whether the problem as made serves a condition.
    [[nodiscard]] bool serves(const Conditions& c) const {
        const Vec3d dir = direction(c.velocity);
        return built && c.mach == mach &&
               (!direction_dependent() || norm(dir - wake_dir) <= 1e-9) &&
               (mach == 0 || norm(dir - axis) <= 1e-9);
    }

    // Makes the geometry right for a freestream direction, and with `solving` the problem solved
    // (for a Mach number) and the backend.
    void prepare(const Vec3d& velocity, double m, bool solving = true) {
        if (!(m >= 0 && m < 1)) {
            throw std::invalid_argument("potflow: the Mach number must be at least 0 and below 1");
        }
        const Vec3d dir = direction(velocity);
        if (!built || (direction_dependent() && norm(dir - wake_dir) > 1e-9)) {
            build(dir);
        }
        if (solving && (m != mach || (m > 0 && norm(dir - axis) > 1e-9))) {
            backend.reset();
            adjoint_backend.reset();
            preconditioner.reset();
            mach = m;
            beta = std::sqrt(1 - m * m);
            axis = dir;
            flow = m > 0 ? detail::stretched(geo, axis, 1 / beta) : detail::Geometry{};
        }
        if (solving && !backend) {
            make_backend();
        }
    }

    // Onset flow seen by the body at a body-frame point: V - w x (r - r_ref).
    static Vec3d onset(const Conditions& c, const Vec3d& r_local, const Vec3d& ref_local) {
        return c.velocity - cross(c.rotation, r_local - ref_local);
    }

    // A velocity of the physical flow in the problem solved: components across the axis times beta.
    [[nodiscard]] Vec3d to_solved(const Vec3d& v) const {
        return mach > 0 ? v * beta + axis * ((1 - beta) * dot(v, axis)) : v;
    }
    // A point of the physical flow in the problem solved: stretched by 1/beta along the axis.
    [[nodiscard]] Vec3d to_solved_point(const Vec3d& p) const {
        return mach > 0 ? p + axis * ((1 / beta - 1) * dot(p, axis)) : p;
    }
    // A perturbation velocity of the problem solved in the physical flow: grad(Phi / beta) with
    // Phi's derivative along the axis taken over the stretched length, so divided by beta^2 along
    // the axis and by beta across it.
    [[nodiscard]] Vec3d to_physical(const Vec3d& g) const {
        return mach > 0 ? (g + axis * ((1 / beta - 1) * dot(g, axis))) / beta : g;
    }

    // velocity_at's points and velocities for a condition, as the backends take them: a point p of
    // the body's frame at q = to_solved_point(p - origin), its velocity the onset flow there plus
    // to_physical(g / (4 pi)). Columns: the images of the unit vectors.
    [[nodiscard]] detail::FieldMap field_map(const Conditions& c) const {
        detail::FieldMap f;
        const auto put = [](double* m, std::size_t k, const Vec3d& v) {
            m[k] = v.x, m[3 + k] = v.y, m[6 + k] = v.z;
        };
        const Vec3d unit[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        for (std::size_t k = 0; k < 3; ++k) {
            put(f.a, k, to_solved_point(unit[k]));
            // The onset's part -w x r, with r = p - origin from q: stretched back along the axis.
            const Vec3d r = mach > 0 ? unit[k] + axis * ((beta - 1) * dot(unit[k], axis)) : unit[k];
            put(f.c, k, cross(r, c.rotation));
            put(f.e, k, to_physical(unit[k]) * kInv4Pi);
        }
        const Vec3d b = to_solved_point(geo.origin * -1.0);
        const Vec3d d = c.velocity + cross(c.rotation, c.reference_point - geo.origin);
        f.b[0] = b.x, f.b[1] = b.y, f.b[2] = b.z;
        f.d[0] = d.x, f.d[1] = d.y, f.d[2] = d.z;
        return f;
    }

    // The onset flow at panel i's centroid, in the problem solved.
    [[nodiscard]] Vec3d panel_onset(const Conditions& c, std::size_t i, const Vec3d& ref) const {
        return to_solved(onset(c, geo.body.centroid[i], ref));
    }

    // sigma (unknowns) <- the source strengths for a condition in the problem solved: minus the
    // onset flow's normal component on closed bodies; none on thin sheets.
    void sources(const Conditions& c, double* sigma) const {
        const detail::Geometry& s = solving();
        const Vec3d ref = c.reference_point - geo.origin;
        for (std::size_t i = 0; i < s.unknowns(); ++i) {
            sigma[i] = s.is_sheet(i) ? 0.0 : -dot(s.body.normal[i], panel_onset(c, i, ref));
        }
    }

    // Pressure coefficient where the speed is sqrt(q2) times the freestream's: Bernoulli's, or in
    // compressible flow the isentropic relation for air (gamma = 1.4), down to vacuum:
    // Cp = 2 / (gamma M^2) ((1 + (gamma - 1) / 2 M^2 (1 - q2))^(gamma / (gamma - 1)) - 1).
    [[nodiscard]] double pressure(double q2) const {
        if (mach == 0) {
            return 1 - q2;
        }
        const double m2 = mach * mach;
        const double t = std::max(0.0, 1 + 0.2 * m2 * (1 - q2));
        return (t * t * t * std::sqrt(t) - 1) / (0.7 * m2);
    }
    // The q2 above which the flow is supersonic, where M^2 q2 = 1 + (gamma - 1) / 2 M^2 (1 - q2)
    // (the local speed of sound); infinite for incompressible flow.
    [[nodiscard]] double sonic_q2() const {
        const double m2 = mach * mach;
        return mach > 0 ? (1 + 0.2 * m2) / (1.2 * m2) : std::numeric_limits<double>::infinity();
    }

    // Smooth closed bodies converge in a handful of iterations without preconditioning, faster than
    // building it; bodies with thin regions do not.
    static constexpr int kUnaidedIterations = 10;

    // GMRES on the backend's device if it can (with its own preconditioner), else on the host with
    // the backend's preconditioner or, if it has none, the ILU.
    std::unique_ptr<detail::Krylov> krylov(const std::vector<double>& rhs, double* mu, int k,
                                           int restart) {
        if (auto device = backend->krylov(rhs.data(), k, restart, radius)) {
            return device;
        }
        std::function<detail::BlockOperator()> make;
        if (radius > 0) {
            make = [this] {
                if (detail::BlockOperator m = backend->preconditioner(radius)) {
                    return m;
                }
                if (!preconditioner) {
                    preconditioner = std::make_unique<detail::Preconditioner>(solving(), radius);
                }
                return detail::BlockOperator([this](const double* r, double* z, int kk) {
                    preconditioner->apply(r, z, kk);
                });
            };
        }
        return detail::make_host_krylov(
            geo.unknowns(), k, restart,
            [this](const double* x, double* y, int kk) { backend->apply(x, y, kk); }, rhs.data(),
            mu, std::move(make));
    }

    // Solves A mu = S sigma for the given conditions' onset flows (all sharing the current
    // geometry), k = conditions.size() right-hand sides solved together.
    std::vector<double> solve_mu(std::span<const Conditions> conds, detail::GmresStats& stats) {
        const std::size_t n = geo.unknowns();
        const auto k = static_cast<int>(conds.size());
        std::vector<double> sigma(n * conds.size()), rhs(n * conds.size()),
            mu(n * conds.size(), 0.0);
        for (std::size_t c = 0; c < conds.size(); ++c) {
            sources(conds[c], sigma.data() + c * n);
        }
        backend->source(sigma.data(), rhs.data(), k);
        // A sheet's row: its (scaled) normal velocity from the panels equals minus the onset
        // flow's, times 4 pi as the operators are.
        const detail::Geometry& s = solving();
        for (std::size_t c = 0; c < conds.size() && s.sheet_panels > 0; ++c) {
            const Vec3d ref = conds[c].reference_point - geo.origin;
            for (std::size_t i = 0; i < n; ++i) {
                if (s.is_sheet(i)) {
                    rhs[c * n + i] -=
                        4 * std::numbers::pi * dot(s.sheet[i], panel_onset(conds[c], i, ref));
                }
            }
        }
        const std::unique_ptr<detail::Krylov> kr =
            krylov(rhs, mu.data(), k, detail::GmresOptions{}.restart);
        stats = run(*kr, k);
        kr->solution(mu.data());
        return mu;
    }

    // GMRES for k systems, preconditioned if they need it (once they turn out to).
    detail::GmresStats run(detail::Krylov& kr, int k) {
        detail::GmresOptions go;
        go.tolerance = options.tolerance;
        go.max_iterations = options.max_iterations;
        if (needs_preconditioner && kr.precondition()) {
            return detail::gmres(kr, k, go);
        }
        const bool can_precondition = radius > 0;
        if (can_precondition) {
            go.max_iterations = std::min(go.max_iterations, kUnaidedIterations);
        }
        detail::GmresStats stats = detail::gmres(kr, k, go);
        if (!stats.converged && can_precondition && stats.iterations < options.max_iterations &&
            kr.precondition()) {
            // Continue from the current iterate, preconditioned from now on.
            needs_preconditioner = true;
            go.max_iterations = options.max_iterations - stats.iterations;
            const detail::GmresStats more = detail::gmres(kr, k, go);
            stats.iterations += more.iterations;
            stats.residual = more.residual;
            stats.converged = more.converged;
        }
        return stats;
    }

    // The gradients (gradient.cpp) for results whose conditions the problem as made serves.
    void gradients(std::span<const Result* const> results,
                   std::span<const Cotangents* const> cotangents, std::span<Gradient* const> out);

    // The results for a solution mu of the problem solved; induced: if wanted, the velocity the
    // singularities induce at thin sheets' panels in the problem solved (zero elsewhere).
    Result finish(const Conditions& c, std::vector<double> mu, const detail::GmresStats& stats,
                  std::vector<Vec3d>* induced = nullptr) {
        const detail::PanelSet& b = geo.body;
        const std::size_t n = geo.unknowns();  // the rest are mirror images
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
                    at.push_back(solving().body.centroid[i]);
                }
            }
            std::vector<Vec3d> grad(at.size());
            std::vector<double> sigma(n);
            sources(c, sigma.data());
            backend->velocity(at.data(), at.size(), mu.data(), sigma.data(), {}, grad.data());
            if (induced != nullptr) {
                induced->assign(n, Vec3d{});
            }
            for (std::size_t i = 0, q = 0; i < n; ++i) {
                if (geo.is_sheet(i)) {
                    const Vec3d x = grad[q++] * kInv4Pi;
                    mean[i] = onset(c, b.centroid[i], ref) + to_physical(x);
                    if (induced != nullptr) {
                        (*induced)[i] = x;
                    }
                }
            }
        }
        // The physical perturbation potential, on the physical surface, and on the mirror images
        // as on their originals (the stencils reach across symmetry planes).
        if (mach > 0) {
            for (double& m : mu) {
                m /= beta;
            }
        }
        mu.resize(b.count());
        for (std::size_t j = n; j < b.count(); ++j) {
            mu[j] = mu[j % n];
        }
        r.induced_drag = detail::induced_drag(geo.wake, mu, c.density) /
                         static_cast<double>(geo.copies);
        const double sonic = sonic_q2();
        double area = 0, supersonic = 0;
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
                const double q2 = dot(r.velocity[i], r.velocity[i]) * inv_v2;
                const double q2_back = dot(r.velocity_back[i], r.velocity_back[i]) * inv_v2;
                r.cp[i] = pressure(q2);
                r.cp_back[i] = pressure(q2_back);
                const double a = norm(b.area[i]);
                area += 2 * a;
                supersonic += a * ((q2 > sonic ? 1.0 : 0.0) + (q2_back > sonic ? 1.0 : 0.0));
                f = b.area[i] * ((r.cp_back[i] - r.cp[i]) * r.dynamic_pressure);
            } else {
                const Vec3d on = onset(c, b.centroid[i], ref);
                r.velocity[i] = on - b.normal[i] * dot(on, b.normal[i]) + g;
                const double q2 = dot(r.velocity[i], r.velocity[i]) * inv_v2;
                r.cp[i] = pressure(q2);
                const double a = norm(b.area[i]);
                area += a;
                supersonic += q2 > sonic ? a : 0.0;
                f = b.area[i] * (-r.cp[i] * r.dynamic_pressure);
                if (sheets) {
                    r.velocity_back[i] = r.velocity[i];
                    r.cp_back[i] = r.cp[i];
                }
            }
            r.force += f;
            r.moment += cross(b.centroid[i] - ref, f);
        }
        r.supersonic_fraction = area > 0 ? supersonic / area : 0.0;
        mu.resize(n);
        r.potential = std::move(mu);
        return r;
    }
};

}  // namespace potflow
