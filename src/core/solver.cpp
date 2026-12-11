#include "potflow/solver.hpp"

#include <stdexcept>
#include <string>

#include "core/mesh_quality.hpp"
#include "core/mesh_repair.hpp"
#include "core/solver_impl.hpp"

namespace potflow {

Solver::Solver(TriMesh mesh, SolverOptions options) : impl_(std::make_unique<Impl>()) {
    impl_->options = options;
    impl_->given_vertices = mesh.vertices.size();
    if (options.repair_mesh) {
        impl_->repair = detail::repair(mesh, {}, impl_->given);
    }
    if (mesh.num_faces() == 0) {
        throw std::invalid_argument("potflow: the mesh has no faces");
    }
    if (!options.symmetry_planes.empty()) {
        if (options.wake_direction) {
            Conditions along;
            along.velocity = *options.wake_direction;
            if (!detail::symmetric(along, options.symmetry_planes)) {
                throw std::invalid_argument(
                    "potflow: the wake direction must lie along the symmetry planes");
            }
        }
        detail::Mirrored m = detail::mirror(mesh, options.symmetry_planes);
        impl_->own = std::move(m.own);
        impl_->copies = m.copies;
        impl_->mirror_map = std::move(m.map);
        mesh = std::move(m.all);
    }
    impl_->mesh = std::move(mesh);
}

Solver Solver::moved(std::span<const Vec3d> vertices) const {
    const Impl& p = *impl_;
    if (vertices.size() != p.given_vertices) {
        throw std::invalid_argument(
            "potflow: moved takes a position for each vertex of the solver's mesh");
    }
    // The mesh as this solver repaired it (and with symmetry planes, as it mirrored it: vertices
    // on a plane moved onto it, faces on one left out), at the new positions.
    const TriMesh& repaired = p.copies > 1 ? p.own : p.mesh;
    TriMesh mesh;
    mesh.faces = repaired.faces;
    mesh.vertices.resize(repaired.vertices.size());
    for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
        mesh.vertices[v] = vertices[p.given.empty() ? v : p.given[v]];
    }
    SolverOptions options = p.options;
    options.repair_mesh = false;
    Solver s(std::move(mesh), options);
    Impl& q = *s.impl_;
    q.options.repair_mesh = p.options.repair_mesh;
    q.repair = p.repair;
    q.given = p.given;
    q.given_vertices = p.given_vertices;
    return s;
}

Solver::~Solver() = default;
Solver::Solver(Solver&&) noexcept = default;
Solver& Solver::operator=(Solver&&) noexcept = default;

void Solver::prepare(const Vec3d& freestream) { impl_->prepare(freestream, 0, false); }

Result Solver::solve(const Conditions& conditions) {
    return std::move(solve_all(std::span<const Conditions>(&conditions, 1)).front());
}

std::vector<Result> Solver::solve_all(std::span<const Conditions> conditions) {
    for (const Conditions& c : conditions) {
        if (!detail::symmetric(c, impl_->options.symmetry_planes)) {
            throw std::invalid_argument(
                "potflow: with symmetry planes the flow must be symmetric about them: the "
                "freestream along each plane and the rotation about its normal");
        }
    }
    std::vector<Result> results(conditions.size());
    std::vector<bool> done(conditions.size(), false);
    for (std::size_t first = 0; first < conditions.size(); ++first) {
        if (done[first]) {
            continue;
        }
        impl_->prepare(conditions[first].velocity, conditions[first].mach);
        // Conditions that share this problem: all of them, unless the wakes or the compressibility
        // correction follow the freestream (then those streaming the same way), at one Mach number.
        std::vector<std::size_t> group;
        for (std::size_t i = first; i < conditions.size(); ++i) {
            if (!done[i] && impl_->serves(conditions[i])) {
                group.push_back(i);
            }
        }
        bool rotating = false;
        for (std::size_t i : group) {
            rotating = rotating || norm(conditions[i].rotation) > 0;
        }
        const std::size_t basis = rotating ? 6 : 3;
        const std::size_t n = impl_->geo.unknowns();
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
                unit[a].mach = impl_->mach;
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
    impl_->prepare(c.velocity, c.mach);
    const detail::Geometry& g = impl_->geo;
    const std::size_t n = g.unknowns();
    if (result.potential.size() != n) {
        throw std::invalid_argument("potflow: result does not belong to this solver's mesh");
    }
    std::vector<double> sigma(n);
    impl_->sources(c, sigma.data());
    // The potential of the problem solved: beta times the physical one.
    std::vector<double> mu;
    if (impl_->mach > 0) {
        mu.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            mu[i] = result.potential[i] * impl_->beta;
        }
    }
    std::vector<Vec3d> v(points.size());
    impl_->backend->velocity(points.data(), points.size(),
                             mu.empty() ? result.potential.data() : mu.data(), sigma.data(),
                             impl_->field_map(c), v.data());
    return v;
}

const TriMesh& Solver::mesh() const { return impl_->copies > 1 ? impl_->own : impl_->mesh; }

Stats Solver::stats() const {
    Stats s;
    const std::size_t own = impl_->own_faces();
    s.panels = own;
    s.repair = impl_->repair;
    s.oversized_area = detail::oversized_area(impl_->mesh, own);  // ~1 ms per 100k panels
    if (impl_->built) {
        // The mesh's own: strips and trailing edges at its panels (once for those it shares with
        // an image, across a plane), its sheets' panels, and its share of the holes.
        const detail::Geometry& g = impl_->geo;
        const auto mine = [&](std::size_t i) {
            return g.wake.upper[i] < own ||
                   (g.wake.lower[i] != detail::kNoPanel && g.wake.lower[i] < own);
        };
        for (std::size_t i = 0; i < g.wake.count(); ++i) {
            s.wake_strips += mine(i) ? 1 : 0;
            s.trailing_edges += i < g.wake.edges.size() && mine(i) ? 1 : 0;
        }
        for (std::size_t i = 0; i < own; ++i) {
            s.sheet_panels += g.is_sheet(i) ? 1 : 0;
        }
        s.hole_edges = g.hole_edges / impl_->copies;
        s.backend = impl_->backend ? impl_->backend->name() : "";
        // The host's ILU stands in for the backend's blocks where these would not fit.
        s.preconditioner = !impl_->preconditioned  ? "none"
                           : impl_->preconditioner ? "ILU"
                                                   : "blocks";
    }
    return s;
}

std::string build_info() {
    std::string s = "potflow " POTFLOW_VERSION;
#if defined(__clang__)
    s += ", Clang " __clang_version__;
#elif defined(__GNUC__)
    s += ", GCC " __VERSION__;
#elif defined(_MSC_VER)
    s += ", MSVC " + std::to_string(_MSC_VER);
#endif
#if defined(_LIBCPP_VERSION)
    s += ", libc++ " + std::to_string(_LIBCPP_VERSION);
#elif defined(__GLIBCXX__)
    s += ", libstdc++ " + std::to_string(__GLIBCXX__);
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    s += ", arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    s += ", x86-64";
#endif
#if defined(__APPLE__)
    s += " macOS";
#elif defined(__linux__)
    s += " Linux";
#elif defined(_WIN32)
    s += " Windows";
#endif
    s += ", backends: reference cpu";
#if defined(POTFLOW_HAVE_METAL)
    s += " metal";
#endif
#if defined(POTFLOW_HAVE_CUDA)
    s += " cuda";
#endif
    return s;
}

}  // namespace potflow
