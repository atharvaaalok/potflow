// The potential-flow solver.
#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "potflow/mesh.hpp"

namespace potflow {

enum class Backend {
    Auto,       // the fastest for the problem: a GPU from a few thousand panels, else the CPU
    Cpu,        // SIMD and threads
    Metal,      // Apple GPUs
    Cuda,       // NVIDIA GPUs
    Reference,  // dense double-precision matrices: exact and slow, for checking the others
};

struct SolverOptions {
    Backend backend = Backend::Auto;

    // Lifting flow: shed a wake from every sharp trailing edge (Kutta condition). Off, the flow
    // has no circulation (no lift), which suits bluff bodies such as cars, buildings and boxes.
    bool wakes = true;
    // An edge sheds a wake when the angle between its two faces' normals is at least this, it is
    // convex, and both faces lie upstream of it. Wing trailing edges are about 150-180 degrees;
    // box edges are 90.
    double trailing_edge_angle = 135.0;
    // Wake direction. Unset: along each freestream (re-solving when it changes direction).
    // Set: fixed, so any number of freestream directions share one solve.
    std::optional<Vec3d> wake_direction;

    // Faces meeting at more than this angle do not share surface-gradient stencils.
    double feature_angle = 50.0;

    // Panels farther than this many panel radii from a point act as point doublets and sources
    // (fast backends only). Larger is more accurate and slower.
    double far_field = 10.0;

    // Treecode: clusters of panels smaller than this fraction of their distance act through
    // expansions, which makes large problems O(n log n). Larger is faster and less accurate.
    // Unset: 0.4 where it pays off (CPUs from 6000 panels, Apple GPUs from 5000, NVIDIA GPUs from
    // 30000); 0: every panel sums directly.
    std::optional<double> tree_theta;

    // Preconditioning: incomplete LU of the operator restricted to panels closer than this many
    // panel radii; on NVIDIA GPUs, dense blocks of panel clusters, each with the panels within
    // this many panel sizes of it. Larger takes fewer iterations but more memory and set-up time;
    // 0 turns it off. Unset: 1 on GPUs, where iterations are cheap, otherwise 2.
    std::optional<double> preconditioner_radius;

    double tolerance = 1e-6;  // relative residual of the linear solve
    int max_iterations = 500;

    bool repair_mesh = true;  // weld, clean and orient the input before solving
};

// A flight or wind condition, in the mesh's coordinates and units.
struct Conditions {
    Vec3d velocity{1, 0, 0};         // freestream velocity
    Vec3d rotation{0, 0, 0};         // body angular velocity, rad per unit time
    Vec3d reference_point{0, 0, 0};  // centre of rotation and of moments
    double density = 1.225;          // for dimensional forces; Cp does not depend on it
};

struct Result {
    std::vector<double> cp;         // pressure coefficient per face
    std::vector<Vec3d> velocity;    // surface velocity per face
    std::vector<double> potential;  // perturbation potential per face (the doublet strength)
    Vec3d force{};                  // pressure force on the body
    Vec3d moment{};                 // about the reference point
    double dynamic_pressure = 0;    // 0.5 * density * |velocity|^2
    int iterations = 0;             // linear-solver iterations
    double residual = 0;            // final relative residual
    Conditions conditions;          // what was solved for
};

struct Stats {
    std::size_t panels = 0;
    std::size_t wake_strips = 0;  // one semi-infinite strip per trailing edge
    std::size_t trailing_edges = 0;
    std::string backend;
    RepairReport repair;
};

class Solver {
public:
    explicit Solver(TriMesh mesh, SolverOptions options = {});
    ~Solver();
    Solver(Solver&&) noexcept;
    Solver& operator=(Solver&&) noexcept;

    // Solves for one condition.
    Result solve(const Conditions& conditions);

    // Solves for many conditions, sharing work: with fixed wakes (or none) every condition comes
    // from at most six solves, one per unit freestream and rotation.
    std::vector<Result> solve_all(std::span<const Conditions> conditions);

    // Velocity at points in the flow, for a result of this solver.
    std::vector<Vec3d> velocity_at(std::span<const Vec3d> points, const Result& result);

    // The mesh as solved (after repair), whose faces the per-face results follow.
    [[nodiscard]] const TriMesh& mesh() const;
    [[nodiscard]] Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace potflow
