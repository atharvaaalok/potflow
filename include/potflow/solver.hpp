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

// The plane through `point` at right angles to `normal`.
struct Plane {
    Vec3d point{0, 0, 0};
    Vec3d normal{0, 0, 1};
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
    // Set: fixed, so any number of freestream directions share one solve; also the axis of
    // compressible conditions' correction (see Conditions::mach), which is then approximate by
    // second order in the freestream's angle to it.
    std::optional<Vec3d> wake_direction;

    // Symmetry planes, up to three at right angles to one another: the flow is its own mirror
    // image across each, as if the plane were a wall, so a plane stands for a model's other half
    // (a half aircraft and its centre plane) or for the ground (a car, a building). The mesh lies
    // on one side of each; faces on a plane are left out, and open edges on it close against the
    // mirror image (a building needs no floor). Conditions must be symmetric: freestream along
    // each plane, rotation about its normal. Only the mesh's own panels are unknowns, each
    // standing for its images too, so a half model solves in about half the whole one's time.
    std::vector<Plane> symmetry_planes;

    // Faces meeting at more than this angle do not share surface-gradient stencils.
    double feature_angle = 50.0;

    // Open pieces of the mesh (with edges only one face uses: a sail, a plate, a wing modelled as
    // a surface) are thin sheets of zero thickness, with flow on both sides, and shed wakes from
    // their edges that face downstream. Off, they are taken as closed bodies with holes.
    bool thin_sheets = true;

    // Panels farther than this many panel radii from a point act as point doublets and sources
    // (fast backends only). Larger is more accurate and slower.
    double far_field = 10.0;

    // Treecode: clusters of panels smaller than this fraction of their distance act through
    // expansions, which makes large problems O(n log n). Larger is faster and less accurate.
    // Unset: 0.4 where it pays off: in solves from 6000 panels on every backend, so that all solve
    // the same discrete problem; in velocity_at, whose points far outnumber the panels, at any
    // size. 0: every panel sums directly.
    std::optional<double> tree_theta;

    // Preconditioning: dense blocks of clusters of panels, each with the panels within this many
    // panel sizes of it; for the reference backend (and the others where the blocks would not fit
    // in memory), incomplete LU of the operator restricted to panels closer than this many panel
    // radii. Larger takes fewer iterations but more memory and set-up time; 0 turns it off.
    // Unset: 1, or 2 for the reference backend.
    std::optional<double> preconditioner_radius;

    double tolerance = 1e-6;   // relative residual of the linear solve
    int max_iterations = 500;  // a solve that reaches it stops, with Result::converged false

    bool repair_mesh = true;  // weld, clean and orient the input before solving
};

// A flight or wind condition, in the mesh's coordinates and units.
struct Conditions {
    Vec3d velocity{1, 0, 0};         // freestream velocity
    Vec3d rotation{0, 0, 0};         // body angular velocity, rad per unit time
    Vec3d reference_point{0, 0, 0};  // centre of rotation and of moments
    double density = 1.225;          // for dimensional forces; Cp does not depend on it
    // Freestream Mach number, below 1. Above 0, subsonic compressibility: the linearized
    // (Prandtl-Glauert) flow, solved as incompressible flow about the body stretched along the
    // freestream (Goethert's rule), with the isentropic relation for pressure. It holds while
    // the flow stays subsonic everywhere; 0 is incompressible flow.
    double mach = 0;
};

struct Result {
    std::vector<double> cp;         // pressure coefficient per face
    std::vector<Vec3d> velocity;    // surface velocity per face
    // A thin sheet's faces have two sides: cp and velocity are on the side the face's normal
    // points to, these on the other (on closed bodies, equal to cp and velocity). Empty when the
    // mesh has no thin sheets.
    std::vector<double> cp_back;
    std::vector<Vec3d> velocity_back;
    // Perturbation potential per face (the doublet strength); on a thin sheet, its jump from the
    // back side to the front. With compressibility, the physical flow's.
    std::vector<double> potential;
    Vec3d force{};                  // pressure force on the body
    Vec3d moment{};                 // about the reference point
    double dynamic_pressure = 0;    // 0.5 * density * |velocity|^2
    // Induced drag from the wakes' far field (the Trefftz plane, normal to the wakes' direction):
    // the kinetic energy their crossflow leaves behind. On practical meshes it is much nearer its
    // converged value than the pressure force's component along the freestream, which suffers
    // from discretization error at the leading edges. Zero without wakes.
    double induced_drag = 0;
    // Fraction of the surface's area (counting both sides of thin sheets) where compressible flow
    // is locally supersonic, which the compressibility correction does not hold for; 0 for
    // incompressible flow. Singular spots, such as where a wing's flat tip meets its trailing
    // edge, make it slightly positive.
    double supersonic_fraction = 0;
    int iterations = 0;             // linear-solver iterations
    double residual = 0;            // final relative residual
    // Whether the linear solve reached SolverOptions::tolerance within max_iterations. If not, the
    // rest of the result is of an unfinished solution and can be far off: a fault in the mesh (a
    // trailing edge closed to a knife's, folded faces) or a wake running into a surface is the
    // usual cause, and more iterations seldom help.
    bool converged = false;
    Conditions conditions;          // what was solved for
};

// An objective's derivatives with respect to a result's outputs, for Solver::gradient: each
// sized as the output it goes with, or left empty (or zero) where the objective ignores it.
struct Cotangents {
    std::vector<double> cp, cp_back, potential;  // per face
    std::vector<Vec3d> velocity, velocity_back;  // per face
    Vec3d force{}, moment{};
    double dynamic_pressure = 0;
    double induced_drag = 0;
    // Velocities in the flow, as velocity_at gives them: the points, and the objective's
    // derivative with respect to the velocity at each.
    std::vector<Vec3d> points, field;
};

// An objective's derivatives with respect to the design and the conditions.
struct Gradient {
    std::vector<Vec3d> vertices;  // per vertex of the mesh given to the Solver, before repair
    Vec3d velocity{}, rotation{}, reference_point{};
    double density = 0, mach = 0;
    std::vector<Vec3d> points;  // per point of Cotangents::points
    int iterations = 0;         // the adjoint solve's
    double residual = 0;
    bool converged = false;
};

// Facts about a solver's problem: all but panels and repair once it has solved or prepare()d. With
// symmetry planes, the mesh's own (not its images').
struct Stats {
    std::size_t panels = 0;
    std::size_t wake_strips = 0;  // one semi-infinite strip per trailing edge
    std::size_t trailing_edges = 0;
    std::size_t sheet_panels = 0;  // faces of thin sheets
    // Open edges of pieces taken as closed bodies with holes: pieces whose openings span under a
    // tenth of their area (CAD gaps, say), solved as closed bodies; results near holes suffer.
    std::size_t hole_edges = 0;
    // Share of the surface's area in panels too large for the flow about them: longer than a fifth
    // of their piece across, or than eight times the shortest panel they touch. An evenly coarse
    // mesh's errors are several percent (an AR-6 wing with 6 panels across its span lifts 5% high);
    // a CAD export's tessellation (needles fanned across flat faces, a trailing edge in a few
    // segments), mostly such panels, is grossly wrong: remesh it with a surface mesher. Known
    // before solving, unlike the counts above.
    double oversized_area = 0;
    std::string backend;
    // The preconditioner the solves of the problem have used: "blocks" (the backend's), "ILU" (the
    // host's, where the blocks would not fit in memory: its solutions differ from theirs within
    // the solves' tolerance) or "none" (no solve has needed one).
    std::string preconditioner;
    RepairReport repair;
};

// The library's version and build: compiler, standard library, target and backends. Results of
// different builds agree to rounding (docs/reproducibility.md); record this, with Stats::backend,
// beside results to reproduce them.
[[nodiscard]] std::string build_info();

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

    // Finds the wakes (for wakes along a freestream in this direction) and thin sheets without
    // solving, so that stats() describes them; solving does this itself.
    void prepare(const Vec3d& freestream);

    // Velocity at points in the flow, for a result of this solver.
    std::vector<Vec3d> velocity_at(std::span<const Vec3d> points, const Result& result);

    // Gradients of objectives: for each result of this solver, with cotangents[i] an objective's
    // derivatives with respect to results[i]'s outputs, the objective's derivatives with respect
    // to the vertices and the conditions (the chain rule through the solve: a discrete adjoint).
    // Results that share a problem, as solve_all's conditions do, share one adjoint solve, which
    // costs about what the solve did. These are the derivatives of the problem as discretized,
    // with its discrete choices held: the mesh's repair, which edges shed wakes and where wakes
    // join bodies (whose vertices' moves onto the wake count as fixed offsets), thin sheets,
    // Neumann rows and stencils, and the fast backends' treecode lists. Exact to the solves'
    // tolerance otherwise.
    std::vector<Gradient> gradient(std::span<const Result> results,
                                   std::span<const Cotangents> cotangents);

    // A solver for this one's mesh with its vertices moved, as a design step moves them: vertices
    // holds a position for each vertex of the mesh given to this solver, in its order. The new
    // solver keeps this one's repair of the mesh, and otherwise solves and differentiates as a new
    // solver for the moved mesh would, bit for bit: its solves and adjoint solves start from
    // zero, so that results and gradients are functions of the vertices and the conditions alone,
    // whatever designs came before. This solver is left as it was, and its results still belong
    // to it.
    [[nodiscard]] Solver moved(std::span<const Vec3d> vertices) const;

    // The mesh as solved (after repair, without faces on symmetry planes), whose faces the per-face
    // results follow.
    [[nodiscard]] const TriMesh& mesh() const;
    [[nodiscard]] Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace potflow
