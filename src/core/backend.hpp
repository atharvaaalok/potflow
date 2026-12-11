// The interface every compute backend (reference, CPU SIMD, Metal, CUDA) implements.
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/geometry.hpp"
#include "core/gmres.hpp"

namespace potflow::detail {

// The flow field's points and velocities as Backend::velocity takes them: a point p lies at
// q = a p + b in the problem solved, and its velocity is c q + d + e g, with g the gradient
// (times 4 pi) of the perturbation potential there. The backends fold these into their own passes
// over the points. By default q = p and the velocity is g.
struct FieldMap {
    double a[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, b[3] = {};
    double c[9] = {}, d[3] = {}, e[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    [[nodiscard]] Vec3d to_solved(const Vec3d& p) const {
        return {a[0] * p.x + a[1] * p.y + a[2] * p.z + b[0],
                a[3] * p.x + a[4] * p.y + a[5] * p.z + b[1],
                a[6] * p.x + a[7] * p.y + a[8] * p.z + b[2]};
    }
    [[nodiscard]] Vec3d velocity(const Vec3d& q, const Vec3d& g) const {
        return {c[0] * q.x + c[1] * q.y + c[2] * q.z + d[0] + e[0] * g.x + e[1] * g.y + e[2] * g.z,
                c[3] * q.x + c[4] * q.y + c[5] * q.z + d[1] + e[3] * g.x + e[4] * g.y + e[5] * g.z,
                c[6] * q.x + c[7] * q.y + c[8] * q.z + d[2] + e[6] * g.x + e[7] * g.y + e[8] * g.z};
    }
};

// What a gradient (Solver::gradient) weighs, for one solution of the geometry solved: the rows of
// S sigma - A mu, the velocity at panels' centroids (thin sheets' mean velocity) and at field
// points, each times a weight, summed. Backend::shape differentiates that sum with respect to the
// geometry, mu and sigma held fixed.
struct AdjointSeeds {
    const double* lambda = nullptr;  // n: each row's weight (null: none, the field's terms alone)
    const Vec3d* g = nullptr;        // n or null: the weight of Backend::velocity's g at each
                                     // panel's centroid (the panel's own term included)
    const Vec3d* q = nullptr;        // n or null: a further weight of each Neumann row's scale
                                     // (Geometry::neumann), as of thin sheets' rows' onset terms
    const double* mu = nullptr;      // n
    const double* sigma = nullptr;   // n
    const Vec3d* points = nullptr;   // m field points, as Backend::velocity takes them (q)
    const Vec3d* points_g = nullptr;  // m: the weight of g at each
    std::size_t m = 0;
    bool direction = true;  // whether ShapeGradient::direction is wanted (else it may stay zero)
};

// The derivatives Backend::shape adds to: with respect to each panel's vertices (v0, v1, v2; mirror
// images' too), each wake strip's ends (a, b), the wake direction and the field points.
struct ShapeGradient {
    std::vector<Vec3d> panel;   // 3 per panel
    std::vector<Vec3d> strip;   // 2 per strip
    Vec3d direction{};
    std::vector<Vec3d> points;  // m
};

// Evaluates the discrete operators of the Morino (internal Dirichlet) formulation for one geometry.
// Vectors are fields of its unknowns, length n = geometry.unknowns() (all panels but mirror
// images, whose strengths are their originals'); a block of k vectors is stored as k consecutive
// vectors. Positions are in the geometry's body frame. All results omit 1/(4 pi).
class Backend {
public:
    virtual ~Backend() = default;
    [[nodiscard]] virtual std::string name() const = 0;

    // y = A mu: at each collocation point (panel centroid, approached from inside), the solid-angle
    // sum of all body doublets, -2 pi mu_i for the panel itself, and the wake doublets
    // mu[upper] - mu[lower] (mu[upper] for a thin sheet's, which has no lower panel). A Neumann
    // row (Geometry::neumann[i] = q, nonzero) takes the derivative along q of every term instead:
    // the normal velocity there, a panel's own included.
    virtual void apply(const double* mu, double* y, int k) = 0;

    // b = S sigma: the source-potential sum at each collocation point, or its derivative along q in
    // a Neumann row, where the panel's own source's jumps across it: its limit from inside,
    // 2 pi q.n (its in-plane part is normal to q). Sheets have no inside; the solver's sigma is
    // zero there.
    virtual void source(const double* sigma, double* b, int k) = 0;

    // The velocity at m field points, for one solution: the gradient g of the perturbation
    // potential (times 4 pi) at each point q = map.to_solved(p), as map.velocity(q, g). points and
    // v may be one array: every point is read before its velocity is written.
    virtual void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                          const FieldMap& map, Vec3d* v) = 0;

    // GMRES's vectors and operations on the backend's own device, for k systems A x = b (b: k
    // vectors; x starts at zero), with a preconditioner of the backend's own whose reach is
    // `radius` panel sizes (0: none). Null if the backend has none: GMRES then runs on the host.
    virtual std::unique_ptr<Krylov> krylov(const double* /*b*/, int /*k*/, int /*restart*/,
                                           double /*radius*/) {
        return nullptr;
    }

    // For GMRES on the host, M^-1 of a preconditioner of the backend's own whose reach is `radius`
    // panel sizes, built by this call. Empty if the backend has none: the host's ILU then.
    virtual BlockOperator preconditioner(double /*radius*/) { return {}; }

    // For gradients (Solver::gradient), where has_gradients (else the Solver takes a CPU
    // backend's for the same geometry), or in part: where has_adjoint_operators the adjoint
    // solve's operators (apply_transposed, source_transposed, preconditioner_transposed), and
    // where has_operator_shapes also shape for the operators' terms alone (AdjointSeeds::lambda;
    // the flow field's, g and the points, then come from a CPU backend, which takes a null
    // lambda). The adjoint operators z = A^T lambda and z = S^T lambda, as apply and source take
    // k vectors.
    [[nodiscard]] virtual bool has_gradients() const { return false; }
    [[nodiscard]] virtual bool has_adjoint_operators() const { return has_operator_shapes(); }
    [[nodiscard]] virtual bool has_operator_shapes() const { return has_gradients(); }
    virtual void apply_transposed(const double* /*lambda*/, double* /*z*/, int /*k*/) {
        unsupported();
    }
    virtual void source_transposed(const double* /*lambda*/, double* /*z*/, int /*k*/) {
        unsupported();
    }
    // velocity's transpose for one solution: z_mu and z_sigma (n each) gain sum_p w_p . dg_p/dmu
    // and dg_p/dsigma, g_p the gradient velocity forms at point p (as q, the map applied).
    virtual void velocity_transposed(const Vec3d* /*points*/, std::size_t /*m*/,
                                     const Vec3d* /*w*/, double* /*z_mu*/,
                                     double* /*z_sigma*/) {
        unsupported();
    }
    // A preconditioner for A^T, as preconditioner's for A (built by that call if need be). Empty:
    // the host's ILU, transposed.
    virtual BlockOperator preconditioner_transposed(double /*radius*/) { return {}; }
    // As krylov, for the adjoint systems A^T x = b from x0 (k vectors; null: zero), preconditioned
    // by M^-T. Null if the backend has none: GMRES then runs on the host.
    virtual std::unique_ptr<Krylov> krylov_transposed(const double* /*b*/, const double* /*x0*/,
                                                      int /*k*/, int /*restart*/,
                                                      double /*radius*/) {
        return nullptr;
    }
    // Adds to out the derivatives of the sum AdjointSeeds describes (out sized by the caller).
    virtual void shape(const AdjointSeeds& /*seeds*/, ShapeGradient& /*out*/) { unsupported(); }

private:
    [[noreturn]] void unsupported() const {
        throw std::runtime_error("potflow: gradients are not available on the " + name() +
                                 " backend yet");
    }
};

struct BackendOptions {
    // Panels farther than this many panel radii from a target act as point doublets and sources.
    double far_field_ratio = 10.0;
    // Above 0, distant clusters of panels act through expansions (a treecode) when they are
    // smaller than this times their distance; 0 sums every panel (dense). Unset: the backend
    // chooses by problem size (tree_theta_for).
    std::optional<double> tree_theta;
};

// Dense double-precision matrices, assembled once: exact and simple, for validation and small
// problems.
std::unique_ptr<Backend> make_reference_backend(const Geometry& geometry);

// Panels (images included) from which a backend uses the treecode unless told otherwise. One
// number for every backend, so that each solves the same discrete problem (dense and treecode
// solutions differ by the treecode's error: on a 9,756-panel wing, 6e-4 of the lift). The CPU's
// treecode pays off from about here (M4 Max, solves: 2.2 times as fast at 6.4k panels, 3.9 at
// 37k, 9.3 at 129k; about even at 5k), and the GPUs' about from 5k (M4 Max) and 30k (L40S, whose
// host builds the lists).
inline constexpr std::size_t kTreeMinPanels = 6000;

// The opening angle to use: the one asked for, else theta from kTreeMinPanels panels on and 0
// (dense) below.
inline double tree_theta_for(const BackendOptions& options, std::size_t panels,
                             double theta = 0.4) {
    return options.tree_theta.value_or(panels >= kTreeMinPanels ? theta : 0.0);
}

// The opening angle for the flow field (Backend::velocity): its points far outnumber the panels,
// so the treecode pays off at any size (M4 Max, a million points about a 320-panel sphere: 31 ms
// by direct sums and 8 ms by the treecode on the GPU, 146 and 41 ms on the CPU). 0 if dense sums
// were asked for.
inline double field_theta(const BackendOptions& options, double theta = 0.4) {
    return options.tree_theta.value_or(theta);
}

// Float SIMD kernels on all cores, evaluated on the fly (no matrix is stored).
std::unique_ptr<Backend> make_cpu_backend(const Geometry& geometry, const BackendOptions& options);

// Float kernels on the Apple GPU, evaluated on the fly. Null when there is no usable GPU (the
// reason in *why_not) or the library was built without Metal (POTFLOW_HAVE_METAL undefined).
std::unique_ptr<Backend> make_metal_backend(const Geometry& geometry, const BackendOptions& options,
                                            std::string* why_not = nullptr);

// Float kernels on an NVIDIA GPU (POTFLOW_CUDA_DEVICE, default 0), through the driver library
// opened at run time. Null when there is no usable GPU or driver (the reason in *why_not) or the
// library was built without CUDA (POTFLOW_HAVE_CUDA undefined).
std::unique_ptr<Backend> make_cuda_backend(const Geometry& geometry, const BackendOptions& options,
                                           std::string* why_not = nullptr);

}  // namespace potflow::detail
