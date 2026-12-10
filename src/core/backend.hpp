// The interface every compute backend (reference, CPU SIMD, Metal, CUDA) implements.
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

#include "core/geometry.hpp"
#include "core/gmres.hpp"

namespace potflow::detail {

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

    // Gradient of the perturbation potential (times 4 pi) at m field points, for one solution.
    // points and grad may be one array: every point is read before its gradient is written.
    virtual void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                          Vec3d* grad) = 0;

    // GMRES's vectors and operations on the backend's own device, for k systems A x = b (b: k
    // vectors; x starts at zero), with a preconditioner of the backend's own whose reach is
    // `radius` panel sizes (0: none). Null if the backend has none: GMRES then runs on the host.
    virtual std::unique_ptr<Krylov> krylov(const double* /*b*/, int /*k*/, int /*restart*/,
                                           double /*radius*/) {
        return nullptr;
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

// The opening angle to use: the one asked for, else theta from min_panels panels on and 0 (dense)
// below.
inline double tree_theta_for(const BackendOptions& options, std::size_t panels,
                             std::size_t min_panels, double theta = 0.4) {
    return options.tree_theta.value_or(panels >= min_panels ? theta : 0.0);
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
