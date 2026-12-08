// The interface every compute backend (reference, CPU SIMD, Metal, CUDA) implements.
#pragma once

#include <memory>
#include <string>

#include "core/geometry.hpp"

namespace potflow::detail {

// Evaluates the discrete operators of the Morino (internal Dirichlet) formulation for one geometry.
// Vectors are panel fields of length n = geometry.body.count(); a block of k vectors is stored as k
// consecutive vectors. All results omit the 1/(4 pi) factor.
class Backend {
public:
    virtual ~Backend() = default;
    [[nodiscard]] virtual std::string name() const = 0;

    // y = A mu: at each collocation point (panel centroid, approached from inside), the solid-angle
    // sum of all body doublets, -2 pi mu_i for the panel itself, and the wake doublets
    // mu[upper] - mu[lower].
    virtual void apply(const double* mu, double* y, int k) = 0;

    // b = S sigma: the source-potential sum at each collocation point.
    virtual void source(const double* sigma, double* b, int k) = 0;

    // Gradient of the perturbation potential (times 4 pi) at m field points, for one solution.
    virtual void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                          Vec3d* grad) = 0;
};

// Dense double-precision matrices, assembled once: exact and simple, for validation and small
// problems.
std::unique_ptr<Backend> make_reference_backend(const Geometry& geometry);

}  // namespace potflow::detail
