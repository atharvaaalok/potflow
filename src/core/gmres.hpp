// Restarted GMRES for several right-hand sides at once, on the host or on a GPU.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <span>

namespace potflow::detail {

struct GmresOptions {
    double tolerance = 1e-6;  // relative residual ||b - Ax|| / ||b||
    int max_iterations = 500;
    int restart = 40;
};

struct GmresStats {
    int iterations = 0;   // operator applications per right-hand side, at most
    double residual = 0;  // worst relative residual over the right-hand sides
    bool converged = false;
};

// Applies an operator to k vectors of length n stored one after another: y = A x.
using BlockOperator = std::function<void(const double* x, double* y, int k)>;

// The vectors of k systems A x = b and the operations GMRES makes on them, wherever the vectors
// live: the host (make_host_krylov) or a GPU (Backend::krylov). Each system has its iterate x and
// a Krylov basis V_0 .. V_restart. The operations batch the systems listed, so that the operator
// evaluates each influence once for all of them. Preconditioning is on the right (A M^-1 u = b,
// x = M^-1 u), so the residual GMRES tracks is still b - A x.
class Krylov {
public:
    virtual ~Krylov() = default;

    // ||b|| of each of the k systems.
    virtual void b_norms(double* out) = 0;

    // For each listed system q: V_0 = b - A x, normalized; beta[q] = its norm before.
    virtual void restart(std::span<const int> systems, double* beta) = 0;

    // For each listed system q: w = A M^-1 V_j, orthogonalized against V_0 .. V_j and normalized
    // into V_{j+1}. h[q * (j + 2) + l] is the coefficient of V_l (l <= j), and
    // h[q * (j + 2) + j + 1] the norm of what was left.
    virtual void step(std::span<const int> systems, int j, double* h) = 0;

    // x += M^-1 (V_0 .. V_{count-1}) y for one system.
    virtual void update(int system, const double* y, int count) = 0;

    // Preconditions from the next restart on; false if there is no preconditioner.
    virtual bool precondition() = 0;

    // The k iterates, one after another.
    virtual void solution(double* x) = 0;
};

// GMRES on the host: x (k vectors of length n) holds the initial guess and is updated in place.
// make_preconditioner, called the first time preconditioning is asked for, returns M^-1.
std::unique_ptr<Krylov> make_host_krylov(std::size_t n, int k, int restart,
                                         const BlockOperator& apply, const double* b, double* x,
                                         std::function<BlockOperator()> make_preconditioner = {});

// Iterates the k systems in lockstep until each converges or the iterations run out. The iterates
// stay in the Krylov object (Krylov::solution).
GmresStats gmres(Krylov& krylov, int k, const GmresOptions& options = {});

}  // namespace potflow::detail
