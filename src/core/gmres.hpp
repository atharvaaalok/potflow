// Restarted GMRES for several right-hand sides at once.
#pragma once

#include <cstddef>
#include <functional>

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

// Applies the operator to k vectors of length n stored one after another: y = A x.
using BlockOperator = std::function<void(const double* x, double* y, int k)>;

// Solves A x = b for k right-hand sides (k vectors of length n, one after another). The k Krylov
// iterations run in lockstep so that each step makes one batched call to `apply` for all of the
// right-hand sides still iterating: the backends evaluate each influence once for the whole batch.
// x holds the initial guess on entry and the solution on return.
//
// `precondition`, if given, applies M^-1 for an approximation M of A. It preconditions on the right
// (A M^-1 u = b, x = M^-1 u), so the residual tested for convergence is still b - A x.
GmresStats gmres(std::size_t n, int k, const BlockOperator& apply, const double* b, double* x,
                 const GmresOptions& options = {}, const BlockOperator& precondition = {});

}  // namespace potflow::detail
