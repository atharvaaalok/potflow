// Near-field incomplete-LU preconditioner: the reference backend's, and the others' where their
// blocks (src/backends/blocks.hpp) would not fit in memory.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "core/geometry.hpp"

namespace potflow::detail {

// The operator's strongest couplings are between nearby panels, above all across thin regions such
// as trailing edges, where the upper and lower surfaces and the wake almost touch: those make
// lifting cases take a hundred iterations unpreconditioned. M is the operator restricted to pairs
// of panels closer than `radius` panel radii (of either panel), wake terms included, in a spatial
// order, factored by ILU(0). Its inverse reaches across the body through the triangular solves,
// which is why it does far better than block-diagonal preconditioners: on a lifting wing a radius
// of 2 cuts the iterations from about 100 to about 10. The rows are in nested-dissection order
// (subdomains, then the separators between them), which keeps the iteration counts and lets the
// subdomains factor and solve in parallel (M4 Max, 129k panels: applied in 0.74 ms, against 2.5
// in the spatial order; built in 61 ms, against 105).
class Preconditioner {
public:
    Preconditioner(const Geometry& geometry, double radius);

    // z = M^-1 r for k vectors of length n stored one after another.
    void apply(const double* r, double* z, int k) const;

    // z = M^-T r, for the adjoint's A^T: the factors' transposes (copied on first use) solved as
    // apply solves, the pattern being symmetric.
    void apply_transposed(const double* r, double* z, int k) const;

    [[nodiscard]] std::size_t nonzeros() const { return col_.size(); }

private:
    // Factors row i in place, given the rows before it; pos is all SIZE_MAX, and left so.
    void factor_row(std::size_t i, double* w);
    [[nodiscard]] double row_dot(std::size_t b, std::size_t e, const double* x) const;

    std::size_t n_ = 0;
    std::vector<std::uint32_t> order_;  // row/column i of the factors is panel order_[i]
    std::vector<std::size_t> row_;      // CSR, sorted columns
    std::vector<std::uint32_t> col_;
    std::vector<double> val_;        // L (unit diagonal, not stored) and U, in place
    std::vector<std::size_t> diag_;  // position of each row's diagonal
    // Ranges of rows [first, second) by stage: the ranges of a stage depend only on earlier
    // stages' rows (and the factors' L parts on nothing later), so they run in parallel.
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> stages_;

    // The transposed factors U^T (with the reciprocal diagonal) and L^T (unit diagonal), in CSR
    // as row_ .. diag_ are, made by apply_transposed's first call.
    struct Transposed {
        std::vector<std::size_t> row, diag;
        std::vector<std::uint32_t> col;
        std::vector<double> val;
    };
    mutable std::once_flag transposed_once_;
    mutable Transposed t_;
};

}  // namespace potflow::detail
