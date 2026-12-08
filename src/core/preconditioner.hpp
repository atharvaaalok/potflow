// Near-field incomplete-LU preconditioner.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/geometry.hpp"

namespace potflow::detail {

// The operator's strongest couplings are between nearby panels, above all across thin regions such
// as trailing edges, where the upper and lower surfaces and the wake almost touch: those make
// lifting cases take a hundred iterations unpreconditioned. M is the operator restricted to pairs
// of panels closer than `radius` panel radii (of either panel), wake terms included, in a spatial
// order, factored by ILU(0). Its inverse reaches across the body through the triangular solves,
// which is why it does far better than block-diagonal preconditioners: on a lifting wing a radius
// of 2 cuts the iterations from about 100 to about 10.
class Preconditioner {
public:
    Preconditioner(const Geometry& geometry, double radius);

    // z = M^-1 r for k vectors of length n stored one after another.
    void apply(const double* r, double* z, int k) const;

    [[nodiscard]] std::size_t nonzeros() const { return col_.size(); }

private:
    std::size_t n_ = 0;
    std::vector<std::uint32_t> order_;  // row/column i of the factors is panel order_[i]
    std::vector<std::size_t> row_;      // CSR, sorted columns
    std::vector<std::uint32_t> col_;
    std::vector<double> val_;        // L (unit diagonal, not stored) and U, in place
    std::vector<std::size_t> diag_;  // position of each row's diagonal
};

}  // namespace potflow::detail
