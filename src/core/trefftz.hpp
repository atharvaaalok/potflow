#pragma once

#include <span>

#include "core/geometry.hpp"

namespace potflow::detail {

// Induced drag from the wakes' far field (the Trefftz plane): far downstream each strip crosses
// the plane normal to the wake's direction as a segment carrying its doublet strength Gamma, the
// jump in potential across it, and the drag is the kinetic energy the crossflow leaves per unit
// length, D = -(density / 2) sum_i Gamma_i integral over segment i of dphi/dn. With dphi/dn taken
// at each segment's midpoint, D = (density / 2) sum_ij Gamma_i Gamma_j K_ij, where
// K_ij = (s_i . r2 / |r2|^2 - s_i . r1 / |r1|^2) / (2 pi), s_i segment i (b - a), r1 and r2 from
// its midpoint to segment j's ends, all projected on the plane. mu: the physical potential of
// every panel (images included). The whole wake's, images' strips included.
double induced_drag(const Wake& w, std::span<const double> mu, double density);

// Its derivatives times d_bar: mu_b gains those with respect to mu (per panel), a_b and b_b
// those with respect to the strips' ends (per strip), and the result is that with respect to the
// wake's direction (across it).
Vec3d induced_drag_back(const Wake& w, std::span<const double> mu, double density, double d_bar,
                        std::span<double> mu_b, std::span<Vec3d> a_b, std::span<Vec3d> b_b);

}  // namespace potflow::detail
