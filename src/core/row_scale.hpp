// A Neumann row's scale (Geometry::sheet, Geometry::neumann), for doubles and, in gradients, dual
// numbers (kernels/dual.hpp).
#pragma once

#include <numbers>

#include "kernels/panel.hpp"

namespace potflow::detail {

// Triangle (v0, v1, v2)'s unit normal times -2 pi over the normal velocity its own vortex ring
// induces at its centroid.
template <class T>
pf::V3<T> row_scale(const pf::V3<T>& v0, const pf::V3<T>& v1, const pf::V3<T>& v2) {
    using pf::pf_div, pf::pf_rsqrt;  // and, by argument-dependent lookup, dual numbers'
    const pf::V3<T> area = pf::cross(v1 - v0, v2 - v0);
    const pf::V3<T> normal = area * pf_rsqrt(pf::dot(area, area));
    const pf::V3<T> c = (v0 + v1 + v2) * T(1.0 / 3.0);
    const T self = pf::dot(normal, pf::solid_angle_grad(c, v0, v1, v2));
    return normal * pf_div(T(-2 * std::numbers::pi), self);
}

}  // namespace potflow::detail
