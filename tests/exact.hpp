// Exact potential-flow solutions the tests compare against.
#pragma once

#include <cmath>

#include "potflow/mesh.hpp"

namespace potflow::exact {

// Carlson's symmetric elliptic integral R_D(x, y, z), by duplication.
inline double carlson_rd(double x, double y, double z) {
    double sum = 0, fac = 1;
    for (int i = 0; i < 40; ++i) {
        const double sx = std::sqrt(x), sy = std::sqrt(y), sz = std::sqrt(z);
        const double lam = sx * sy + sx * sz + sy * sz;
        sum += fac / (sz * (z + lam));
        fac *= 0.25;
        x = 0.25 * (x + lam), y = 0.25 * (y + lam), z = 0.25 * (z + lam);
    }
    return 3 * sum + fac * std::pow((x + y + 3 * z) / 5, -1.5);
}

// Surface velocity on the ellipsoid x^2/a^2 + y^2/b^2 + z^2/c^2 = 1 in a uniform stream u, where
// the ray from its centre through p meets it (Lamb): the tangential part of (ka ux, kb uy, kc uz)
// with k = 2 / (2 - alpha0).
inline Vec3d ellipsoid_velocity(double a, double b, double c, Vec3d p, Vec3d u) {
    const double ka = 2 / (2 - 2.0 / 3 * a * b * c * carlson_rd(b * b, c * c, a * a));
    const double kb = 2 / (2 - 2.0 / 3 * a * b * c * carlson_rd(c * c, a * a, b * b));
    const double kc = 2 / (2 - 2.0 / 3 * a * b * c * carlson_rd(a * a, b * b, c * c));
    p *= 1 / std::sqrt(p.x * p.x / (a * a) + p.y * p.y / (b * b) + p.z * p.z / (c * c));
    const Vec3d n = normalized(Vec3d{p.x / (a * a), p.y / (b * b), p.z / (c * c)});
    const Vec3d w{ka * u.x, kb * u.y, kc * u.z};
    return w - n * dot(w, n);
}

}  // namespace potflow::exact
