// Branch-free atan2 and log for float lanes, identical on every backend.
//
// GPU libraries disagree on these (Metal's fast atan2 is undefined when an argument is zero, CUDA
// has no fast atan2 at all) and SIMD batches need a vectorizable version anyway. Both are accurate
// to about 3 ulp in float. Doubles use the C library.
#pragma once

#include "prelude.hpp"

namespace pf {

// atan2 from a degree-15 odd minimax polynomial for atan on [0, 1] (relative error 2.2e-7 in float,
// fitted by tools/fit_atan.py) and octant reduction. atan2(0, 0) returns 0.
template <class T>
PF_FN T poly_atan2(T y, T x) {
    const T ax = pf_abs(x), ay = pf_abs(y);
    const T hi = pf_max(ax, ay);
    const T a = pf_div(pf_min(ax, ay), pf_max(hi, T(1e-37f)));
    const T s = a * a;
    T p = T(-4.688999476e-03f);
    p = p * s + T(2.423795950e-02f);
    p = p * s + T(-5.946732128e-02f);
    p = p * s + T(9.913051564e-02f);
    p = p * s + T(-1.401906937e-01f);
    p = p * s + T(1.996965958e-01f);
    p = p * s + T(-3.333198703e-01f);
    p = p * s + T(9.999999006e-01f);
    T r = p * a;
    r = pf_select(ay > ax, T(1.570796327f) - r, r);
    r = pf_select(x < T(0.0f), T(3.141592654f) - r, r);
    return pf_select(y < T(0.0f), T(0.0f) - r, r);
}

// Natural log for positive normal floats: x = m 2^e with m in [sqrt(1/2), sqrt(2)), then
// log(m) = 2 atanh(f / (2 + f)) with f = m - 1, a series accurate to 2e-9 relative before rounding.
template <class T, class I>
PF_FN T poly_log(T x) {
    I ix = pf_as_int(x) + I(0x3f800000 - 0x3f3504f3);
    const I e = (ix >> 23) - I(127);
    ix = (ix & I(0x007fffff)) + I(0x3f3504f3);
    const T f = pf_as_float(ix) - T(1.0f);
    const T s = pf_div(f, T(2.0f) + f);
    const T z = s * s;
    const T series =
        T(1.0f) + z * (T(0.3333333333f) + z * (T(0.2f) + z * (T(0.1428571429f) + z * T(0.1111111111f))));
    return T(e) * T(0.6931471806f) + T(2.0f) * s * series;
}

PF_FN float pf_atan2(float y, float x) { return poly_atan2(y, x); }
#if !defined(__METAL_VERSION__)
PF_FN double pf_atan2(double y, double x) { return atan2(y, x); }
#endif

}  // namespace pf
