// Forward-mode dual numbers for the kernels in this directory: Dual<T, N> carries a value and its
// derivatives along N directions, and the kernel templates run on it unchanged (the primitives
// below are found by argument-dependent lookup, as the SIMD batches' are). Host only.
//
// The gradients (Solver::gradient) differentiate the kernels with it where speed matters little:
// the reference backend's shape derivatives, local terms such as a panel's own row scale, and the
// tests of the hand-written derivatives. Comparisons and selects act on values, so a branch's
// derivative is that of the branch taken.
#pragma once

#include <cmath>

#include "prelude.hpp"

namespace pf {

// A comparison's result: a bool that combines with & and | as the SIMD masks do.
struct DualMask {
    bool b;
    operator bool() const { return b; }  // NOLINT: selects take it as a bool
    friend DualMask operator&(DualMask x, DualMask y) { return {x.b && y.b}; }
    friend DualMask operator|(DualMask x, DualMask y) { return {x.b || y.b}; }
};
inline bool pf_any(DualMask m) { return m.b; }

template <class T, int N>
struct Dual {
    T v{};
    T d[N]{};

    Dual() = default;
    Dual(float x) : v(static_cast<T>(x)) {}   // NOLINT: constants convert implicitly
    Dual(double x) : v(static_cast<T>(x)) {}  // NOLINT

    // The value x of variable i: derivative 1 along direction i.
    static Dual variable(T x, int i) {
        Dual r(x);
        r.d[i] = T(1);
        return r;
    }

    friend Dual operator+(const Dual& a, const Dual& b) {
        Dual r;
        r.v = a.v + b.v;
        for (int i = 0; i < N; ++i) {
            r.d[i] = a.d[i] + b.d[i];
        }
        return r;
    }
    friend Dual operator-(const Dual& a, const Dual& b) {
        Dual r;
        r.v = a.v - b.v;
        for (int i = 0; i < N; ++i) {
            r.d[i] = a.d[i] - b.d[i];
        }
        return r;
    }
    friend Dual operator*(const Dual& a, const Dual& b) {
        Dual r;
        r.v = a.v * b.v;
        for (int i = 0; i < N; ++i) {
            r.d[i] = a.d[i] * b.v + a.v * b.d[i];
        }
        return r;
    }
    friend Dual operator/(const Dual& a, const Dual& b) {
        const T inv = T(1) / b.v;
        Dual r;
        r.v = a.v * inv;
        for (int i = 0; i < N; ++i) {
            r.d[i] = (a.d[i] - r.v * b.d[i]) * inv;
        }
        return r;
    }
    Dual& operator+=(const Dual& b) { return *this = *this + b; }
    Dual& operator-=(const Dual& b) { return *this = *this - b; }
    Dual& operator*=(const Dual& b) { return *this = *this * b; }

    friend DualMask operator<(const Dual& a, const Dual& b) { return {a.v < b.v}; }
    friend DualMask operator>(const Dual& a, const Dual& b) { return {a.v > b.v}; }
    friend DualMask operator<=(const Dual& a, const Dual& b) { return {a.v <= b.v}; }
    friend DualMask operator>=(const Dual& a, const Dual& b) { return {a.v >= b.v}; }
};

// f(a) with f(a.v) = value and f'(a.v) = slope.
template <class T, int N>
Dual<T, N> chain(const Dual<T, N>& a, T value, T slope) {
    Dual<T, N> r;
    r.v = value;
    for (int i = 0; i < N; ++i) {
        r.d[i] = slope * a.d[i];
    }
    return r;
}

template <class T, int N>
Dual<T, N> pf_sqrt(const Dual<T, N>& a) {
    const T s = std::sqrt(a.v);
    return chain(a, s, T(0.5) / s);
}
template <class T, int N>
Dual<T, N> pf_rsqrt(const Dual<T, N>& a) {
    const T r = T(1) / std::sqrt(a.v);
    return chain(a, r, T(-0.5) * r * r * r);
}
template <class T, int N>
Dual<T, N> pf_abs(const Dual<T, N>& a) {
    return chain(a, std::abs(a.v), a.v < T(0) ? T(-1) : T(1));
}
template <class T, int N>
Dual<T, N> pf_log(const Dual<T, N>& a) {
    return chain(a, std::log(a.v), T(1) / a.v);
}
template <class T, int N>
Dual<T, N> pf_min(const Dual<T, N>& a, const Dual<T, N>& b) {
    return a.v < b.v ? a : b;
}
template <class T, int N>
Dual<T, N> pf_max(const Dual<T, N>& a, const Dual<T, N>& b) {
    return a.v > b.v ? a : b;
}
template <class T, int N>
Dual<T, N> pf_select(bool c, const Dual<T, N>& a, const Dual<T, N>& b) {
    return c ? a : b;
}
template <class T, int N>
Dual<T, N> pf_div(const Dual<T, N>& a, const Dual<T, N>& b) {
    return a / b;
}
template <class T, int N>
Dual<T, N> pf_fma(const Dual<T, N>& a, const Dual<T, N>& b, const Dual<T, N>& c) {
    return a * b + c;
}
template <class T, int N>
Dual<T, N> pf_atan2(const Dual<T, N>& y, const Dual<T, N>& x) {
    const T r2 = x.v * x.v + y.v * y.v;
    const T inv = r2 > T(0) ? T(1) / r2 : T(0);
    Dual<T, N> r;
    r.v = std::atan2(y.v, x.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) * inv;
    }
    return r;
}

}  // namespace pf
