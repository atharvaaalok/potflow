// Forward-mode dual numbers for the kernels in this directory: Dual<T, N> carries a value and its
// derivatives along N directions, and the kernel templates run on it unchanged (the primitives
// below are found by argument-dependent lookup, as the SIMD batches' are). T is double or float, or
// a CPU SIMD batch (src/backends/cpu/batch.hpp), whose lanes are independent. Host only.
//
// The gradients (Solver::gradient) differentiate the kernels with it where speed matters least:
// the reference backend's shape derivatives, the CPU backend's rarer pairs (sources' exact
// kernels, thin sheets' rows), local terms such as a panel's own row scale, and the tests of the
// hand-written derivatives. Comparisons and selects act on values, so a branch's derivative is
// that of the branch taken.
#pragma once

#include <cmath>
#include <type_traits>

#include "fastmath.hpp"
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

namespace dual_detail {
// A comparison of values as Dual's comparisons return it: DualMask for scalars, the batch's own
// lane mask otherwise.
inline DualMask mask(bool b) { return {b}; }
template <class M>
M mask(M m) {
    return m;
}
}  // namespace dual_detail

template <class T, int N>
struct Dual {
    T v{};
    T d[N]{};

    Dual() : v(T(0.0f)) {
        for (int i = 0; i < N; ++i) {
            d[i] = T(0.0f);
        }
    }
    Dual(float x) : Dual() { v = T(x); }   // NOLINT: constants convert implicitly
    Dual(double x) : Dual() { v = T(x); }  // NOLINT

    // A constant x, and the value x of variable i (derivative 1 along direction i).
    static Dual constant(const T& x) {
        Dual r;
        r.v = x;
        return r;
    }
    static Dual variable(const T& x, int i) {
        Dual r = constant(x);
        r.d[i] = T(1.0f);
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
        const T inv = T(1.0f) / b.v;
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

    friend auto operator<(const Dual& a, const Dual& b) { return dual_detail::mask(a.v < b.v); }
    friend auto operator>(const Dual& a, const Dual& b) { return dual_detail::mask(a.v > b.v); }
    friend auto operator<=(const Dual& a, const Dual& b) { return dual_detail::mask(a.v <= b.v); }
    friend auto operator>=(const Dual& a, const Dual& b) { return dual_detail::mask(a.v >= b.v); }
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
    const T s = pf_sqrt(a.v);
    return chain(a, s, T(0.5f) / s);
}
template <class T, int N>
Dual<T, N> pf_rsqrt(const Dual<T, N>& a) {
    const T r = pf_rsqrt(a.v);
    return chain(a, r, T(-0.5f) * r * r * r);
}
template <class T, int N>
Dual<T, N> pf_abs(const Dual<T, N>& a) {
    return chain(a, pf_abs(a.v), pf_select(a.v < T(0.0f), T(-1.0f), T(1.0f)));
}
template <class T, int N>
Dual<T, N> pf_log(const Dual<T, N>& a) {
    return chain(a, pf_log(a.v), T(1.0f) / a.v);
}
template <class T, int N>
Dual<T, N> pf_select(bool c, const Dual<T, N>& a, const Dual<T, N>& b) {
    return c ? a : b;
}
// Lane by lane, for batches.
template <class M, class T, int N>
    requires(!std::is_convertible_v<M, bool>)
Dual<T, N> pf_select(M c, const Dual<T, N>& a, const Dual<T, N>& b) {
    Dual<T, N> r;
    r.v = pf_select(c, a.v, b.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = pf_select(c, a.d[i], b.d[i]);
    }
    return r;
}
template <class T, int N>
Dual<T, N> pf_min(const Dual<T, N>& a, const Dual<T, N>& b) {
    return pf_select(a < b, a, b);
}
template <class T, int N>
Dual<T, N> pf_max(const Dual<T, N>& a, const Dual<T, N>& b) {
    return pf_select(a > b, a, b);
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
    const T inv = pf_select(r2 > T(0.0f), T(1.0f) / r2, T(0.0f));
    Dual<T, N> r;
    r.v = pf_atan2(y.v, x.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) * inv;
    }
    return r;
}

}  // namespace pf
