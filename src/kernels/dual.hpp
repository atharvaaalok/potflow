// Forward-mode dual numbers for the kernels in this directory: Dual<T, N> carries a value and its
// derivatives along N directions, and the kernel templates run on it unchanged (the primitives
// below are found by argument-dependent lookup, as the SIMD batches' are). T is double or float, or
// a CPU SIMD batch (src/backends/cpu/batch.hpp), whose lanes are independent; on Metal, float.
//
// The gradients (Solver::gradient) differentiate the kernels with it where speed matters least:
// the reference backend's shape derivatives, the fast backends' rarer pairs (sources' exact
// kernels, thin sheets' rows), local terms such as a panel's own row scale, and the tests of the
// hand-written derivatives. Comparisons and selects act on values, so a branch's derivative is
// that of the branch taken.
#pragma once

#ifndef __METAL_VERSION__
#include <cmath>
#include <type_traits>
#endif

#include "fastmath.hpp"
#include "prelude.hpp"

// Its functions run on CUDA devices too.
#if defined(__CUDACC__)
#define PF_DUAL __host__ __device__
#else
#define PF_DUAL
#endif

namespace pf {

// A comparison's result: a bool that combines with & and | as the SIMD masks do.
// (Operators are members throughout: the Metal compiler finds no friends.)
struct DualMask {
    bool b;
    PF_DUAL operator bool() const { return b; }  // NOLINT: selects take it as a bool
    PF_DUAL DualMask operator&(DualMask y) const { return {b && y.b}; }
    PF_DUAL DualMask operator|(DualMask y) const { return {b || y.b}; }
};
PF_DUAL inline bool pf_any(DualMask m) { return m.b; }

namespace dual_detail {
// A comparison of values as Dual's comparisons return it: DualMask for scalars, the batch's own
// lane mask otherwise.
PF_DUAL inline DualMask mask(bool b) { return {b}; }
template <class M>
PF_DUAL M mask(M m) {
    return m;
}
}  // namespace dual_detail

template <class T, int N>
struct Dual {
    T v{};
    T d[N]{};

    PF_DUAL Dual() : v(T(0.0f)) {
        for (int i = 0; i < N; ++i) {
            d[i] = T(0.0f);
        }
    }
    PF_DUAL Dual(float x) : Dual() { v = T(x); }  // NOLINT: constants convert implicitly
#ifndef __METAL_VERSION__
    PF_DUAL Dual(double x) : Dual() { v = T(x); }  // NOLINT
#endif

    // A constant x (fixed), and the value x of variable i (derivative 1 along direction i).
    PF_DUAL static Dual fixed(PF_THREAD const T& x) {
        Dual r;
        r.v = x;
        return r;
    }
    PF_DUAL static Dual variable(PF_THREAD const T& x, int i) {
        Dual r = fixed(x);
        r.d[i] = T(1.0f);
        return r;
    }

    PF_DUAL Dual operator+(PF_THREAD const Dual& b) const {
        Dual r;
        r.v = v + b.v;
        for (int i = 0; i < N; ++i) {
            r.d[i] = d[i] + b.d[i];
        }
        return r;
    }
    PF_DUAL Dual operator-(PF_THREAD const Dual& b) const {
        Dual r;
        r.v = v - b.v;
        for (int i = 0; i < N; ++i) {
            r.d[i] = d[i] - b.d[i];
        }
        return r;
    }
    PF_DUAL Dual operator*(PF_THREAD const Dual& b) const {
        Dual r;
        r.v = v * b.v;
        for (int i = 0; i < N; ++i) {
            r.d[i] = d[i] * b.v + v * b.d[i];
        }
        return r;
    }
    PF_DUAL Dual operator/(PF_THREAD const Dual& b) const {
        const T inv = T(1.0f) / b.v;
        Dual r;
        r.v = v * inv;
        for (int i = 0; i < N; ++i) {
            r.d[i] = (d[i] - r.v * b.d[i]) * inv;
        }
        return r;
    }
    PF_DUAL PF_THREAD Dual& operator+=(PF_THREAD const Dual& b) { return *this = *this + b; }
    PF_DUAL PF_THREAD Dual& operator-=(PF_THREAD const Dual& b) { return *this = *this - b; }
    PF_DUAL PF_THREAD Dual& operator*=(PF_THREAD const Dual& b) { return *this = *this * b; }

    PF_DUAL auto operator<(PF_THREAD const Dual& b) const { return dual_detail::mask(v < b.v); }
    PF_DUAL auto operator>(PF_THREAD const Dual& b) const { return dual_detail::mask(v > b.v); }
    PF_DUAL auto operator<=(PF_THREAD const Dual& b) const { return dual_detail::mask(v <= b.v); }
    PF_DUAL auto operator>=(PF_THREAD const Dual& b) const { return dual_detail::mask(v >= b.v); }
};

// f(a) with f(a.v) = value and f'(a.v) = slope.
template <class T, int N>
PF_DUAL Dual<T, N> chain(PF_THREAD const Dual<T, N>& a, T value, T slope) {
    Dual<T, N> r;
    r.v = value;
    for (int i = 0; i < N; ++i) {
        r.d[i] = slope * a.d[i];
    }
    return r;
}

template <class T, int N>
PF_DUAL Dual<T, N> pf_sqrt(PF_THREAD const Dual<T, N>& a) {
    const T s = pf_sqrt(a.v);
    return chain(a, s, T(0.5f) / s);
}
template <class T, int N>
PF_DUAL Dual<T, N> pf_rsqrt(PF_THREAD const Dual<T, N>& a) {
    const T r = pf_rsqrt(a.v);
    return chain(a, r, T(-0.5f) * r * r * r);
}
template <class T, int N>
PF_DUAL Dual<T, N> pf_abs(PF_THREAD const Dual<T, N>& a) {
    return chain(a, pf_abs(a.v), pf_select(a.v < T(0.0f), T(-1.0f), T(1.0f)));
}
template <class T, int N>
PF_DUAL Dual<T, N> pf_log(PF_THREAD const Dual<T, N>& a) {
    return chain(a, pf_log(a.v), T(1.0f) / a.v);
}
template <class T, int N>
PF_DUAL Dual<T, N> pf_select(bool c, PF_THREAD const Dual<T, N>& a, PF_THREAD const Dual<T, N>& b) {
    return c ? a : b;
}
#if !defined(__METAL_VERSION__) && !defined(__CUDACC__)
// Lane by lane, for batches.
template <class M, class T, int N>
    requires(!std::is_convertible_v<M, bool>)
PF_DUAL Dual<T, N> pf_select(M c, PF_THREAD const Dual<T, N>& a, PF_THREAD const Dual<T, N>& b) {
    Dual<T, N> r;
    r.v = pf_select(c, a.v, b.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = pf_select(c, a.d[i], b.d[i]);
    }
    return r;
}
#endif
template <class T, int N>
PF_DUAL Dual<T, N> pf_min(PF_THREAD const Dual<T, N>& a, PF_THREAD const Dual<T, N>& b) {
    return pf_select(a < b, a, b);
}
template <class T, int N>
PF_DUAL Dual<T, N> pf_max(PF_THREAD const Dual<T, N>& a, PF_THREAD const Dual<T, N>& b) {
    return pf_select(a > b, a, b);
}
template <class T, int N>
PF_DUAL Dual<T, N> pf_div(PF_THREAD const Dual<T, N>& a, PF_THREAD const Dual<T, N>& b) {
    return a / b;
}
template <class T, int N>
PF_DUAL Dual<T, N> pf_fma(PF_THREAD const Dual<T, N>& a, PF_THREAD const Dual<T, N>& b,
                          PF_THREAD const Dual<T, N>& c) {
    return a * b + c;
}
template <class T, int N>
PF_DUAL Dual<T, N> pf_atan2(PF_THREAD const Dual<T, N>& y, PF_THREAD const Dual<T, N>& x) {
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
