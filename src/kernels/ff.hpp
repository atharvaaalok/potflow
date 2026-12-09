// Float-float arithmetic: a number as the unevaluated sum hi + lo of two floats, about 48 bits.
//
// For the rare kernel evaluations whose result float positions cannot determine, on GPUs without
// fast double precision (Apple's have none). The error-free steps (Knuth's TwoSum, the fused
// multiply-add's TwoProd) need IEEE rounding with no reassociation. Sums are safe everywhere; the
// CPU kernels allow contraction of products into sums across statements (-ffp-contract=fast), so
// they use double for float-float products.
#pragma once

#include "vec.hpp"

namespace pf {

template <class T>
struct FF {
    T hi, lo;
};

template <class T>
PF_FN FF<T> make_ff(T hi, T lo) {
    FF<T> r;
    r.hi = hi;
    r.lo = lo;
    return r;
}

// a + b exactly (Knuth).
template <class T>
PF_FN FF<T> two_sum(T a, T b) {
    const T s = a + b;
    const T bb = s - a;
    const T e = (a - (s - bb)) + (b - bb);
    return make_ff(s, e);
}

// a + b exactly, for |a| >= |b| (Dekker).
template <class T>
PF_FN FF<T> quick_two_sum(T a, T b) {
    const T s = a + b;
    return make_ff(s, b - (s - a));
}

// a * b exactly.
template <class T>
PF_FN FF<T> two_prod(T a, T b) {
    const T p = a * b;
    return make_ff(p, pf_fma(a, b, T(0.0f) - p));
}

// The difference (a + a_lo) - (b + b_lo) of two points held as two floats each, to about 48 bits.
template <class T>
PF_FN FF<T> ff_diff(T a, T a_lo, T b, T b_lo) {
    const FF<T> s = two_sum(a, T(0.0f) - b);
    return two_sum(s.hi, s.lo + (a_lo - b_lo));
}

template <class T>
PF_FN FF<T> ff_add(FF<T> a, FF<T> b) {
    const FF<T> s = two_sum(a.hi, b.hi);
    return quick_two_sum(s.hi, s.lo + (a.lo + b.lo));
}

template <class T>
PF_FN FF<T> ff_neg(FF<T> a) {
    return make_ff(T(0.0f) - a.hi, T(0.0f) - a.lo);
}

template <class T>
PF_FN FF<T> ff_sub(FF<T> a, FF<T> b) {
    return ff_add(a, ff_neg(b));
}

template <class T>
PF_FN FF<T> ff_mul(FF<T> a, FF<T> b) {
    const FF<T> p = two_prod(a.hi, b.hi);
    return quick_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

// 3-vectors of float-float numbers.
template <class T>
struct V3F {
    FF<T> x, y, z;
};

template <class T>
PF_FN V3F<T> make_v3f(FF<T> x, FF<T> y, FF<T> z) {
    V3F<T> v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}

// The point hi + lo.
template <class T>
PF_FN V3F<T> make_v3f(V3<T> hi, V3<T> lo) {
    return make_v3f(make_ff(hi.x, lo.x), make_ff(hi.y, lo.y), make_ff(hi.z, lo.z));
}

template <class T>
PF_FN V3F<T> operator+(V3F<T> a, V3F<T> b) {
    return make_v3f(ff_add(a.x, b.x), ff_add(a.y, b.y), ff_add(a.z, b.z));
}

template <class T>
PF_FN V3F<T> operator-(V3F<T> a, V3F<T> b) {
    return make_v3f(ff_sub(a.x, b.x), ff_sub(a.y, b.y), ff_sub(a.z, b.z));
}

template <class T>
PF_FN FF<T> dot(V3F<T> a, V3F<T> b) {
    return ff_add(ff_add(ff_mul(a.x, b.x), ff_mul(a.y, b.y)), ff_mul(a.z, b.z));
}

template <class T>
PF_FN V3F<T> cross(V3F<T> a, V3F<T> b) {
    return make_v3f(ff_sub(ff_mul(a.y, b.z), ff_mul(a.z, b.y)),
                    ff_sub(ff_mul(a.z, b.x), ff_mul(a.x, b.z)),
                    ff_sub(ff_mul(a.x, b.y), ff_mul(a.y, b.x)));
}

template <class T>
PF_FN T rounded(FF<T> a) {
    return a.hi + a.lo;
}

template <class T>
PF_FN V3<T> rounded(V3F<T> a) {
    return make_v3(rounded(a.x), rounded(a.y), rounded(a.z));
}

}  // namespace pf
