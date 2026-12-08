// A 3-vector over any lane type T: float, double, or a CPU SIMD batch.
#pragma once

#include "prelude.hpp"

namespace pf {

template <class T>
struct V3 {
    T x, y, z;
};

template <class T>
PF_FN V3<T> make_v3(T x, T y, T z) {
    V3<T> v;
    v.x = x;
    v.y = y;
    v.z = z;
    return v;
}
template <class T>
PF_FN V3<T> operator+(V3<T> a, V3<T> b) {
    return make_v3(a.x + b.x, a.y + b.y, a.z + b.z);
}
template <class T>
PF_FN V3<T> operator-(V3<T> a, V3<T> b) {
    return make_v3(a.x - b.x, a.y - b.y, a.z - b.z);
}
template <class T>
PF_FN V3<T> operator*(V3<T> a, T s) {
    return make_v3(a.x * s, a.y * s, a.z * s);
}
template <class T>
PF_FN T dot(V3<T> a, V3<T> b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <class T>
PF_FN V3<T> cross(V3<T> a, V3<T> b) {
    return make_v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

}  // namespace pf
