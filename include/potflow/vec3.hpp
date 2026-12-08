// A small 3-vector for geometry work on the host. Kernels use their own types (src/kernels).
#pragma once

#include <cmath>

namespace potflow {

template <class T>
struct Vec3 {
    T x{}, y{}, z{};

    constexpr Vec3& operator+=(const Vec3& o) {
        x += o.x, y += o.y, z += o.z;
        return *this;
    }
    constexpr Vec3& operator-=(const Vec3& o) {
        x -= o.x, y -= o.y, z -= o.z;
        return *this;
    }
    constexpr Vec3& operator*=(T s) {
        x *= s, y *= s, z *= s;
        return *this;
    }
    constexpr T& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    constexpr const T& operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    friend constexpr bool operator==(const Vec3&, const Vec3&) = default;
};

using Vec3d = Vec3<double>;
using Vec3f = Vec3<float>;

template <class T>
constexpr Vec3<T> operator+(Vec3<T> a, const Vec3<T>& b) {
    return a += b;
}
template <class T>
constexpr Vec3<T> operator-(Vec3<T> a, const Vec3<T>& b) {
    return a -= b;
}
template <class T>
constexpr Vec3<T> operator-(const Vec3<T>& a) {
    return {-a.x, -a.y, -a.z};
}
template <class T>
constexpr Vec3<T> operator*(Vec3<T> a, T s) {
    return a *= s;
}
template <class T>
constexpr Vec3<T> operator*(T s, Vec3<T> a) {
    return a *= s;
}
template <class T>
constexpr Vec3<T> operator/(Vec3<T> a, T s) {
    return a *= (T(1) / s);
}
template <class T>
constexpr T dot(const Vec3<T>& a, const Vec3<T>& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <class T>
constexpr Vec3<T> cross(const Vec3<T>& a, const Vec3<T>& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class T>
T norm(const Vec3<T>& a) {
    return std::sqrt(dot(a, a));
}
template <class T>
Vec3<T> normalized(const Vec3<T>& a) {
    const T n = norm(a);
    return n > T(0) ? a / n : Vec3<T>{};
}
template <class U, class T>
constexpr Vec3<U> vec_cast(const Vec3<T>& a) {
    return {static_cast<U>(a.x), static_cast<U>(a.y), static_cast<U>(a.z)};
}

}  // namespace potflow
