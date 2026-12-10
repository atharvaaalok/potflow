// Portability layer for the single-source kernels in this directory.
//
// The kernel headers compile unchanged as C++ (CPU), CUDA C++ and Metal Shading Language. They are
// written in the C++14 subset that MSL accepts, pass everything by value, keep no program-scope
// variables, and call only the primitives defined here (pf_sqrt, pf_select, ...). The CPU SIMD
// batch type (src/backends/cpu/batch.hpp) provides the same primitives for vectors, found by
// argument-dependent lookup.
#pragma once

// PF_THREAD qualifies references to locals, which Metal needs (dual.hpp's, too large to copy).
#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#define PF_FN inline
#define PF_THREAD thread
#elif defined(__CUDACC__)
#define PF_FN __host__ __device__ __forceinline__
#define PF_THREAD
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#define PF_FN inline __attribute__((always_inline))
#define PF_THREAD
#endif

namespace pf {

#if defined(__METAL_VERSION__)

PF_FN float pf_sqrt(float x) { return metal::precise::sqrt(x); }
PF_FN float pf_rsqrt(float x) { return metal::precise::rsqrt(x); }
PF_FN float pf_abs(float x) { return metal::abs(x); }
PF_FN float pf_min(float a, float b) { return metal::min(a, b); }
PF_FN float pf_max(float a, float b) { return metal::max(a, b); }
PF_FN float pf_select(bool c, float a, float b) { return c ? a : b; }
PF_FN float pf_log(float x) { return metal::precise::log(x); }
PF_FN float pf_div(float a, float b) { return metal::precise::divide(a, b); }
PF_FN float pf_fma(float a, float b, float c) { return metal::fma(a, b, c); }
PF_FN int pf_as_int(float x) { return as_type<int>(x); }
PF_FN float pf_as_float(int i) { return as_type<float>(i); }

#elif defined(__CUDACC__)

PF_FN float pf_sqrt(float x) { return sqrtf(x); }
PF_FN float pf_rsqrt(float x) { return rsqrtf(x); }
PF_FN float pf_abs(float x) { return fabsf(x); }
PF_FN float pf_min(float a, float b) { return fminf(a, b); }
PF_FN float pf_max(float a, float b) { return fmaxf(a, b); }
PF_FN float pf_select(bool c, float a, float b) { return c ? a : b; }
PF_FN float pf_log(float x) { return logf(x); }
PF_FN float pf_div(float a, float b) { return a / b; }
PF_FN float pf_fma(float a, float b, float c) { return fmaf(a, b, c); }
PF_FN int pf_as_int(float x) { return __float_as_int(x); }
PF_FN float pf_as_float(int i) { return __int_as_float(i); }

PF_FN double pf_sqrt(double x) { return sqrt(x); }
PF_FN double pf_rsqrt(double x) { return rsqrt(x); }
PF_FN double pf_abs(double x) { return fabs(x); }
PF_FN double pf_min(double a, double b) { return fmin(a, b); }
PF_FN double pf_max(double a, double b) { return fmax(a, b); }
PF_FN double pf_select(bool c, double a, double b) { return c ? a : b; }
PF_FN double pf_log(double x) { return log(x); }
PF_FN double pf_div(double a, double b) { return a / b; }
PF_FN double pf_fma(double a, double b, double c) { return fma(a, b, c); }

#else

PF_FN float pf_sqrt(float x) { return std::sqrt(x); }
PF_FN float pf_rsqrt(float x) { return 1.0f / std::sqrt(x); }
PF_FN float pf_abs(float x) { return std::fabs(x); }
PF_FN float pf_min(float a, float b) { return a < b ? a : b; }
PF_FN float pf_max(float a, float b) { return a > b ? a : b; }
PF_FN float pf_select(bool c, float a, float b) { return c ? a : b; }
PF_FN float pf_log(float x) { return std::log(x); }
PF_FN float pf_div(float a, float b) { return a / b; }
PF_FN float pf_fma(float a, float b, float c) { return std::fma(a, b, c); }
PF_FN std::int32_t pf_as_int(float x) {
    std::int32_t i;
    std::memcpy(&i, &x, sizeof i);
    return i;
}
PF_FN float pf_as_float(std::int32_t i) {
    float x;
    std::memcpy(&x, &i, sizeof x);
    return x;
}

PF_FN double pf_sqrt(double x) { return std::sqrt(x); }
PF_FN double pf_rsqrt(double x) { return 1.0 / std::sqrt(x); }
PF_FN double pf_abs(double x) { return std::fabs(x); }
PF_FN double pf_min(double a, double b) { return a < b ? a : b; }
PF_FN double pf_max(double a, double b) { return a > b ? a : b; }
PF_FN double pf_select(bool c, double a, double b) { return c ? a : b; }
PF_FN double pf_log(double x) { return std::log(x); }
PF_FN double pf_div(double a, double b) { return a / b; }
PF_FN double pf_fma(double a, double b, double c) { return std::fma(a, b, c); }

#endif

// Whether any lane of a condition holds; SIMD batch types overload it. Kernels branch on it to skip
// rarely needed work.
PF_FN bool pf_any(bool c) { return c; }

}  // namespace pf
