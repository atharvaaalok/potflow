// SIMD batches of floats for the CPU backend, on GCC/Clang vector extensions.
//
// Batch<W> holds W float lanes and provides the primitives the single-source kernels call
// (pf_sqrt, pf_select, ...), found by argument-dependent lookup, so src/kernels compile unchanged
// for any width. The compiler lowers each operation to the target's instructions: NEON (W = 4),
// AVX2 (W = 8) or AVX-512 (W = 16), chosen per translation unit (see simd_width.hpp).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__SSE2__)
#include <immintrin.h>
#endif

#include "kernels/prelude.hpp"

namespace pf {

// The vector types of each width. GCC ignores vector_size when the size depends on a template
// parameter, so every width is spelled out.
template <int W>
struct VectorTypes;
template <>
struct VectorTypes<4> {
    typedef float f __attribute__((vector_size(16)));
    typedef std::int32_t i __attribute__((vector_size(16)));
};
template <>
struct VectorTypes<8> {
    typedef float f __attribute__((vector_size(32)));
    typedef std::int32_t i __attribute__((vector_size(32)));
};
template <>
struct VectorTypes<16> {
    typedef float f __attribute__((vector_size(64)));
    typedef std::int32_t i __attribute__((vector_size(64)));
};

template <int W>
struct Batch;

template <int W>
struct IBatch {
    typedef typename VectorTypes<W>::i vec;
    vec v;
    IBatch() = default;
    PF_FN IBatch(std::int32_t s) : v(vec{} + s) {}
    PF_FN explicit IBatch(vec x) : v(x) {}
    friend PF_FN IBatch operator+(IBatch a, IBatch b) { return IBatch(a.v + b.v); }
    friend PF_FN IBatch operator-(IBatch a, IBatch b) { return IBatch(a.v - b.v); }
    friend PF_FN IBatch operator&(IBatch a, IBatch b) { return IBatch(a.v & b.v); }
    friend PF_FN IBatch operator>>(IBatch a, int s) { return IBatch(a.v >> s); }
};

template <int W>
struct Mask;

template <int W>
PF_FN Mask<W> operator==(IBatch<W> a, IBatch<W> b) {
    return {a.v == b.v};
}

// Lane masks: all bits set for true.
template <int W>
struct Mask {
    typename IBatch<W>::vec v;
    friend PF_FN Mask operator&(Mask a, Mask b) { return {a.v & b.v}; }
    friend PF_FN Mask operator|(Mask a, Mask b) { return {a.v | b.v}; }
    friend PF_FN Mask operator!(Mask a) { return {~a.v}; }
};

template <int W>
struct Batch {
    typedef typename VectorTypes<W>::f vec;
    vec v;
    Batch() = default;
    // s - 0 is s for every float (0 + s is not, for s = -0), so this folds to a broadcast.
    PF_FN Batch(float s) : v(s - vec{}) {}
    PF_FN explicit Batch(vec x) : v(x) {}
    PF_FN explicit Batch(IBatch<W> i) : v(__builtin_convertvector(i.v, vec)) {}

    static PF_FN Batch load(const float* p) {
        Batch b;
        std::memcpy(&b.v, p, sizeof b.v);
        return b;
    }
    PF_FN void store(float* p) const { std::memcpy(p, &v, sizeof v); }
    PF_FN float operator[](int i) const { return v[i]; }

    friend PF_FN Batch operator+(Batch a, Batch b) { return Batch(a.v + b.v); }
    friend PF_FN Batch operator-(Batch a, Batch b) { return Batch(a.v - b.v); }
    friend PF_FN Batch operator*(Batch a, Batch b) { return Batch(a.v * b.v); }
    friend PF_FN Batch operator/(Batch a, Batch b) { return Batch(a.v / b.v); }
    friend PF_FN Batch operator-(Batch a) { return Batch(-a.v); }
    friend PF_FN Mask<W> operator<(Batch a, Batch b) { return {a.v < b.v}; }
    friend PF_FN Mask<W> operator>(Batch a, Batch b) { return {a.v > b.v}; }
    friend PF_FN Mask<W> operator<=(Batch a, Batch b) { return {a.v <= b.v}; }
    friend PF_FN Mask<W> operator>=(Batch a, Batch b) { return {a.v >= b.v}; }
};

template <int W>
PF_FN Batch<W> pf_select(Mask<W> m, Batch<W> a, Batch<W> b) {
    typedef typename IBatch<W>::vec iv;
    return Batch<W>(
        __builtin_bit_cast(typename Batch<W>::vec, (m.v & __builtin_bit_cast(iv, a.v)) |
                                                       (~m.v & __builtin_bit_cast(iv, b.v))));
}
template <int W>
PF_FN Batch<W> pf_abs(Batch<W> a) {
    typedef typename IBatch<W>::vec iv;
    return Batch<W>(
        __builtin_bit_cast(typename Batch<W>::vec, __builtin_bit_cast(iv, a.v) & 0x7fffffff));
}
template <int W>
PF_FN Batch<W> pf_min(Batch<W> a, Batch<W> b) {
    return pf_select(a < b, a, b);
}
template <int W>
PF_FN Batch<W> pf_max(Batch<W> a, Batch<W> b) {
    return pf_select(a > b, a, b);
}
template <int W>
PF_FN Batch<W> pf_sqrt(Batch<W> a) {
#if defined(__clang__)
    return Batch<W>(__builtin_elementwise_sqrt(a.v));
#else
    Batch<W> r;
    for (int i = 0; i < W; ++i) {
        r.v[i] = __builtin_sqrtf(a.v[i]);
    }
    return r;
#endif
}
// Reciprocal square root from the hardware estimate plus Newton steps (about 23 bits), much faster
// than a square root and a division. Positive normal inputs only.
template <int W>
PF_FN Batch<W> pf_rsqrt(Batch<W> a) {
#if defined(__ARM_NEON)
    if constexpr (W == 4) {
        const float32x4_t x = __builtin_bit_cast(float32x4_t, a.v);
        float32x4_t e = vrsqrteq_f32(x);
        e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(x, e), e));
        e = vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(x, e), e));
        return Batch<W>(__builtin_bit_cast(typename Batch<W>::vec, e));
    }
#endif
#if defined(__AVX512F__)
    if constexpr (W == 16) {
        const Batch<W> e(__builtin_bit_cast(typename Batch<W>::vec,
                                            _mm512_rsqrt14_ps(__builtin_bit_cast(__m512, a.v))));
        return e * (Batch<W>(1.5f) - Batch<W>(0.5f) * a * e * e);
    }
#endif
#if defined(__AVX__)
    if constexpr (W == 8) {
        const Batch<W> e(__builtin_bit_cast(typename Batch<W>::vec,
                                            _mm256_rsqrt_ps(__builtin_bit_cast(__m256, a.v))));
        return e * (Batch<W>(1.5f) - Batch<W>(0.5f) * a * e * e);
    }
#endif
#if defined(__SSE2__)
    if constexpr (W == 4) {
        const Batch<W> e(__builtin_bit_cast(typename Batch<W>::vec,
                                            _mm_rsqrt_ps(__builtin_bit_cast(__m128, a.v))));
        return e * (Batch<W>(1.5f) - Batch<W>(0.5f) * a * e * e);
    }
#endif
    return Batch<W>(1.0f) / pf_sqrt(a);
}
template <int W>
PF_FN Batch<W> pf_div(Batch<W> a, Batch<W> b) {
    return a / b;
}
// a * b + c with one rounding.
template <int W>
PF_FN Batch<W> pf_fma(Batch<W> a, Batch<W> b, Batch<W> c) {
#if defined(__clang__)
    return Batch<W>(__builtin_elementwise_fma(a.v, b.v, c.v));
#else
    Batch<W> r;
    for (int i = 0; i < W; ++i) {
        r.v[i] = __builtin_fmaf(a.v[i], b.v[i], c.v[i]);
    }
    return r;
#endif
}
template <int W>
PF_FN IBatch<W> pf_as_int(Batch<W> a) {
    return IBatch<W>(__builtin_bit_cast(typename IBatch<W>::vec, a.v));
}
template <int W>
PF_FN Batch<W> pf_as_float(IBatch<W> a) {
    return Batch<W>(__builtin_bit_cast(typename Batch<W>::vec, a.v));
}
template <int W>
PF_FN Batch<W> pf_log(Batch<W> a) {
    return poly_log<Batch<W>, IBatch<W>>(a);
}
template <int W>
PF_FN Batch<W> pf_atan2(Batch<W> y, Batch<W> x) {
    return poly_atan2(y, x);
}

// Whether any lane is set: one test instruction where the target has one (compilers do not find
// it themselves: GCC reduced 16 lanes one by one, costing more than the kernel's arithmetic).
template <int W>
PF_FN bool pf_any(Mask<W> m) {
#if defined(__AVX512F__)
    if constexpr (W == 16) {
        const __m512i x = __builtin_bit_cast(__m512i, m.v);
        return _mm512_test_epi32_mask(x, x) != 0;
    }
#endif
#if defined(__AVX__)
    if constexpr (W == 8) {
        const __m256i x = __builtin_bit_cast(__m256i, m.v);
        return _mm256_testz_si256(x, x) == 0;
    }
#endif
#if defined(__SSE2__)
    if constexpr (W == 4) {
        return _mm_movemask_ps(__builtin_bit_cast(__m128, m.v)) != 0;
    }
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
    if constexpr (W == 4) {
        return vmaxvq_u32(__builtin_bit_cast(uint32x4_t, m.v)) != 0;
    }
#endif
    std::int32_t lanes[W];
    std::memcpy(lanes, &m.v, sizeof lanes);
    std::int32_t r = 0;
    for (int i = 0; i < W; ++i) {
        r |= lanes[i];
    }
    return r != 0;
}

}  // namespace pf
