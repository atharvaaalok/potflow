// Data layout and entry points of the CPU SIMD kernels, compiled once per instruction set.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace potflow::detail::cpu {

// One source panel in one 64-byte cache line: what every target lane reads for it.
struct alignas(64) PanelRecord {
    float v0[3], v1[3], v2[3];
    float area[3];  // area vector A n
    float c[3];     // centroid
    float far2;     // squared distance beyond which the point forms are used
};
static_assert(sizeof(PanelRecord) == 64);

struct StripRecord {
    float a[3], b[3];
};

// Panels sorted along a Morton curve, so that consecutive targets are close together and a SIMD
// batch of them tends to be uniformly near or far from a source panel.
struct Data {
    std::size_t n = 0;                 // body panels
    std::size_t npad = 0;              // n rounded up to the SIMD width
    std::vector<std::uint32_t> order;  // sorted position -> original panel
    std::vector<std::uint32_t> rank;   // original panel -> sorted position
    std::vector<PanelRecord> panels;   // sorted
    std::vector<float> tx, ty, tz;     // collocation points (centroids), sorted, padded to npad
    std::vector<StripRecord> strips;
    std::vector<std::uint32_t> strip_upper, strip_lower;  // sorted positions
    float dir[3] = {1, 0, 0};                             // wake direction
};

struct Kernels {
    const char* isa;
    int width;
    // y (k x npad, sorted) = A s, with s (k x n, sorted) and strip strengths sw (k x strips).
    void (*apply)(const Data&, const float* s, const float* sw, double* y, int k);
    // b (k x npad, sorted) = S sigma, sigma (k x n, sorted).
    void (*source)(const Data&, const float* sigma, double* b, int k);
    // Gradient of the potential (times 4 pi) at m points (xyz interleaved), for one solution.
    void (*velocity)(const Data&, const float* points, std::size_t m, const float* mu,
                     const float* sw, const float* sigma, double* grad);
};

const Kernels& kernels_generic();
#if defined(__x86_64__) || defined(_M_X64)
const Kernels& kernels_avx2();
const Kernels& kernels_avx512();
#endif

// The widest kernels this CPU runs; POTFLOW_CPU_ISA=generic|avx2|avx512 overrides.
const Kernels& best_kernels();

}  // namespace potflow::detail::cpu
