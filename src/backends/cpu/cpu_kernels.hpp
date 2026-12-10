// Data layout and entry points of the CPU SIMD kernels, compiled once per instruction set.
#pragma once

#include <cstddef>

#include "backends/panel_data.hpp"
#include "backends/treecode.hpp"

namespace potflow::detail::cpu {

using Data = PanelData;

struct Kernels {
    const char* isa;
    int width;
    // y (k x npad, sorted) = A s, with s (k x n, sorted) and strip strengths sw (k x strips).
    void (*apply)(const Data&, const float* s, const float* sw, double* y, int k);
    // b (k x npad, sorted) = S sigma, sigma (k x n, sorted).
    void (*source)(const Data&, const float* sigma, double* b, int k);
    // The same with the treecode: clusters in each group's far list act through their moments
    // (vector, node, term; see tree_moments), and strip clusters through strip_moments' likewise;
    // npad is a multiple of kTreeGroup.
    void (*apply_tree)(const Data&, const TreeCode&, const float* moments,
                       const float* strip_moments, const float* s, const float* sw, double* y,
                       int k);
    void (*source_tree)(const Data&, const TreeCode&, const float* moments, const float* sigma,
                        double* b, int k);
    // Gradient of the potential (times 4 pi) at m points, each as two floats (hi xyz then lo xyz),
    // for one solution.
    void (*velocity)(const Data&, const float* points, std::size_t m, const float* mu,
                     const float* sw, const float* sigma, double* grad);
    // The same with the treecode, for groups [g0, g1) of field points p and their lists l: far
    // clusters by their moments (one vector: the doublet layer's less the source layer's) and
    // strip clusters by theirs, near panels and strips directly. grad holds those groups' points,
    // sorted.
    void (*velocity_tree)(const Data&, const TreeCode&, const float* moments,
                          const float* strip_moments, const FieldPoints& p, const FieldLists& l,
                          std::size_t g0, std::size_t g1, const float* mu, const float* sw,
                          const float* sigma, double* grad);
};

const Kernels& kernels_generic();
#if defined(__x86_64__) || defined(_M_X64)
const Kernels& kernels_avx2();
const Kernels& kernels_avx512();
#endif

// The widest kernels this CPU runs; POTFLOW_CPU_ISA=generic|avx2|avx512 overrides.
const Kernels& best_kernels();

}  // namespace potflow::detail::cpu
