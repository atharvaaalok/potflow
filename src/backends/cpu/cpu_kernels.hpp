// Data layout and entry points of the CPU SIMD kernels, compiled once per instruction set.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/blocks.hpp"
#include "backends/panel_data.hpp"
#include "backends/treecode.hpp"

namespace potflow::detail::cpu {

using Data = PanelData;

// The block preconditioner (src/backends/blocks.hpp) on CPUs: block b's LU factors, column-major
// with its rows padded with zeros to a multiple of kRows (whole SIMD batches, every width), at
// values + at[b]; row q of them is the block's row perm[layout.offset[b] + q] (partial pivoting).
struct BlockFactors {
    static constexpr std::size_t kRows = 16;
    static std::size_t rows(std::size_t s) { return (s + kRows - 1) / kRows * kRows; }

    double reach = 0;
    BlockLayout layout;
    std::vector<std::uint64_t> at;
    std::unique_ptr<float[]> values;  // null: none (they would not fit)
    std::vector<std::uint16_t> perm;
};

// The kernels' transposes, for gradients (cpu_adjoint.cpp). lambda (k x npad, sorted, float) is
// zero past the targets; z (k x n, sorted) and zw (k x strips) gain the transposes' panel and strip
// parts. With the treecode the far clusters' parts go into L and the strip clusters' into SL
// instead, as cotangents of their moments (vector, node, term; for tree_moments_transposed and
// strip_moments_transposed).
struct AdjointKernels {
    void (*apply)(const Data&, const float* lambda, double* z, double* zw, int k);
    void (*source)(const Data&, const float* lambda, double* z, int k);
    void (*apply_tree)(const Data&, const TreeCode&, const InverseLists&, const float* lambda,
                       double* z, double* zw, double* L, double* SL, int k);
    void (*source_tree)(const Data&, const TreeCode&, const InverseLists&, const float* lambda,
                        double* z, double* L, int k);
    // velocity's and velocity_tree's, for weights w (3 per point, as grad) on the gradient: the
    // doublets' part into z_mu, the sources' into z_sigma, the strips' into zw; with the treecode,
    // the far clusters' (of the doublet layer's moments less the source layer's) into L and SL.
    void (*velocity)(const Data&, const float* points, std::size_t m, const double* w,
                     double* z_mu, double* z_sigma, double* zw);
    void (*velocity_tree)(const Data&, const TreeCode&, const FieldPoints& p,
                          const InverseLists& l, std::size_t g0, std::size_t g1, const double* w,
                          double* z_mu, double* z_sigma, double* zw, double* L, double* SL);
    // The block preconditioner's transpose, M^-T r: blocks overlap, so each block's part goes to
    // its panels in buf (k x the layout's panels), for the caller to sum over each unknown's.
    void (*solve_blocks)(const Data&, const BlockFactors& f, const double* r, double* buf, int k);
};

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
    // Assembles every block of f.layout from the exact doublet kernels between its panels (wake
    // strips included, as the operator's) into f.values, and factors it there.
    void (*factor_blocks)(const Data&, BlockFactors& f);
    // z (k x m) = M^-1 r (k x m), both in the unknowns' original order, with f factored.
    void (*solve_blocks)(const Data&, const BlockFactors& f, const double* r, double* z, int k);
    const AdjointKernels& (*adjoint)();
};

const Kernels& kernels_generic();
const AdjointKernels& adjoint_kernels_generic();
#if defined(__x86_64__) || defined(_M_X64)
const Kernels& kernels_avx2();
const Kernels& kernels_avx512();
const AdjointKernels& adjoint_kernels_avx2();
const AdjointKernels& adjoint_kernels_avx512();
#endif

// The widest kernels this CPU runs; POTFLOW_CPU_ISA=generic|avx2|avx512 overrides.
const Kernels& best_kernels();

}  // namespace potflow::detail::cpu
