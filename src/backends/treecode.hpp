// A treecode for the operators' far field: clusters of source panels act on distant groups of
// targets through Cartesian Taylor expansions of 1/r, so an operator costs O(n log n) rather than
// O(n^2).
//
// A cluster's moments about its centre c are those of its panels' constant source or doublet
// layers: m_k = sum_j sigma_j int h^k dA for sources and sum_j mu_j int n_j . grad_h(h^k) dA for
// doublets, with h = y - c and multi-indices k of order |k| <= p, and its potential at x is
// sum_k a_k(x - c) m_k, where a_k are the Taylor coefficients of 1/|x - c - h| in h (Lindsay &
// Krasny 2001). The panel integrals are exact, so a cluster's error depends only on its size over
// its distance, theta: no panel needs to be in its own far field. Both operators share the
// evaluation; only the moments differ.
//
// Measured on a 37k-panel wing against exact panel integrals (CPU, order 4): theta 0.4 changes Cp
// by 3.5e-3 RMS and CL by 1e-5, against 2.6e-3 and 3e-4 for the dense point forms at
// far_field 10, and solves 3.4 times as fast. Fine meshes of thin wings are harder: a 16,600-panel
// NACA 0004 wing's circulation is 0.33% low at theta 0.4 (0.09% with direct sums). Order 5 cuts
// the treecode's share about threefold but makes an operator 39% slower on CPUs and 22% on Apple
// GPUs; theta 0.3 halves it for a third more time.
//
// Targets go in groups of kTreeGroup consecutive sorted targets, which share interaction lists:
// clusters far enough to use their expansion (radius at most theta times the distance to the
// nearest target), and leaves whose panels are summed one by one as in the dense kernels.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/panel_data.hpp"
#include "kernels/expansion.hpp"

namespace potflow::detail {

// The expansion order p: set by the kernels' generated code (tools/gen_expansion.py).
constexpr int kTreeOrder = pf::kExpansionOrder;
constexpr int kTreeTerms = (kTreeOrder + 1) * (kTreeOrder + 2) * (kTreeOrder + 3) / 6;
constexpr std::size_t kTreeGroup = 32;  // targets per group (a GPU warp or SIMD-group)

// The multi-indices k of the expansion, by order then lexicographically, and for the Taylor
// recurrence the terms k - e_i and k - 2 e_i (kTreeTerms where they do not exist).
struct TreeTerms {
    std::array<std::array<int, 3>, kTreeTerms> k{};
    std::array<std::array<int, 3>, kTreeTerms> minus1{};
    std::array<std::array<int, 3>, kTreeTerms> minus2{};
    std::array<float, kTreeTerms> c1{};  // (2m - 1) / m for the term's order m
    std::array<float, kTreeTerms> c2{};  // (m - 1) / m
};

constexpr TreeTerms make_tree_terms() {
    TreeTerms t;
    int n = 0;
    for (int m = 0; m <= kTreeOrder; ++m) {
        for (int x = m; x >= 0; --x) {
            for (int y = m - x; y >= 0; --y) {
                t.k[static_cast<std::size_t>(n++)] = {x, y, m - x - y};
            }
        }
    }
    auto index = [&t](std::array<int, 3> k) {
        for (int i = 0; i < kTreeTerms; ++i) {
            if (t.k[static_cast<std::size_t>(i)] == k) {
                return i;
            }
        }
        return kTreeTerms;
    };
    for (std::size_t i = 0; i < kTreeTerms; ++i) {
        const int m = t.k[i][0] + t.k[i][1] + t.k[i][2];
        for (std::size_t a = 0; a < 3; ++a) {
            auto k1 = t.k[i], k2 = t.k[i];
            k1[a] -= 1;
            k2[a] -= 2;
            t.minus1[i][a] = k1[a] >= 0 ? index(k1) : kTreeTerms;
            t.minus2[i][a] = k2[a] >= 0 ? index(k2) : kTreeTerms;
        }
        t.c1[i] = m > 0 ? static_cast<float>(2 * m - 1) / static_cast<float>(m) : 0.0f;
        t.c2[i] = m > 0 ? static_cast<float>(m - 1) / static_cast<float>(m) : 0.0f;
    }
    return t;
}
inline constexpr TreeTerms kTerms = make_tree_terms();
static_assert(kTreeTerms == pf::kExpansionTerms);

struct TreeCode {
    std::size_t nodes = 0;
    double theta = 0;                    // the opening angle the lists were made for
    std::vector<float> center;           // 4 per node: expansion centre, radius
    std::vector<double> radius;          // the radii, unrounded
    std::vector<std::int32_t> left, right;  // children; -1 for leaves
    // The upward pass on CPUs: subtrees in parallel, then the nodes above them (children first);
    // on GPUs: the leaves, then the other nodes a level at a time from the deepest.
    std::vector<std::uint32_t> subtrees, top;
    std::vector<std::uint32_t> leaves, leaf_range;  // leaf_range: (begin, end) of each leaf's panels
    std::vector<std::uint32_t> level_offset, level;
    std::vector<float> basis;  // per sorted panel: int h^k dA about its leaf's centre, each term
    // Interaction lists, per group g of targets [g kTreeGroup, (g + 1) kTreeGroup):
    std::vector<std::uint32_t> far_offset, far;    // clusters by expansion
    std::vector<std::uint32_t> near_offset, near;  // panel ranges (begin, end), panel by panel
};

// The clusters and interaction lists for d's tree; d.npad must be a multiple of kTreeGroup.
TreeCode make_treecode(const PanelData& d, double theta);

// Moments of k strength vectors s (k x n, sorted) for every cluster, as (vector, node, term)
// floats (k nodes kTreeTerms of them): of doublet layers if doublet, else of source layers. work
// is scratch space, kept between calls.
void tree_moments(const PanelData& d, const TreeCode& t, const float* s, int k, bool doublet,
                  float* moments, std::vector<double>& work);

}  // namespace potflow::detail
