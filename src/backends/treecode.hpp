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
#include "core/backend.hpp"
#include "kernels/expansion.hpp"

namespace potflow::detail {

// The expansion order p: set by the kernels' generated code (tools/gen_expansion.py).
constexpr int kTreeOrder = pf::kExpansionOrder;
constexpr int kTreeTerms = (kTreeOrder + 1) * (kTreeOrder + 2) * (kTreeOrder + 3) / 6;
// Gradients take the terms to one order more for the clusters' centres (pf::TaylorExt): kTreeTop
// of order p + 1 after the kTreeTerms.
constexpr int kTreeExt = (kTreeOrder + 2) * (kTreeOrder + 3) * (kTreeOrder + 4) / 6;
constexpr int kTreeTop = kTreeExt - kTreeTerms;
constexpr std::size_t kTreeGroup = 32;  // targets per group (a GPU warp or SIMD-group)
// Wake strips' clusters open at this fraction of theta. Downstream, where they look like lines of
// two-dimensional doublets, their expansions err about 3.5 times as much as a panel cluster's at
// the same ratio, and a wing's lift feels the strips near its trailing edge: against direct strips
// a 128,636-panel wing's lift moved 9e-4 at 0.75 and 9e-5 at 0.5, an aircraft's (81,558 panels)
// 2.7e-4 at 0.5, with Cp within 2e-4 RMS.
constexpr double kStripTheta = 0.5;

// The multi-indices k of the expansion, by order then lexicographically, and for the Taylor
// recurrence the terms k - e_i and k - 2 e_i (kTreeTerms where they do not exist); for the
// centres' derivatives, k + e_i among the terms to order p + 1.
struct TreeTerms {
    std::array<std::array<int, 3>, kTreeTerms> k{};
    std::array<std::array<int, 3>, kTreeTerms> minus1{};
    std::array<std::array<int, 3>, kTreeTerms> minus2{};
    std::array<std::array<int, 3>, kTreeTerms> plus1{};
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
            // In the order m + 1 block, which runs as the order m one does, k_x then k_y falling.
            auto k3 = t.k[i];
            k3[a] += 1;
            const int o = m + 1, x = o - k3[0];
            t.plus1[i][a] = o * (o + 1) * (o + 2) / 6 + x * (x + 1) / 2 + x - k3[1];
        }
        t.c1[i] = m > 0 ? static_cast<float>(2 * m - 1) / static_cast<float>(m) : 0.0f;
        t.c2[i] = m > 0 ? static_cast<float>(m - 1) / static_cast<float>(m) : 0.0f;
    }
    return t;
}
inline constexpr TreeTerms kTerms = make_tree_terms();
static_assert(kTreeTerms == pf::kExpansionTerms && kTreeExt == pf::kExpansionExt);

struct TreeCode {
    std::size_t nodes = 0;
    double theta = 0;                    // the opening angle the lists were made for
    std::vector<float> center;           // 4 per node: expansion centre, radius
    std::vector<double> radius;          // the radii, unrounded
    std::vector<std::int32_t> left, right;  // children; -1 for leaves
    // The panels' vertices that set each centre, (the bounding box's middle): per axis the low
    // side's then the high side's, as 3 j + k for sorted panel j's vertex k. For gradients.
    std::vector<std::uint32_t> extreme;
    // The upward pass on CPUs: subtrees in parallel, then the nodes above them (children first);
    // on GPUs: the leaves, then the other nodes a level at a time from the deepest.
    std::vector<std::uint32_t> subtrees, top;
    std::vector<std::uint32_t> leaves, leaf_range;  // leaf_range: (begin, end) of each leaf's panels
    std::vector<std::uint32_t> level_offset, level;
    // Per sorted panel, made with kTreeBasis: int h^k dA about its leaf's centre, each term.
    std::vector<float> basis;
    // Interaction lists, per group g of targets [g kTreeGroup, (g + 1) kTreeGroup):
    std::vector<std::uint32_t> far_offset, far;    // clusters by expansion
    std::vector<std::uint32_t> near_offset, near;  // panel ranges (begin, end), panel by panel

    // Wake strips' clusters: the nodes of PanelData::strip_tree, with the expansions of
    // pf::strip_taylor in the frame whose rows u1, u2, e `frame` holds, e the wake direction. A
    // cluster acts on targets far from the ray from its centre along e (kStripTheta). Per node:
    // centre and radius as `center`'s, children, its strips [range[2a], range[2a + 1]), and from
    // row table_offset[a] of strip_table each of them's unit moments about its centre.
    std::size_t strip_nodes = 0;
    float frame[9] = {};
    std::vector<float> strip_center;
    std::vector<double> strip_radius;
    std::vector<std::int32_t> strip_left, strip_right;
    std::vector<std::uint32_t> strip_range, strip_table_offset;
    std::vector<float> strip_table;
    std::vector<std::uint32_t>
        strip_extreme;  // as extreme's, 2 j + e: strip j's end a (0) or b (1)
    // Per group, as far and near: strip clusters by expansion, and strip ranges strip by strip.
    std::vector<std::uint32_t> strip_far_offset, strip_far, strip_near_offset, strip_near;
};

// What make_treecode adds to the clusters: the interaction lists for d's own targets (then d.npad
// must be a multiple of kTreeGroup), which field points do without; and the panels' integrals
// (TreeCode::basis) for upward passes on the host, which GPUs form from their panel records.
enum TreeParts : unsigned { kTreeLists = 1, kTreeBasis = 2 };

// The clusters for d's tree, with `parts`.
TreeCode make_treecode(const PanelData& d, double theta, unsigned parts = kTreeLists | kTreeBasis);

// Field points for the velocity, in Morton (Z-curve) order, so that each group of
// kTreeGroup consecutive ones is compact and shares interaction lists. As two floats each (to
// about 48 bits, as targets are), padded to a multiple of kTreeGroup with the last point.
struct FieldPoints {
    std::size_t m = 0, mpad = 0;
    std::vector<std::uint32_t> order;  // sorted position -> original point
    std::vector<std::uint32_t> cuts;   // where parts of groups begin (group_lists)
    std::vector<std::uint8_t> part;    // per sorted point: its part of its group, from 0
    // Sorted: x, y, z, then their rounding errors, mpad each; in `own` unless the caller gave a
    // buffer of its own.
    float* xyz = nullptr;
    std::vector<float> own;

    FieldPoints() = default;
    FieldPoints(const FieldPoints&) = delete;
    FieldPoints& operator=(const FieldPoints&) = delete;
    FieldPoints(FieldPoints&&) = default;
    FieldPoints& operator=(FieldPoints&&) = default;
    [[nodiscard]] const float* x() const { return xyz; }
    [[nodiscard]] const float* y() const { return xyz + mpad; }
    [[nodiscard]] const float* z() const { return xyz + 2 * mpad; }
    [[nodiscard]] const float* lx() const { return xyz + 3 * mpad; }
    [[nodiscard]] const float* ly() const { return xyz + 4 * mpad; }
    [[nodiscard]] const float* lz() const { return xyz + 5 * mpad; }
};
// The padded count for m points, and the points (at map.to_solved(p)) sorted, their coordinates
// into `into` (6 x the padded count floats) if given: a GPU's own buffer, saving a copy.
std::size_t field_padded(std::size_t m);
// The bits of sort_points' keys for m points: each point's index in the lowest `index`, above
// them its Morton code at `axis` bits an axis.
struct MortonBits {
    int index, axis;
};
MortonBits morton_bits(std::size_t m);
FieldPoints sort_points(const Vec3d* points, std::size_t m, const FieldMap& map = {},
                        float* into = nullptr);

// Interaction lists for groups [g0, g1) of field points, as TreeCode's for its targets and with
// its theta. The gradient's error is an order of theta larger than the potential's, but on a
// million points about spheres, wings and an aircraft the velocity's RMS stays within 1.4e-4 of
// the freestream's, and that mostly the far field's point panels', which direct sums share.
struct FieldLists {
    std::vector<std::uint32_t> far_offset, far, near_offset, near;
    std::vector<std::uint32_t> strip_far_offset, strip_far, strip_near_offset, strip_near;
};
FieldLists field_lists(const PanelData& d, const TreeCode& t, const FieldPoints& p,
                       std::size_t g0, std::size_t g1);

// Moments of k strength vectors s (k x n, sorted) for every cluster, as (vector, node, term)
// floats (k nodes kTreeTerms of them): of doublet layers if doublet, else of source layers. work
// is scratch space, kept between calls.
void tree_moments(const PanelData& d, const TreeCode& t, const float* s, int k, bool doublet,
                  float* moments, std::vector<double>& work);

// The strip clusters' moments for k strength vectors sw (k x d.strips.size()), as (vector, node,
// term) floats.
void strip_moments(const PanelData& d, const TreeCode& t, const float* sw, int k, float* moments);

// Interaction lists turned around, for the operators' transposes (gradients): per leaf (in panel
// order), per cluster, per strip and per strip cluster, the groups of targets whose lists hold it,
// in increasing order. Per group lists' offset arrays have one entry per group and one more.
struct InverseLists {
    std::vector<std::uint32_t> leaf;  // the leaves' nodes, in panel order
    std::vector<std::uint32_t> near_offset, near, far_offset, far;
    std::vector<std::uint32_t> strip_near_offset, strip_near, strip_far_offset, strip_far;
};
template <class Lists>
InverseLists invert_lists(const PanelData& d, const TreeCode& t, const Lists& lists,
                          std::size_t groups);

// The transposes of tree_moments and strip_moments: given the moments' cotangents L (vector,
// node, term; changed), the strengths' (k x n, sorted) are added to doublet for doublet layers'
// moments and to source for source layers' (either may be null), and to zw (k x strips).
void tree_moments_transposed(const PanelData& d, const TreeCode& t, double* L, int k,
                             double* doublet, double* source);
void strip_moments_transposed(const PanelData& d, const TreeCode& t, const double* L, int k,
                              double* zw);

// The shape derivatives through the moments (Backend::shape). Given the cotangents L of one
// vector's moments (per node; changed: pushed down to the leaves), gv (9 per sorted panel) gains
// each panel's d/dv_k of L_leaf . (sigma_j source layer - mu_j doublet layer), its integrals about
// its leaf's centre differentiated (pf::panel_integrals). Given the strip clusters' SL, gs (6 per
// strip) gains d/da and d/db of -sw_j SL_a . (strip j's moments about a) for each cluster a, and
// the result is the sum of their moments about a's centre, (a_j - c) x d/da + (b_j - c) x d/db.
void tree_moments_shape(const PanelData& d, const TreeCode& t, double* L, const float* mu,
                        const float* sigma, double* gv);
Vec3d strip_moments_shape(const PanelData& d, const TreeCode& t, const double* SL,
                          const float* sw, double* gs);

// The shape derivatives through the clusters' centres, which follow the panels (bounding boxes):
// the far field's terms' derivatives with respect to them (pf::TaylorExt), at the vertices that
// set them, half each to the box's low and high one along each axis. Given T, the cotangents of the
// expansions' terms of order p + 1 (kTreeTop per node) as L is of those to order p, and the
// moments (per node, terms, floats) of sigma's source layers less mu's doublet layers, as
// tree_moments_shape's: gv gains them. Given the strip clusters' ST and their moments of unit
// strips weighted by sw (strip_moments'), as strip_moments_shape's: gs gains them, and as a
// cluster's terms' moments are about its centre, they add none for the wake direction.
void tree_centres_shape(const TreeCode& t, const double* T, const float* moments, double* gv);
void strip_centres_shape(const TreeCode& t, const double* ST, const float* moments, double* gs);

}  // namespace potflow::detail
