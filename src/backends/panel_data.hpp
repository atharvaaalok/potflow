// The float panel data every fast backend (CPU SIMD, Metal, CUDA) evaluates its kernels on.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/geometry.hpp"
#include "core/kdtree.hpp"

namespace potflow::detail {

// Thin sheets' rows take the kernels' derivatives, one order more singular, and their operator
// magnifies smooth errors such as lift's: the far-field approximations that suit closed bodies
// would cost them 0.2-0.5% of CLa at 20k panels. Their targets therefore take the exact kernels
// out to twice the far-field radius (far2 times this) and, in the treecode, clusters at most this
// fraction of theta (a flat plate of 20k panels: CLa within 0.06% of exact panel integrals,
// against 0.54% at theta 0.4 and far_field 10).
inline constexpr float kSheetFar2 = 4.0f;
inline constexpr double kSheetTheta = 0.6;

// One source panel in one 64-byte cache line: what every target reads for it. The GPU kernels
// declare the same layout.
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

// Panels per k-d tree leaf at most: the smallest clusters the treecode considers. Small leaves keep
// the near lists short (129k-panel wing: 8 instead of 16 makes the operator 7% faster on an M4 Max
// GPU and 10% on its CPU, as accurate).
constexpr std::size_t kLeafSize = 8;

// Panels in the order of a k-d tree over their centroids, so that consecutive targets are close
// together and a batch of them (SIMD lanes, a GPU SIMD-group) tends to be uniformly near or far
// from a source panel, and every tree node is a range of consecutive panels. Fields passed to the
// kernels are in this sorted order.
struct PanelData {
    std::size_t n = 0;                 // body panels
    std::size_t npad = 0;              // n rounded up to the batch width
    std::vector<std::uint32_t> order;  // sorted position -> original panel
    std::vector<std::uint32_t> rank;   // original panel -> sorted position
    std::vector<KdTree::Node> tree;    // node k holds the sorted panels [begin, end); 0 is the root
    std::vector<PanelRecord> panels;   // sorted
    std::vector<float> area;           // |area vector| of each panel, sorted
    std::vector<float> size;           // centroid-to-farthest-vertex distance, sorted
    std::vector<float> tx, ty, tz;     // collocation points (centroids), sorted, padded to npad
    // Thin sheets' targets (Neumann rows) take every kernel's derivative along their scaled normal
    // (Geometry::sheet), zero at other targets; sorted, padded to npad, and empty without sheets.
    std::vector<float> qx, qy, qz;
    std::vector<StripRecord> strips;
    std::vector<std::uint32_t> strip_upper, strip_lower;  // sorted positions; lower may be kNoPanel
    float dir[3] = {1, 0, 0};                             // wake direction
};

// Panels farther than far_field_ratio panel radii from a target use the point forms.
PanelData make_panel_data(const Geometry& geometry, double far_field_ratio, std::size_t width);

// out (k x n, sorted, float) <- x (k x n, original order).
void gather_sorted(const PanelData& d, const double* x, int k, float* out);

// sw (k x strips) <- mu[upper] - mu[lower] of each strip (mu[upper] without a lower panel), from s
// (k x n, sorted).
void strip_strengths(const PanelData& d, const float* s, int k, float* sw);

}  // namespace potflow::detail
