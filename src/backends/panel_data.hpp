// The float panel data every fast backend (CPU SIMD, Metal, CUDA) evaluates its kernels on.
#pragma once

#include <array>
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
// against 0.54% at theta 0.4 and far_field 10). Closed bodies' Neumann rows, a few near each
// trailing edge, need neither: with or without, a wing's lift agrees to 1e-5.
inline constexpr float kSheetFar2 = 4.0f;
inline constexpr double kSheetTheta = 0.6;

// One source panel in one 64-byte cache line: what every target reads for it. The GPU kernels
// declare the same layout.
//
// Positions are relative to the panel's reference point c, its centroid rounded to float. A
// target held as two floats (t + t_lo, about 48 bits) is at (t - c) + t_lo from it, and the
// vertices at their offsets o_k: both keep float's relative precision at the panel's own scale,
// wherever the panel is. Absolute float coordinates lose that near thin trailing edges, whose
// surfaces come within 1e-5 chord of each other: they rounded a fine wing's circulation by several
// percent.
struct alignas(64) PanelRecord {
    float c[3];                 // centroid, rounded to float
    float far2;                 // squared distance beyond which the point forms are used
    float o0[3], o1[3], o2[3];  // vertices relative to c
    float area[3];              // area vector A n
};
static_assert(sizeof(PanelRecord) == 64);

// The rounding errors of a panel's vertex offsets: with PanelRecord, its vertices to about 48 bits,
// read only for the rare targets float cannot resolve (see pf::solid_angle_r).
struct PanelLo {
    float o0[3], o1[3], o2[3];
};

// A wake strip: its edge's start a and the edge vector l = b - a, each as two floats (to about 48
// bits, as targets are), and 1 / |l|^2.
struct StripRecord {
    float a[3], a_lo[3], l[3], l_lo[3], inv_l2;
};

// Panels per k-d tree leaf at most: the smallest clusters the treecode considers. Small leaves keep
// the near lists short (129k-panel wing: 8 instead of 16 makes the operator 7% faster on an M4 Max
// GPU and 10% on its CPU, as accurate).
constexpr std::size_t kLeafSize = 8;

// Panels in the order of a k-d tree over their centroids, so that consecutive targets are close
// together and a batch of them (SIMD lanes, a GPU SIMD-group) tends to be uniformly near or far
// from a source panel, and every tree node is a range of consecutive panels. Fields passed to the
// kernels are in this sorted order.
//
// Every panel is a source; the targets solved are the unknowns (Geometry::unknowns), all panels
// but mirror images, and come first: the operators' vectors hold m values, the kernels' outputs
// `rows`, and the panels' strengths, n, repeat the unknowns' on their images (gather_sorted).
struct PanelData {
    std::size_t n = 0;                 // body panels: sources
    std::size_t m = 0;                 // unknowns: targets, the first m sorted panels
    std::size_t npad = 0;              // m rounded up to the batch width
    // The operators' rows: the npad targets', then the potentials at the last rows - npad of them
    // again (whole batches), which trailing edges' rows add to theirs (Geometry::trailing).
    std::size_t rows = 0;
    // The sorted target of a row, and the row of a target's potential.
    [[nodiscard]] std::size_t target(std::size_t row) const {
        return row < npad ? row : row - (rows - npad);
    }
    [[nodiscard]] std::size_t potential_row(std::size_t target) const {
        return target + (rows - npad);
    }
    // Trailing edges' rows are the sorted panels [trailing_begin, trailing_end), the unknowns' and
    // then their mirror images'; beside: per row, its three neighbours among them (kNoPanel: none)
    // and the edges it counts.
    std::size_t trailing_begin = 0, trailing_end = 0;
    std::vector<std::array<std::uint32_t, 4>> beside;
    // f(sorted panel, weight) for each interior potential sorted panel s's row adds.
    template <class F>
    void each_potential(std::size_t s, F&& f) const {
        if (s < trailing_begin || s >= trailing_end) {
            return;
        }
        const auto& row = beside[s - trailing_begin];
        f(s, kEdgePotential * row[3]);
        for (std::size_t k = 0; k < 3; ++k) {
            if (row[k] != kNoPanel) {
                f(std::size_t{row[k]}, kEdgePotential);
            }
        }
    }
    std::vector<std::uint32_t> order;  // sorted position -> original panel
    std::vector<std::uint32_t> rank;   // original panel -> sorted position
    // With mirror images: sorted position -> the sorted position of the unknown whose strength it
    // carries (itself for the first m); empty without.
    std::vector<std::uint32_t> unknown;
    std::vector<KdTree::Node> tree;    // node k holds the sorted panels [begin, end); 0 is the root
    std::vector<PanelRecord> panels;   // sorted
    std::vector<PanelLo> lo;           // sorted
    std::vector<float> area;           // |area vector| of each panel, sorted
    std::vector<float> size;           // centroid-to-farthest-vertex distance, sorted
    // Collocation points (centroids), sorted: every panel's (the block preconditioner's rows take
    // images'), padded to npad if that is more (with the last unknown's).
    std::vector<float> tx, ty, tz;
    std::vector<float> lx, ly, lz;  // their rounding errors, likewise
    // Neumann rows' targets take every kernel's derivative along their scaled normal
    // (Geometry::neumann), zero at other targets; as tx, and empty without them. reach: far2's
    // factor for each target, kSheetFar2 at thin sheets' and 1 elsewhere.
    std::vector<float> qx, qy, qz, reach;
    // Wake strips in the order of a k-d tree over their edges' midpoints, strip_tree.
    std::vector<StripRecord> strips;
    std::vector<std::uint32_t> strip_upper, strip_lower;  // sorted positions; lower may be kNoPanel
    std::vector<std::uint32_t> strip_order;               // sorted strip -> the wake's strip
    std::vector<KdTree::Node> strip_tree;
    float dir[3] = {1, 0, 0};                             // wake direction
};

// A point as two floats, hi + lo, to about 48 bits.
inline void split(const Vec3d& v, float* hi, float* lo) {
    for (int k = 0; k < 3; ++k) {
        const double x = k == 0 ? v.x : k == 1 ? v.y : v.z;
        hi[k] = static_cast<float>(x);
        lo[k] = static_cast<float>(x - hi[k]);
    }
}

// A panel's vertices from its record, to float precision at the panel's scale.
inline void vertices(const PanelRecord& p, Vec3d v[3]) {
    const Vec3d c{p.c[0], p.c[1], p.c[2]};
    v[0] = c + Vec3d{p.o0[0], p.o0[1], p.o0[2]};
    v[1] = c + Vec3d{p.o1[0], p.o1[1], p.o1[2]};
    v[2] = c + Vec3d{p.o2[0], p.o2[1], p.o2[2]};
}

// Panels farther than far_field_ratio panel radii from a target use the point forms.
PanelData make_panel_data(const Geometry& geometry, double far_field_ratio, std::size_t width);

// For backends that defer the doublet's precise path (pf::solid_angle_r): the (target, panel)
// pairs that may need it, sorted, and a pair's solid angle in double from the 48-bit positions.
// A pair needs it only when its target is close to one of the panel's edges compared with the
// edge (num^2 + den^2 small against (r0 r1 r2)^2); the pairs are found in double with a margin of
// 100 over the kernels' float test, and leave out thin sheets' targets, whose rows take only
// derivatives; at trailing edges' they correct the potentials' rows (PanelData::rows).
[[nodiscard]] std::vector<std::array<std::uint32_t, 2>> precise_pairs(const PanelData& d);
[[nodiscard]] double precise_solid_angle(const PanelData& d, std::size_t i, std::size_t j);

// out (k x n, sorted, float) <- the strengths x (k x m, original order), the unknowns' repeated on
// their images.
void gather_sorted(const PanelData& d, const double* x, int k, float* out);

// y (k x m, original order) <- out (k x rows, sorted): the targets' rows, trailing edges' with the
// potentials they add.
void scatter_sorted(const PanelData& d, const double* out, int k, double* y);

// sw (k x strips) <- mu[upper] - mu[lower] of each strip (mu[upper] without a lower panel), from s
// (k x n, sorted).
void strip_strengths(const PanelData& d, const float* s, int k, float* sw);

// The transposes, for gradients: x (k x m, original order) <- the sums of out (k x n, sorted) over
// each unknown's panel and images; lambda (k x rows, sorted, float, zero past m and at the
// potentials no row adds) <- y (k x m); and z (k x n, sorted) += the strips' parts zw (k x strips).
void gather_sorted_transposed(const PanelData& d, const double* out, int k, double* x);
void scatter_sorted_transposed(const PanelData& d, const double* y, int k, float* lambda);
void strip_strengths_transposed(const PanelData& d, const double* zw, int k, double* z);

}  // namespace potflow::detail
