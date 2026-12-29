// Panel geometry, trailing edges and wakes: what the influence operators work on.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "potflow/mesh.hpp"

namespace potflow::detail {

// No panel: the lower side of a thin sheet's trailing edge.
inline constexpr std::uint32_t kNoPanel = 0xffffffffu;

// An open piece of mesh is a thin sheet if the loops of its open edges span at least this fraction
// of its area (the sum of the loops' vector areas' magnitudes): about 1 for a plate or a sail, 0.5
// for a hemispherical shell, 0.2 for an open box, under 0.01 for a closed body with a gap.
inline constexpr double kSheetOpening = 0.1;

// Closed bodies' panels within this many vertex steps of a trailing edge take Neumann rows (see
// Geometry::neumann). On NACA 2412 wings split three ways (both surfaces' quads along the same
// diagonal, along crossing ones, at random), the lifts' spread is 3.1% at 1,628 panels, 2.0% at
// 4,956, 1.5% at 19,516 and 0.8% at 154,876 (with Dirichlet rows: 9.6-20%). Two steps leave 1.8%
// on the finest of those meshes, four 6.3% on a coarse one of 356 panels.
inline constexpr int kTrailingLayers = 3;

// Those panels' rows add this much of the interior potentials of both panels at each of their edges
// at least 1 / kShortEdge as long as the longest of either's (Geometry::trailing).
inline constexpr double kEdgePotential = 0.5, kShortEdge = 4;

// Flat triangles in a frame centred on the body (coordinates stay small, which keeps float kernels
// accurate). Structure of arrays, as the backends copy it.
struct PanelSet {
    std::vector<Vec3d> v0, v1, v2;
    std::vector<Vec3d> centroid;
    std::vector<Vec3d> normal;  // unit, into the fluid
    std::vector<Vec3d> area;    // area vector: area * normal
    std::vector<double> size;   // centroid-to-farthest-vertex distance

    [[nodiscard]] std::size_t count() const { return v0.size(); }
    void resize(std::size_t n);
    void set(std::size_t i, const Vec3d& a, const Vec3d& b, const Vec3d& c);
};

// Wakes shed from trailing edges: one semi-infinite strip per trailing edge, from edge a -> b
// streaming to infinity along `direction`, with (a, b, infinity) counter-clockwise about the strip's
// normal, which points to the `upper` panel's side. Each strip carries the Kutta condition: its
// doublet strength is mu[upper] - mu[lower] of the two body panels meeting at its edge, or
// mu[upper] where a thin sheet ends (lower is kNoPanel). Strips past the trailing edges'
// (edges.size() of them) join wakes to bodies, with their trailing edge's strength.
struct Wake {
    Vec3d direction{1, 0, 0};
    std::vector<Vec3d> a, b;
    std::vector<std::uint32_t> upper, lower;
    std::vector<std::array<std::uint32_t, 2>> edges;  // the trailing edges as mesh vertex pairs
    // Per strip, the mesh vertices at a and b (a strip joining a wake to a body may start just
    // off them): where gradients with respect to a and b go.
    std::vector<std::array<std::uint32_t, 2>> ends;

    [[nodiscard]] std::size_t count() const { return a.size(); }
};

struct WakeOptions {
    Vec3d direction{1, 0, 0};    // unit vector the wake streams along
    double min_angle_deg = 135;  // trailing edge: angle between the two face normals at least this
    bool attach = true;          // join wakes to the bodies their trailing edges end on
    bool sheets = true;          // open pieces of the mesh are thin sheets (see Geometry::sheet)
};

struct Geometry {
    Vec3d origin;  // the body frame's origin in mesh coordinates
    PanelSet body;
    Wake wake;
    // With symmetry planes the body is a mesh and its mirror images, `copies` blocks of unknowns()
    // panels, the mesh's first, and the flow is symmetric: panel j's strength is that of panel
    // j % unknowns(). The operators then act on the unknowns alone: their rows are the first
    // unknowns() panels', and each column sums a panel's influence and its images'.
    std::size_t copies = 1;
    [[nodiscard]] std::size_t unknowns() const { return body.count() / copies; }
    double length = 0;  // bounding-box diagonal
    // Convex edges sharp enough to shed a wake for some freestream direction.
    std::size_t sharp_edges = 0;

    // Thin sheets: the panels of open pieces of the mesh (pieces with edges only one face uses)
    // whose openings span at least kSheetOpening of their area; pieces less open are closed bodies
    // with holes, such as CAD gaps (hole_edges counts their open edges). Sheets are surfaces of
    // zero thickness with flow on both sides, a doublet layer whose strength is the jump in
    // potential across it, and their condition is zero normal velocity (Neumann) rather than zero
    // potential inside (Dirichlet). sheet[i] is panel i's unit normal times the scale that makes
    // its row's diagonal -2 pi, as a Dirichlet row's is; zero on closed bodies.
    std::vector<Vec3d> sheet;
    std::size_t sheet_panels = 0;
    std::size_t hole_edges = 0;
    [[nodiscard]] bool is_sheet(std::size_t i) const {
        return !sheet.empty() && dot(sheet[i], sheet[i]) > 0;
    }

    // Rows that take every term's derivative along neumann[i], a scaled normal as sheet[i] is (the
    // normal velocity, from inside on closed bodies), instead of its value; zero elsewhere. Thin
    // sheets' panels, and closed bodies' within kTrailingLayers vertex steps of a trailing edge
    // that lie along its surfaces (see mark_neumann_rows): there the two surfaces are closer than a
    // panel's size, and both surfaces' Dirichlet rows see nearly the same thing, the mean of the
    // two sides' mu. The jump between them, which carries the lift, is left to their small
    // differences: it then depends on how the two surfaces' panels line up (quads split along
    // crossing diagonals lost 8-20% of a wing's lift). A normal velocity sets the jump directly, as
    // a vortex lattice's does.
    std::vector<Vec3d> neumann;
    std::size_t neumann_rows = 0;
    [[nodiscard]] bool is_neumann(std::size_t i) const {
        return !neumann.empty() && dot(neumann[i], neumann[i]) > 0;
    }

    // Alone, those rows of closed bodies see the jump and hardly the mean: where an edge is thin
    // against its panels, equal strengths on both surfaces cancel in them, the system is nearly
    // singular, and an unlucky mesh excites it (a NASA CRM of 0.26M panels: a lift of -437, and
    // -72 with its vertices moved by 0.01 mm). So each adds interior potentials, which see the
    // mean: half its own and half its neighbour's for every edge between them. The sum leaves out
    // what alternates between the two triangles of a quad, which the potential's panel-sized steps
    // get wrong: with a panel's own alone, quads split along crossing diagonals cost 5-9% of the
    // lift, and 27% with panels stretched along the edge; with the sum, 1% at most. Of 24 random
    // meshes each of a 4, 6 and 8% thick wing, the lifts' standard deviations are 1.3, 0.7 and
    // 0.5%; without potentials they ran from -15 to 0.5, for 0.39.
    //
    // Neighbours outside these rows add nothing: their own rows make their potentials zero. An
    // edge short against its panels does not count at all. The panel across it lies far off for
    // the space between the surfaces: outside the preconditioner's block, it made GMRES build the
    // solution from terms a thousand times as large, which float loses (panels 500 times as long
    // as their chord: 39 iterations and lifts of -0.87 to 5.2 for 0.49, against 14).
    struct TrailingRow {
        std::uint32_t row;
        std::uint32_t edges;                  // counted, at least 1
        std::array<std::uint32_t, 3> beside;  // across them, among these rows; kNoPanel: none
    };
    std::vector<TrailingRow> trailing;  // by row; every closed body's Neumann row
    // Panel j's image in panel i's copy of the mesh. A neighbour across a symmetry plane is the
    // panel's own image: taken so, a row's neighbours are in its copy, their potentials the same.
    [[nodiscard]] std::uint32_t in_copy_of(std::size_t i, std::uint32_t j) const {
        const std::size_t m = unknowns();
        return static_cast<std::uint32_t>(j % m + i / m * m);
    }
    // f(panel, weight) for each interior potential panel i's row adds.
    template <class F>
    void each_potential(std::size_t i, F&& f) const {
        const auto t = std::ranges::lower_bound(trailing, i, {}, &TrailingRow::row);
        if (t == trailing.end() || t->row != i) {
            return;
        }
        f(i, kEdgePotential * t->edges);
        for (const std::uint32_t j : t->beside) {
            if (j != kNoPanel) {
                f(std::size_t{in_copy_of(i, j)}, kEdgePotential);
            }
        }
    }

    // Least-squares surface-gradient stencils, CSR: gradient of a panel field f at panel p is
    // sum_k weight[k] * (f[index[k]] - f[p]) for k in [offset[p], offset[p + 1]).
    std::vector<std::uint32_t> grad_offset, grad_index;
    std::vector<Vec3d> grad_weight;

    // On thin sheets the gradient of the jump mu is sum_k weight[k] * mu[index[k]] for k in
    // [offset[p], offset[p + 1]) instead (empty rows elsewhere): Green-Gauss over the panel's
    // edges, with mu on an edge the mean of its two panels', the panel's own on a trailing edge
    // (the wake continues it) and zero on the sheet's other edges, where the jump ends. Summed
    // over a sheet these telescope to its trailing edges' circulation, as Kutta-Joukowski's lift.
    std::vector<std::uint32_t> sheet_grad_offset, sheet_grad_index;
    std::vector<Vec3d> sheet_grad_weight;
    // For gradients, each weight's makeup: bits 2k and 2k + 1 hold how many halves of edge k's
    // term, cross(v[k + 1] - v[k], normal) / area, it takes.
    std::vector<std::uint8_t> sheet_grad_halves;
};

// Builds panels from a repaired mesh, finds trailing edges and sheds wakes along the wake direction,
// and precomputes surface-gradient stencils that do not reach across trailing or feature edges.
Geometry build_geometry(const TriMesh& mesh, bool wakes, const WakeOptions& options,
                        double feature_angle_deg = 50);

// The panels, wakes and thin sheets' row scales of g stretched by `factor` along the unit vector
// `axis` (about the body frame's origin), the wake direction kept: what the operators need for
// compressible flow's equivalent incompressible problem. Gradient stencils are left out.
Geometry stretched(const Geometry& g, const Vec3d& axis, double factor);

}  // namespace potflow::detail
