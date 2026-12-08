// Panel geometry, trailing edges and wakes: what the influence operators work on.
#pragma once

#include <cstdint>
#include <vector>

#include "potflow/mesh.hpp"

namespace potflow::detail {

// Flat triangles in a frame centred on the body (coordinates stay small, which keeps float kernels
// accurate). Structure of arrays, as the backends copy it.
struct PanelSet {
    std::vector<Vec3d> v0, v1, v2;
    std::vector<Vec3d> centroid;
    std::vector<Vec3d> normal;  // unit, into the fluid
    std::vector<Vec3d> area;    // area vector: area * normal
    std::vector<double> size;   // centroid-to-farthest-vertex distance

    [[nodiscard]] std::size_t count() const { return v0.size(); }
    void add(const Vec3d& a, const Vec3d& b, const Vec3d& c);
};

// Wake panels shed from trailing edges. Each carries the Kutta condition: its doublet strength is
// mu[upper] - mu[lower] of the two body panels meeting at its trailing edge.
struct Wake {
    PanelSet panels;
    std::vector<std::uint32_t> upper, lower;  // per wake panel
    std::vector<std::array<std::uint32_t, 2>> edges;  // trailing edges, as mesh vertex pairs
};

struct WakeOptions {
    Vec3d direction{1, 0, 0};    // unit vector the wake streams along
    double min_angle_deg = 135;  // trailing edge: angle between the two face normals at least this
    double length = 0;           // wake length; 0 means 50 body lengths
};

struct Geometry {
    Vec3d origin;  // the body frame's origin in mesh coordinates
    PanelSet body;
    Wake wake;
    double length = 0;  // bounding-box diagonal
    // Convex edges sharp enough to shed a wake for some freestream direction.
    std::size_t sharp_edges = 0;

    // Least-squares surface-gradient stencils, CSR: gradient of a panel field f at panel p is
    // sum_k weight[k] * (f[index[k]] - f[p]) for k in [offset[p], offset[p + 1]).
    std::vector<std::uint32_t> grad_offset, grad_index;
    std::vector<Vec3d> grad_weight;
};

// Builds panels from a repaired mesh, finds trailing edges and sheds wakes along the wake direction,
// and precomputes surface-gradient stencils that do not reach across trailing or feature edges.
Geometry build_geometry(const TriMesh& mesh, bool wakes, const WakeOptions& options,
                        double feature_angle_deg = 50);

}  // namespace potflow::detail
