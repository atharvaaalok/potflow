// Symmetry planes: a mesh and its mirror images, solved together (SolverOptions::symmetry_planes).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "potflow/solver.hpp"

namespace potflow::detail {

// How a mirrored mesh's vertices come from its own (Mirrored), for gradients: each of all's
// vertices is own's vertex source[i] reflected across the planes whose bits copy[i] has; own's
// vertex v was moved onto the planes whose bits on[v] has (unit normals: normal).
struct MirrorMap {
    std::vector<std::uint32_t> source;
    std::vector<std::uint8_t> copy, on;
    std::vector<Vec3d> normal;

    // own_bar[v] += the derivative with respect to own's vertex v given all_bar, all's.
    void pull_back(std::span<const Vec3d> all_bar, std::span<Vec3d> own_bar) const;
};

struct Mirrored {
    // The mesh as the user's results follow it: vertices within a hair of a plane moved onto it,
    // and faces lying on a plane (inside the mirrored body) left out.
    TriMesh own;
    // own and its images across every combination of the planes (2^planes copies), copy k's faces
    // at [k * own faces, (k + 1) * own faces) in own's order, copy 0 being own itself. Vertices on
    // a plane are shared with the images across it, so open edges there close.
    TriMesh all;
    std::size_t copies = 1;
    MirrorMap map;
};

// Throws std::invalid_argument for more than three planes, planes not at right angles to one
// another, a mesh on both sides of a plane or one with no faces off the planes.
Mirrored mirror(const TriMesh& mesh, std::span<const Plane> planes);

// Whether a condition's onset flow is its own mirror image across each plane: the freestream
// along it and the rotation about its normal.
bool symmetric(const Conditions& c, std::span<const Plane> planes);

}  // namespace potflow::detail
