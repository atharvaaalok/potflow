// Symmetry planes: a mesh and its mirror images, solved together (SolverOptions::symmetry_planes).
#pragma once

#include <cstddef>
#include <span>

#include "potflow/solver.hpp"

namespace potflow::detail {

struct Mirrored {
    // The mesh as the user's results follow it: vertices within a hair of a plane moved onto it,
    // and faces lying on a plane (inside the mirrored body) left out.
    TriMesh own;
    // own and its images across every combination of the planes (2^planes copies), copy k's faces
    // at [k * own faces, (k + 1) * own faces) in own's order, copy 0 being own itself. Vertices on
    // a plane are shared with the images across it, so open edges there close.
    TriMesh all;
    std::size_t copies = 1;
};

// Throws std::invalid_argument for more than three planes, planes not at right angles to one
// another, a mesh on both sides of a plane or one with no faces off the planes.
Mirrored mirror(const TriMesh& mesh, std::span<const Plane> planes);

// Whether a condition's onset flow is its own mirror image across each plane: the freestream
// along it and the rotation about its normal.
bool symmetric(const Conditions& c, std::span<const Plane> planes);

}  // namespace potflow::detail
