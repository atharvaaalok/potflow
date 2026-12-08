// Reference shapes with known potential-flow solutions, for tests, validation and examples.
#pragma once

#include "potflow/mesh.hpp"

namespace potflow::shapes {

// Icosphere: an icosahedron with each face split into 4, `subdivisions` times, projected onto the
// sphere. 20 * 4^subdivisions faces of nearly equal size.
[[nodiscard]] TriMesh sphere(double radius, int subdivisions);

// Ellipsoid with semi-axes a, b, c along x, y, z: an icosphere scaled per axis.
[[nodiscard]] TriMesh ellipsoid(double a, double b, double c, int subdivisions);

// Axis-aligned box centred on the origin, each face split into n x n squares of two triangles.
[[nodiscard]] TriMesh box(double lx, double ly, double lz, int n);

// Rectangular wing with a NACA 4-digit section (e.g. "0012", "2412") and a sharp, closed trailing
// edge: chord along +x from the leading edge at x = 0, span along y centred on 0, z up. `chordwise`
// panels on each surface (cosine-spaced) and `spanwise` panels across the span; flat tip caps.
[[nodiscard]] TriMesh naca_wing(const char* naca, double chord, double span, int chordwise,
                                int spanwise);

}  // namespace potflow::shapes
