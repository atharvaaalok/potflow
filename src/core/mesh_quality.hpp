#pragma once

#include <cstddef>

#include "potflow/mesh.hpp"

namespace potflow::detail {

// The share of faces [0, counted)'s area in panels too large for the flow about them: longer than
// a fifth of their piece (the faces joined to them through vertices) across, or than eight times
// the shortest panel at one of their vertices. Constant-strength panels resolve neither. A CAD
// export, every face of which is tessellated with as few triangles as its curvature allows (fans
// of needles across flat faces, strips the length of a fuselage, a trailing edge in a few
// segments), is mostly such panels; a mesher's grade smoothly and have none.
[[nodiscard]] double oversized_area(const TriMesh& mesh, std::size_t counted);

}  // namespace potflow::detail
