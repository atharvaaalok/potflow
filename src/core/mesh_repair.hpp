// repair() with the map gradients need from the repaired mesh back to the one given.
#pragma once

#include <cstdint>
#include <vector>

#include "potflow/mesh.hpp"

namespace potflow::detail {

// repair(), and for each vertex of the repaired mesh the vertex of the given one it is: the first
// of those welded into it, whose position it keeps.
RepairReport repair(TriMesh& mesh, const RepairOptions& options,
                    std::vector<std::uint32_t>& source);

}  // namespace potflow::detail
