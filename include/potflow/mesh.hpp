// Triangle meshes: reading, writing and repairing the surfaces potflow solves on.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "potflow/vec3.hpp"

namespace potflow {

// An indexed triangle mesh. Faces are counter-clockwise seen from outside the body, so the right-hand
// normal points into the fluid.
struct TriMesh {
    std::vector<Vec3d> vertices;
    std::vector<std::array<std::uint32_t, 3>> faces;

    [[nodiscard]] std::size_t num_vertices() const { return vertices.size(); }
    [[nodiscard]] std::size_t num_faces() const { return faces.size(); }
};

// Reads .stl (binary or ASCII) and .obj (polygons are fan-triangulated), chosen by extension.
// Throws std::runtime_error with the file name and reason on failure.
[[nodiscard]] TriMesh read_mesh(const std::filesystem::path& path);
[[nodiscard]] TriMesh read_stl(const std::filesystem::path& path);
[[nodiscard]] TriMesh read_obj(const std::filesystem::path& path);

// A named per-face or per-point field for output files.
struct Field {
    std::string name;
    int components = 1;              // 1 for scalars, 3 for vectors
    std::span<const double> values;  // components * count values, interleaved
};

// Writes a VTK XML PolyData (.vtp) file for ParaView and similar viewers.
void write_vtp(const std::filesystem::path& path, const TriMesh& mesh,
               std::span<const Field> cell_fields = {}, std::span<const Field> point_fields = {});

// What repair() found and changed.
struct RepairReport {
    std::size_t welded_vertices = 0;     // duplicates merged into one vertex
    std::size_t removed_faces = 0;       // degenerate or duplicate faces dropped
    std::size_t flipped_faces = 0;       // faces turned to agree with their neighbours or face out
    std::size_t boundary_edges = 0;      // edges with one face: the mesh has holes or open sheets
    std::size_t nonmanifold_edges = 0;   // edges shared by more than two faces
    std::size_t components = 0;          // edge-connected pieces
    std::size_t closed_components = 0;   // pieces without boundary edges
};

struct RepairOptions {
    // Vertices closer than weld_tolerance * (bounding-box diagonal) are merged.
    double weld_tolerance = 1e-7;
    // Make face winding agree across each piece, and turn closed pieces outward.
    bool orient = true;
};

// Welds coincident vertices, drops degenerate and duplicate faces, makes winding consistent and
// outward-facing, and drops vertices no face uses. Modifies the mesh in place.
RepairReport repair(TriMesh& mesh, const RepairOptions& options = {});

}  // namespace potflow
