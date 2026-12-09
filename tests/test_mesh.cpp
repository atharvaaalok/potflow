#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>

#include "core/mesh_quality.hpp"
#include "potflow/mesh.hpp"
#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

double signed_volume(const TriMesh& m) {
    double v = 0.0;
    for (const auto& f : m.faces) {
        v += dot(m.vertices[f[0]], cross(m.vertices[f[1]], m.vertices[f[2]]));
    }
    return v / 6.0;
}

std::filesystem::path temp_file(const std::string& name) {
    return std::filesystem::temp_directory_path() / ("potflow_test_" + name);
}

}  // namespace

TEST_CASE("icosphere is closed, outward and close to the sphere volume") {
    const TriMesh m = shapes::sphere(2.0, 4);
    CHECK(m.num_faces() == 20 * 256);
    CHECK(m.num_vertices() == 10 * 256 + 2);
    TriMesh copy = m;
    const RepairReport r = repair(copy);
    CHECK(r.welded_vertices == 0);
    CHECK(r.flipped_faces == 0);
    CHECK(r.boundary_edges == 0);
    CHECK(r.closed_components == 1);
    const double exact = 4.0 / 3.0 * std::numbers::pi * 8.0;
    CHECK(signed_volume(m) == doctest::Approx(exact).epsilon(0.01));
}

TEST_CASE("box sides weld into one closed surface") {
    const TriMesh m = shapes::box(1.0, 2.0, 3.0, 4);
    CHECK(m.num_faces() == 6 * 2 * 16);
    CHECK(m.num_vertices() == 6 * 9 + 12 * 3 + 8);  // face interiors, edge interiors, corners
    CHECK(signed_volume(m) == doctest::Approx(6.0));
}

TEST_CASE("oversized panels: a CAD tessellation's are flagged, a mesher's are not") {
    // A 4 x 4 square of 1/16 cells, and on its right side a fan of needles from the 65 points
    // there to one 1 beyond: shorter than a fifth of the piece, but 12 times its cells' length.
    TriMesh m;
    constexpr int n = 64;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            m.vertices.push_back({i / 16.0, j / 16.0, 0.0});
        }
    }
    auto at = [](int i, int j) { return static_cast<std::uint32_t>(j * (n + 1) + i); };
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            m.faces.push_back({at(i, j), at(i + 1, j), at(i + 1, j + 1)});
            m.faces.push_back({at(i, j), at(i + 1, j + 1), at(i, j + 1)});
        }
    }
    const std::size_t grid = m.num_faces();
    CHECK(detail::oversized_area(m, grid) == 0.0);
    m.vertices.push_back({5.0, 2.0, 0.0});
    const auto apex = static_cast<std::uint32_t>(m.vertices.size() - 1);
    for (int j = 0; j < n; ++j) {
        m.faces.push_back({at(n, j), apex, at(n, j + 1)});
    }
    CHECK(detail::oversized_area(m, m.num_faces()) == doctest::Approx(2.0 / 18.0));  // the fan
    CHECK(detail::oversized_area(m, grid) == 0.0);  // only faces before `counted` count

    // A box of two triangles a side, as CAD exports it, against meshes made fine everywhere.
    CHECK(Solver(shapes::box(1.0, 1.0, 1.0, 1)).stats().oversized_area == 1.0);
    CHECK(Solver(shapes::box(1.0, 1.0, 1.0, 8)).stats().oversized_area == 0.0);
    CHECK(Solver(shapes::sphere(1.0, 3)).stats().oversized_area == 0.0);
    CHECK(Solver(shapes::naca_wing("0012", 1.0, 6.0, 40, 12)).stats().oversized_area < 0.01);
}

TEST_CASE("repair restores consistent outward winding") {
    TriMesh m = shapes::sphere(1.0, 3);
    for (std::size_t f = 0; f < m.num_faces(); f += 3) {
        std::swap(m.faces[f][1], m.faces[f][2]);
    }
    // Turn the whole thing inside out as well: orientation must come from the volume.
    for (auto& f : m.faces) {
        std::swap(f[1], f[2]);
    }
    const RepairReport r = repair(m);
    CHECK(r.flipped_faces > 0);
    CHECK(r.closed_components == 1);
    CHECK(signed_volume(m) > 4.0);
    TriMesh again = m;
    CHECK(repair(again).flipped_faces == 0);
}

TEST_CASE("repair drops degenerate and duplicate faces and reports holes") {
    TriMesh m = shapes::box(1.0, 1.0, 1.0, 1);
    const std::size_t n = m.num_faces();
    m.faces.push_back(m.faces[0]);                         // duplicate
    m.faces.push_back({m.faces[1][0], m.faces[1][0], 2});  // repeated vertex
    m.faces.erase(m.faces.begin() + 3);                    // punch a hole
    const RepairReport r = repair(m);
    CHECK(r.removed_faces == 2);
    CHECK(m.num_faces() == n - 1);
    CHECK(r.boundary_edges == 3);
    CHECK(r.closed_components == 0);
}

TEST_CASE("STL: ASCII and binary files read the same triangles") {
    const auto ascii = temp_file("tri.stl");
    {
        std::ofstream out(ascii);
        out << "solid t\n facet normal 0 0 1\n  outer loop\n   vertex 0 0 0\n   vertex 1 0 0\n"
               "   vertex 0 1 0\n  endloop\n endfacet\nendsolid t\n";
    }
    const auto binary = temp_file("tri_bin.stl");
    {
        std::ofstream out(binary, std::ios::binary);
        char header[80] = "solid but actually binary";
        out.write(header, 80);
        const std::uint32_t count = 1;
        out.write(reinterpret_cast<const char*>(&count), 4);
        const float data[12] = {0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0};
        out.write(reinterpret_cast<const char*>(data), sizeof data);
        const std::uint16_t attr = 0;
        out.write(reinterpret_cast<const char*>(&attr), 2);
    }
    for (const auto& path : {ascii, binary}) {
        const TriMesh m = read_mesh(path);
        REQUIRE(m.num_faces() == 1);
        CHECK(m.vertices[m.faces[0][1]] == Vec3d{1, 0, 0});
        CHECK(m.vertices[m.faces[0][2]] == Vec3d{0, 1, 0});
        std::filesystem::remove(path);
    }
}

TEST_CASE("OBJ: polygons are fan-triangulated and indices may be relative") {
    const auto path = temp_file("quad.obj");
    {
        std::ofstream out(path);
        out << "# a unit square\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\n"
               "f 1/1 2/1 3/1 4/1\nf -4 -2 -1\n";
    }
    const TriMesh m = read_mesh(path);
    CHECK(m.num_vertices() == 4);
    REQUIRE(m.num_faces() == 3);
    CHECK(m.faces[1] == std::array<std::uint32_t, 3>{0, 2, 3});
    CHECK(m.faces[2] == std::array<std::uint32_t, 3>{0, 2, 3});
    std::filesystem::remove(path);
}

TEST_CASE("unknown formats and missing files fail with the path in the message") {
    CHECK_THROWS_WITH_AS(static_cast<void>(read_mesh("model.step")), doctest::Contains("model.step"),
                         std::runtime_error);
    CHECK_THROWS_AS(static_cast<void>(read_mesh("does_not_exist.stl")), std::runtime_error);
}

TEST_CASE("VTP output is a VTK XML file with appended data") {
    const TriMesh m = shapes::sphere(1.0, 1);
    std::vector<double> cp(m.num_faces(), 0.5);
    const Field fields[] = {{"Cp", 1, cp}};
    const auto path = temp_file("sphere.vtp");
    write_vtp(path, m, fields);
    std::ifstream in(path);
    std::string first;
    std::getline(in, first);
    CHECK(first == "<?xml version=\"1.0\"?>");
    CHECK(std::filesystem::file_size(path) > m.num_faces() * 8);
    std::filesystem::remove(path);
}
