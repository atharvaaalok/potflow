#include "core/mesh_quality.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace potflow::detail {
namespace {

constexpr double kPiece = 0.2;   // a panel's longest edge against its piece's size
constexpr double kGrading = 8;   // against the shortest panel at one of its vertices

}  // namespace

double oversized_area(const TriMesh& mesh, std::size_t counted) {
    const std::size_t nv = mesh.vertices.size(), nf = mesh.num_faces();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> longest(nf), shortest(nv, kInf);
    // Pieces: vertices joined through faces.
    std::vector<std::uint32_t> root(nv);
    std::iota(root.begin(), root.end(), 0U);
    auto find = [&](std::uint32_t v) {
        while (root[v] != v) {
            v = root[v] = root[root[v]];
        }
        return v;
    };
    for (std::size_t f = 0; f < nf; ++f) {
        const auto& t = mesh.faces[f];
        double l = 0;
        for (std::size_t k = 0; k < 3; ++k) {
            l = std::max(l, norm(mesh.vertices[t[k]] - mesh.vertices[t[(k + 1) % 3]]));
        }
        longest[f] = l;
        for (const std::uint32_t v : t) {
            shortest[v] = std::min(shortest[v], l);
        }
        root[find(t[1])] = find(t[0]);
        root[find(t[2])] = find(t[0]);
    }
    std::vector<Vec3d> lo(nv, Vec3d{kInf, kInf, kInf}), hi(nv, Vec3d{-kInf, -kInf, -kInf});
    for (std::uint32_t v = 0; v < nv; ++v) {
        const std::uint32_t r = find(v);
        const Vec3d& p = mesh.vertices[v];
        lo[r] = {std::min(lo[r].x, p.x), std::min(lo[r].y, p.y), std::min(lo[r].z, p.z)};
        hi[r] = {std::max(hi[r].x, p.x), std::max(hi[r].y, p.y), std::max(hi[r].z, p.z)};
    }
    double oversized = 0, total = 0;
    for (std::size_t f = 0; f < std::min(counted, nf); ++f) {
        const auto& t = mesh.faces[f];
        const Vec3d& a = mesh.vertices[t[0]];
        const double area = 0.5 * norm(cross(mesh.vertices[t[1]] - a, mesh.vertices[t[2]] - a));
        const std::uint32_t r = find(t[0]);
        const double near = std::min({shortest[t[0]], shortest[t[1]], shortest[t[2]]});
        if (longest[f] > kPiece * norm(hi[r] - lo[r]) || longest[f] > kGrading * near) {
            oversized += area;
        }
        total += area;
    }
    return total > 0 ? oversized / total : 0.0;
}

}  // namespace potflow::detail
