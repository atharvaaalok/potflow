#include "potflow/shapes.hpp"

#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace potflow::shapes {

TriMesh sphere(double radius, int subdivisions) {
    if (subdivisions < 0 || subdivisions > 10) {
        throw std::invalid_argument("sphere: subdivisions must be in 0..10");
    }
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    TriMesh m;
    m.vertices = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
                  {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    m.faces = {{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
               {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
               {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
               {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1}};
    for (auto& v : m.vertices) {
        v = normalized(v);
    }
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> midpoint;
        auto mid = [&](std::uint32_t a, std::uint32_t b) {
            const auto key = std::minmax(a, b);
            auto [it, inserted] = midpoint.try_emplace(key, 0u);
            if (inserted) {
                it->second = static_cast<std::uint32_t>(m.vertices.size());
                m.vertices.push_back(normalized(m.vertices[a] + m.vertices[b]));
            }
            return it->second;
        };
        decltype(m.faces) faces;
        faces.reserve(4 * m.faces.size());
        for (const auto& f : m.faces) {
            const auto ab = mid(f[0], f[1]), bc = mid(f[1], f[2]), ca = mid(f[2], f[0]);
            faces.push_back({f[0], ab, ca});
            faces.push_back({f[1], bc, ab});
            faces.push_back({f[2], ca, bc});
            faces.push_back({ab, bc, ca});
        }
        m.faces = std::move(faces);
    }
    for (auto& v : m.vertices) {
        v *= radius;
    }
    return m;
}

TriMesh ellipsoid(double a, double b, double c, int subdivisions) {
    TriMesh m = sphere(1.0, subdivisions);
    for (auto& v : m.vertices) {
        v = {a * v.x, b * v.y, c * v.z};
    }
    return m;
}

TriMesh box(double lx, double ly, double lz, int n) {
    if (n < 1) {
        throw std::invalid_argument("box: n must be at least 1");
    }
    TriMesh m;
    const Vec3d half{lx / 2, ly / 2, lz / 2};
    // Each face: an origin corner and two edge vectors whose cross product points outward.
    struct Side {
        Vec3d origin, u, v;
    };
    const Side sides[6] = {
        {{1, -1, -1}, {0, 2, 0}, {0, 0, 2}},  // +x
        {{-1, -1, -1}, {0, 0, 2}, {0, 2, 0}}, // -x
        {{-1, 1, -1}, {0, 0, 2}, {2, 0, 0}},  // +y
        {{-1, -1, -1}, {2, 0, 0}, {0, 0, 2}}, // -y
        {{-1, -1, 1}, {2, 0, 0}, {0, 2, 0}},  // +z
        {{-1, -1, -1}, {0, 2, 0}, {2, 0, 0}}, // -z
    };
    for (const Side& s : sides) {
        const auto base = static_cast<std::uint32_t>(m.vertices.size());
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                const Vec3d p = s.origin + s.u * (double(i) / n) + s.v * (double(j) / n);
                m.vertices.push_back({p.x * half.x, p.y * half.y, p.z * half.z});
            }
        }
        const auto row = static_cast<std::uint32_t>(n + 1);
        for (std::uint32_t j = 0; j < static_cast<std::uint32_t>(n); ++j) {
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(n); ++i) {
                const std::uint32_t a = base + j * row + i, b = a + 1, c = a + row, d = c + 1;
                m.faces.push_back({a, b, d});
                m.faces.push_back({a, d, c});
            }
        }
    }
    repair(m);  // weld the shared edges between sides
    return m;
}

}  // namespace potflow::shapes
