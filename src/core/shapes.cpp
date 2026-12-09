#include "potflow/shapes.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <string>
#include <vector>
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

TriMesh plate(double chord, double span, int chordwise, int spanwise) {
    if (chordwise < 1 || spanwise < 1) {
        throw std::invalid_argument("plate: need chordwise >= 1 and spanwise >= 1");
    }
    auto cosine = [](int i, int n) { return 0.5 * (1 - std::cos(std::numbers::pi * i / n)); };
    TriMesh mesh;
    for (int j = 0; j <= spanwise; ++j) {
        for (int i = 0; i <= chordwise; ++i) {
            mesh.vertices.push_back(
                {chord * cosine(i, chordwise), span * (cosine(j, spanwise) - 0.5), 0.0});
        }
    }
    auto id = [&](int i, int j) { return static_cast<std::uint32_t>(j * (chordwise + 1) + i); };
    for (int j = 0; j < spanwise; ++j) {
        for (int i = 0; i < chordwise; ++i) {
            const auto a = id(i, j), b = id(i + 1, j), c = id(i + 1, j + 1), d = id(i, j + 1);
            if (2 * j < spanwise) {
                mesh.faces.push_back({a, b, c});
                mesh.faces.push_back({a, c, d});
            } else {
                mesh.faces.push_back({a, b, d});
                mesh.faces.push_back({b, c, d});
            }
        }
    }
    return mesh;
}

TriMesh naca_wing(const char* naca, double chord, double span, int chordwise, int spanwise) {
    const std::string code(naca);
    if (code.size() != 4 || code.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("naca_wing: section must be a 4-digit NACA code");
    }
    if (chordwise < 2 || spanwise < 1) {
        throw std::invalid_argument("naca_wing: need chordwise >= 2 and spanwise >= 1");
    }
    const double m = (code[0] - '0') / 100.0, p = (code[1] - '0') / 10.0;
    const double t = std::stod(code.substr(2)) / 100.0;
    // Section points x/c in [0, 1], cosine-spaced, from the leading edge to the trailing edge.
    const int nc = chordwise;
    std::vector<double> xs(static_cast<std::size_t>(nc) + 1), zu(xs.size()), zl(xs.size());
    for (int i = 0; i <= nc; ++i) {
        const double x = 0.5 * (1 - std::cos(std::numbers::pi * i / nc));
        // Thickness with the closed-trailing-edge coefficient -0.1036.
        const double yt = 5 * t *
                          (0.2969 * std::sqrt(x) - 0.1260 * x - 0.3516 * x * x +
                           0.2843 * x * x * x - 0.1036 * x * x * x * x);
        double yc = 0, slope = 0;
        if (m > 0 && p > 0) {
            if (x < p) {
                yc = m / (p * p) * (2 * p * x - x * x);
                slope = 2 * m / (p * p) * (p - x);
            } else {
                yc = m / ((1 - p) * (1 - p)) * ((1 - 2 * p) + 2 * p * x - x * x);
                slope = 2 * m / ((1 - p) * (1 - p)) * (p - x);
            }
        }
        const double th = std::atan(slope);
        const auto ui = static_cast<std::size_t>(i);
        xs[ui] = x;  // the small x shift of the cambered surfaces is neglected
        zu[ui] = yc + yt * std::cos(th);
        zl[ui] = yc - yt * std::cos(th);
    }
    zu.back() = zl.back() = 0.5 * (zu.back() + zl.back());  // one shared trailing-edge point
    zu.front() = zl.front();                                 // one shared leading-edge point

    // One ring per span station: trailing edge, lower surface forward, leading edge, upper aft.
    // Ring index r: 0 = TE, 1..nc-1 lower (aft to fore), nc = LE, nc+1..2nc-1 upper (fore to aft).
    const int ring = 2 * nc;
    auto ring_point = [&](int r) -> std::pair<double, double> {
        if (r <= nc) {
            const auto i = static_cast<std::size_t>(nc - r);
            return {xs[i], zl[i]};
        }
        const auto i = static_cast<std::size_t>(r - nc);
        return {xs[i], zu[i]};
    };
    TriMesh mesh;
    for (int j = 0; j <= spanwise; ++j) {
        const double y = span * (-0.5 + 0.5 * (1 - std::cos(std::numbers::pi * j / spanwise)));
        for (int r = 0; r < ring; ++r) {
            const auto [x, z] = ring_point(r);
            mesh.vertices.push_back({x * chord, y, z * chord});
        }
    }
    auto id = [&](int j, int r) {
        return static_cast<std::uint32_t>(j * ring + ((r % ring) + ring) % ring);
    };
    // Each quad's diagonal joins its aft inboard corner to its fore outboard one, as the plate's:
    // the same in planform on both surfaces and mirrored across mid-span.
    for (int j = 0; j < spanwise; ++j) {
        for (int r = 0; r < ring; ++r) {
            const auto a = id(j, r), b = id(j, r + 1), c = id(j + 1, r + 1), d = id(j + 1, r);
            if ((r >= nc) == (2 * j < spanwise)) {  // upper surface on the left, lower on the right
                mesh.faces.push_back({a, b, c});
                mesh.faces.push_back({a, c, d});
            } else {
                mesh.faces.push_back({a, b, d});
                mesh.faces.push_back({b, c, d});
            }
        }
    }
    // Tip caps: strips between matching lower and upper points.
    for (int j : {0, spanwise}) {
        for (int i = 0; i < nc; ++i) {
            // Lower point at x index i is ring nc - i; upper is ring nc + i (LE when i = 0).
            const auto l0 = id(j, nc - i), l1 = id(j, nc - i - 1);
            const auto u0 = id(j, nc + i), u1 = id(j, nc + i + 1);
            if (i == 0) {
                mesh.faces.push_back({l0, l1, u1});  // l0 == u0 at the leading edge
            } else if (i == nc - 1) {
                mesh.faces.push_back({l0, l1, u0});  // l1 == u1 at the trailing edge
            } else {
                mesh.faces.push_back({l0, l1, u1});
                mesh.faces.push_back({l0, u1, u0});
            }
        }
    }
    repair(mesh);  // orient outward
    return mesh;
}

}  // namespace potflow::shapes
