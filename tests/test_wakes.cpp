// Wakes joined to the bodies their trailing edges end on (src/core/geometry.cpp, attach_wakes).
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

#include "core/geometry.hpp"
#include "potflow/mesh.hpp"
#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

// A NACA 0012 wing (chord 1, leading edge at x = 0) spanning y in [-1, 1] between two walls,
// boxes x in [-2, 4], |y| in [1, 1.2], z in [-2, 2]. The mesh conforms where the wing meets the
// walls: each wall's inner face is an O-grid from the wing's root section out to the wall's edges.
// n points per airfoil side, `spans` panels across the span, `layers` rings on each wall's inner
// face.
TriMesh wing_between_walls(int n = 24, int spans = 16, int layers = 10) {
    constexpr double x0 = -2, x1 = 4, z0 = -2, z1 = 2, half = 1, wall = 0.2;
    // The root section, a closed loop: the upper side from the trailing edge to the leading
    // edge, then the lower side back (the trailing edge is closed: thickness 0 at x = 1).
    std::vector<std::array<double, 2>> foil;
    auto thickness = [](double x) {
        return 0.6 * (0.2969 * std::sqrt(x) - 0.1260 * x - 0.3516 * x * x +
                      0.2843 * x * x * x - 0.1036 * x * x * x * x);
    };
    // Points closer at the leading edge, x = t^2: at the trailing edge the walls' cells are
    // about as long as they are wide, as a mesher's would be.
    for (int i = n; i >= 0; --i) {
        const double x = static_cast<double>(i * i) / (n * n);
        foil.push_back({x, i == n ? 0.0 : thickness(x)});
    }
    for (int i = 1; i < n; ++i) {
        const double x = static_cast<double>(i * i) / (n * n);
        foil.push_back({x, -thickness(x)});
    }
    const auto m = static_cast<int>(foil.size());
    // Each foil point's partner on the wall's edge, at the same fraction of the way round
    // (both loops from the trailing edge's level aft, counter-clockwise seen from +y).
    std::vector<double> along(foil.size(), 0.0);
    for (int k = 1; k < m; ++k) {
        along[k] = along[k - 1] + std::hypot(foil[k][0] - foil[k - 1][0], foil[k][1] - foil[k - 1][1]);
    }
    const double loop = along[m - 1] + std::hypot(foil[0][0] - foil[m - 1][0], foil[0][1] - foil[m - 1][1]);
    const double w = x1 - x0, h = z1 - z0, perimeter = 2 * (w + h);
    std::vector<std::array<double, 2>> edge(foil.size());
    for (int k = 0; k < m; ++k) {
        // From (x1, 0): up the aft side, along the top, down the front, along the bottom.
        double t = along[k] / loop * perimeter;
        const double legs[] = {z1, w, h, w, -z0};
        int leg = 0;
        while (leg < 4 && t > legs[leg]) {
            t -= legs[leg++];
        }
        edge[k] = leg == 0   ? std::array{x1, t}
                  : leg == 1 ? std::array{x1 - t, z1}
                  : leg == 2 ? std::array{x0, z1 - t}
                  : leg == 3 ? std::array{x0 + t, z0}
                             : std::array{x1, z0 + t};
    }
    // The corners take the nearest points.
    for (const auto& c : {std::array{x1, z1}, std::array{x0, z1}, std::array{x0, z0},
                          std::array{x1, z0}}) {
        int best = 0;
        for (int k = 0; k < m; ++k) {
            if (std::hypot(edge[k][0] - c[0], edge[k][1] - c[1]) <
                std::hypot(edge[best][0] - c[0], edge[best][1] - c[1])) {
                best = k;
            }
        }
        edge[best] = c;
    }

    TriMesh mesh;
    auto vertex = [&](double x, double y, double z) {
        mesh.vertices.push_back({x, y, z});
        return static_cast<std::uint32_t>(mesh.vertices.size() - 1);
    };
    auto quad = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
        mesh.faces.push_back({a, b, c});
        mesh.faces.push_back({a, c, d});
    };
    // The wing, in spanwise rings of the foil loop. Quads split along mirrored diagonals either
    // side of y = 0, so that the mesh is its own mirror image.
    std::vector<std::vector<std::uint32_t>> ring(static_cast<std::size_t>(spans) + 1);
    for (int j = 0; j <= spans; ++j) {
        const double y = -half + 2 * half * j / spans;
        for (const auto& p : foil) {
            ring[static_cast<std::size_t>(j)].push_back(vertex(p[0], y, p[1]));
        }
    }
    for (std::size_t j = 0; j < static_cast<std::size_t>(spans); ++j) {
        for (int k = 0; k < m; ++k) {
            const auto k1 = static_cast<std::size_t>((k + 1) % m), kk = static_cast<std::size_t>(k);
            if (2 * j < static_cast<std::size_t>(spans)) {
                quad(ring[j][kk], ring[j + 1][kk], ring[j + 1][k1], ring[j][k1]);
            } else {
                quad(ring[j + 1][kk], ring[j + 1][k1], ring[j][k1], ring[j][kk]);
            }
        }
    }
    // The walls: the inner face's O-grid from the root ring, the band around the edge, the
    // outer face as a fan.
    for (const double side : {-1.0, 1.0}) {
        const std::vector<std::uint32_t>& root = ring[side > 0 ? ring.size() - 1 : 0];
        const double yi = side * half, yo = side * (half + wall);
        std::vector<std::vector<std::uint32_t>> grid{root};
        for (int l = 1; l <= layers; ++l) {
            const double s = std::pow(static_cast<double>(l) / layers, 1.5);
            std::vector<std::uint32_t> r;
            for (int k = 0; k < m; ++k) {
                r.push_back(vertex(foil[k][0] + s * (edge[k][0] - foil[k][0]), yi,
                                   foil[k][1] + s * (edge[k][1] - foil[k][1])));
            }
            grid.push_back(r);
        }
        std::vector<std::uint32_t> outer;
        for (int k = 0; k < m; ++k) {
            outer.push_back(vertex(edge[k][0], yo, edge[k][1]));
        }
        const std::uint32_t centre = vertex(0.5 * (x0 + x1), yo, 0.5 * (z0 + z1));
        for (int k = 0; k < m; ++k) {
            const auto k1 = static_cast<std::size_t>((k + 1) % m), kk = static_cast<std::size_t>(k);
            // Winding so that normals face out of the walls (the right wall: -y on its inner
            // face); the left wall is the mirror image, the same diagonals wound the other way.
            auto face4 = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
                if (side > 0) {
                    quad(a, b, c, d);
                } else {
                    quad(a, d, c, b);
                }
            };
            for (std::size_t l = 0; l < static_cast<std::size_t>(layers); ++l) {
                face4(grid[l][kk], grid[l + 1][kk], grid[l + 1][k1], grid[l][k1]);
            }
            face4(grid.back()[kk], outer[kk], outer[k1], grid.back()[k1]);
            if (side > 0) {
                mesh.faces.push_back({centre, outer[k1], outer[kk]});
            } else {
                mesh.faces.push_back({centre, outer[kk], outer[k1]});
            }
        }
    }
    return mesh;
}

// The panel nearest a point.
std::size_t nearest(const TriMesh& mesh, const Vec3d& p) {
    std::size_t best = 0;
    double d2 = 1e30;
    for (std::size_t f = 0; f < mesh.num_faces(); ++f) {
        const auto& v = mesh.faces[f];
        const Vec3d c = (mesh.vertices[v[0]] + mesh.vertices[v[1]] + mesh.vertices[v[2]]) / 3.0;
        if (const double e = dot(c - p, c - p); e < d2) {
            d2 = e, best = f;
        }
    }
    return best;
}

}  // namespace

TEST_CASE("an isolated wing's tips shed free wake edges: nothing to join") {
    const TriMesh m = shapes::naca_wing("0012", 1, 6, 24, 16);
    detail::WakeOptions wo;
    wo.direction = {1, 0, 0};
    const detail::Geometry g = detail::build_geometry(m, true, wo);
    CHECK(g.wake.count() > 0);
    CHECK(g.wake.count() == g.wake.edges.size());
}

TEST_CASE("wakes join the walls a wing spans between: the walls' Cp stays smooth") {
    const TriMesh mesh = wing_between_walls();
    const double a = 4 * std::numbers::pi / 180;
    Conditions c;
    c.velocity = {std::cos(a), 0, std::sin(a)};

    // The wake follows the freestream, so its plane cuts the walls across the mesh's rays.
    detail::WakeOptions wo;
    wo.direction = c.velocity;
    TriMesh repaired = mesh;
    repair(repaired);
    const detail::Geometry joined = detail::build_geometry(repaired, true, wo);
    wo.attach = false;
    const detail::Geometry loose = detail::build_geometry(repaired, true, wo);
    CHECK(loose.wake.count() == loose.wake.edges.size());
    CHECK(joined.wake.count() > joined.wake.edges.size());
    CHECK(joined.wake.edges.size() == loose.wake.edges.size());

    SolverOptions o;
    o.backend = potflow::Backend::Cpu;
    Solver solver(mesh, o);
    const Result r = solver.solve(c);
    CHECK(r.residual < 1e-6);
    const TriMesh& sm = solver.mesh();
    // On the walls behind the trailing edge, the wake's edge would be a free vortex along the
    // surface without the join: Cp below -3 within a panel of it.
    double worst = 0;
    for (std::size_t f = 0; f < sm.num_faces(); ++f) {
        const auto& v = sm.faces[f];
        const Vec3d ct = (sm.vertices[v[0]] + sm.vertices[v[1]] + sm.vertices[v[2]]) / 3.0;
        if (std::abs(ct.y) > 0.999 && ct.x > 1 && ct.x < 3.9 && std::abs(ct.z) < 0.5) {
            worst = std::min(worst, r.cp[f]);
        }
    }
    CHECK(worst > -0.6);
    // Symmetric about y = 0: no side force; the lift of a wing with large end plates.
    const double cl = r.force.z / (r.dynamic_pressure * 2);
    CHECK(std::abs(r.force.y) < 1e-3 * std::abs(r.force.z));
    CHECK(cl > 0.35);
    CHECK(cl < 0.45);
    // The wing's root sections see the same pressures on both sides.
    for (const double x : {0.1, 0.5, 0.9}) {
        const std::size_t right = nearest(sm, {x, 0.95, 0.05}), left = nearest(sm, {x, -0.95, 0.05});
        CHECK(std::abs(r.cp[right] - r.cp[left]) < 1e-3);
    }
}

TEST_CASE("wakes join walls whose first cells about the root are thin") {
    // Thirty rings on each wall's inner face, the first 0.6% of the way out: every face at the
    // trailing edge's root vertex has its centroid upstream of it. The join found no wall behind
    // the root there and left the wake's edge free along the wall: Cp -71 beside it.
    const TriMesh mesh = wing_between_walls(24, 16, 30);
    const double a = 4 * std::numbers::pi / 180;
    Conditions c;
    c.velocity = {std::cos(a), 0, std::sin(a)};
    SolverOptions o;
    o.backend = potflow::Backend::Cpu;
    Solver solver(mesh, o);
    const Result r = solver.solve(c);
    const TriMesh& sm = solver.mesh();
    double worst = 0;
    for (std::size_t f = 0; f < sm.num_faces(); ++f) {
        const auto& v = sm.faces[f];
        const Vec3d ct = (sm.vertices[v[0]] + sm.vertices[v[1]] + sm.vertices[v[2]]) / 3.0;
        if (std::abs(ct.y) > 0.999 && ct.x > 1 && ct.x < 3.9 && std::abs(ct.z) < 0.5) {
            worst = std::min(worst, r.cp[f]);
        }
    }
    CHECK(worst > -0.6);
    const double cl = r.force.z / (r.dynamic_pressure * 2);
    CHECK(cl > 0.35);
    CHECK(cl < 0.45);
}
