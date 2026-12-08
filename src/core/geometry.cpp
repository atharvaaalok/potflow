#include "core/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace potflow::detail {
namespace {

constexpr std::uint32_t kNone = 0xffffffffu;

// For each face edge k (from vertex k to k+1), the face across it, or kNone.
using Neighbours = std::vector<std::array<std::uint32_t, 3>>;

Neighbours face_neighbours(const TriMesh& mesh) {
    struct Use {
        std::uint64_t key;
        std::uint32_t face, edge;
    };
    std::vector<Use> uses;
    uses.reserve(3 * mesh.num_faces());
    for (std::uint32_t f = 0; f < mesh.num_faces(); ++f) {
        for (std::uint32_t k = 0; k < 3; ++k) {
            const auto a = mesh.faces[f][k], b = mesh.faces[f][(k + 1) % 3];
            uses.push_back({(std::uint64_t{std::min(a, b)} << 32) | std::max(a, b), f, k});
        }
    }
    std::ranges::sort(uses, {}, &Use::key);
    Neighbours nb(mesh.num_faces(), {kNone, kNone, kNone});
    for (std::size_t i = 0; i < uses.size();) {
        std::size_t j = i;
        while (j < uses.size() && uses[j].key == uses[i].key) {
            ++j;
        }
        if (j - i == 2) {  // manifold edges only
            nb[uses[i].face][uses[i].edge] = uses[i + 1].face;
            nb[uses[i + 1].face][uses[i + 1].edge] = uses[i].face;
        }
        i = j;
    }
    return nb;
}

Vec3d any_perpendicular(const Vec3d& n) {
    const Vec3d axis = std::abs(n.x) < 0.6 ? Vec3d{1, 0, 0} : Vec3d{0, 1, 0};
    return normalized(cross(n, axis));
}

}  // namespace

void PanelSet::add(const Vec3d& a, const Vec3d& b, const Vec3d& c) {
    v0.push_back(a);
    v1.push_back(b);
    v2.push_back(c);
    const Vec3d m = (a + b + c) / 3.0;
    centroid.push_back(m);
    const Vec3d av = cross(b - a, c - a) * 0.5;
    area.push_back(av);
    normal.push_back(normalized(av));
    size.push_back(std::max({norm(a - m), norm(b - m), norm(c - m)}));
}

Geometry build_geometry(const TriMesh& mesh, bool wakes, const WakeOptions& options,
                        double feature_angle_deg) {
    Geometry g;
    Vec3d lo = mesh.vertices.empty() ? Vec3d{} : mesh.vertices[0], hi = lo;
    for (const Vec3d& p : mesh.vertices) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    g.origin = (lo + hi) * 0.5;
    g.length = norm(hi - lo);
    auto vertex = [&](std::uint32_t i) { return mesh.vertices[i] - g.origin; };
    for (const auto& f : mesh.faces) {
        g.body.add(vertex(f[0]), vertex(f[1]), vertex(f[2]));
    }

    const Neighbours nb = face_neighbours(mesh);
    // Edges that stencils must not cross: trailing edges and sharp feature edges.
    std::vector<std::array<bool, 3>> barrier(mesh.num_faces(), {false, false, false});
    const double cos_feature = std::cos(feature_angle_deg * std::numbers::pi / 180);

    if (wakes) {
        const Vec3d d = normalized(options.direction);
        const double cos_te = std::cos(options.min_angle_deg * std::numbers::pi / 180);
        const double wake_len = options.length > 0 ? options.length : 50.0 * g.length;
        for (std::uint32_t f1 = 0; f1 < mesh.num_faces(); ++f1) {
            for (std::uint32_t k = 0; k < 3; ++k) {
                const std::uint32_t f2 = nb[f1][k];
                if (f2 == kNone || f2 < f1) {
                    continue;  // boundary edge, or already seen from the other face
                }
                const Vec3d n1 = g.body.normal[f1], n2 = g.body.normal[f2];
                if (dot(n1, n2) > cos_te) {
                    continue;  // not sharp enough
                }
                const std::uint32_t ia = mesh.faces[f1][k], ib = mesh.faces[f1][(k + 1) % 3];
                const Vec3d a = vertex(ia), b = vertex(ib);
                const Vec3d mid = (a + b) * 0.5;
                if (dot(n1, g.body.centroid[f2] - mid) > 0) {
                    continue;  // concave
                }
                ++g.sharp_edges;
                const Vec3d t = normalized(b - a);
                if (std::abs(dot(t, d)) > 0.95) {
                    continue;  // edge runs with the flow: a chine, not a trailing edge
                }
                // Both faces must lie upstream of the edge.
                if (dot(g.body.centroid[f1] - mid, d) >= 0 ||
                    dot(g.body.centroid[f2] - mid, d) >= 0) {
                    continue;
                }
                // f1 walks a -> b; the wake continues f1's surface, so it walks b -> a.
                const Vec3d a2 = a + d * wake_len, b2 = b + d * wake_len;
                g.wake.panels.add(b, a, a2);
                g.wake.panels.add(b, a2, b2);
                for (int i = 0; i < 2; ++i) {
                    g.wake.upper.push_back(f1);
                    g.wake.lower.push_back(f2);
                }
                g.wake.edges.push_back({ia, ib});
                barrier[f1][k] = true;
                for (std::uint32_t k2 = 0; k2 < 3; ++k2) {
                    if (nb[f2][k2] == f1) {
                        barrier[f2][k2] = true;
                    }
                }
            }
        }
    }
    for (std::uint32_t f = 0; f < mesh.num_faces(); ++f) {
        for (std::uint32_t k = 0; k < 3; ++k) {
            const std::uint32_t o = nb[f][k];
            if (o != kNone && dot(g.body.normal[f], g.body.normal[o]) < cos_feature) {
                barrier[f][k] = true;
            }
        }
    }

    // Gradient stencils: faces within two edge-steps that do not cross a barrier; if that cannot
    // fix a gradient (fewer than two independent directions), widen and then allow crossings.
    const std::size_t n = mesh.num_faces();
    g.grad_offset.assign(1, 0);
    std::vector<std::uint32_t> stamp(n, kNone), ring;
    for (std::uint32_t p = 0; p < n; ++p) {
        const Vec3d np = g.body.normal[p];
        const Vec3d e1 = any_perpendicular(np), e2 = cross(np, e1);
        bool done = false;
        for (int attempt = 0; attempt < 3 && !done; ++attempt) {
            const int depth = attempt == 0 ? 2 : 3;
            const bool cross_barriers = attempt == 2;
            ring.assign(1, p);
            stamp[p] = p * 4 + static_cast<std::uint32_t>(attempt);  // unique per (p, attempt)
            std::size_t begin = 0;
            for (int level = 0; level < depth; ++level) {
                const std::size_t end = ring.size();
                for (std::size_t i = begin; i < end; ++i) {
                    const std::uint32_t f = ring[i];
                    for (std::uint32_t k = 0; k < 3; ++k) {
                        const std::uint32_t o = nb[f][k];
                        if (o == kNone || stamp[o] == stamp[p] ||
                            (barrier[f][k] && !cross_barriers)) {
                            continue;
                        }
                        stamp[o] = stamp[p];
                        ring.push_back(o);
                    }
                }
                begin = end;
            }
            // Weighted least squares in the tangent plane of p.
            double m11 = 0, m12 = 0, m22 = 0;
            for (std::size_t i = 1; i < ring.size(); ++i) {
                const Vec3d dx = g.body.centroid[ring[i]] - g.body.centroid[p];
                const double w = 1.0 / dot(dx, dx);
                const double x = dot(dx, e1), y = dot(dx, e2);
                m11 += w * x * x, m12 += w * x * y, m22 += w * y * y;
            }
            const double det = m11 * m22 - m12 * m12;
            if (ring.size() < 3 || !(det > 1e-6 * (m11 + m22) * (m11 + m22))) {
                continue;
            }
            for (std::size_t i = 1; i < ring.size(); ++i) {
                const Vec3d dx = g.body.centroid[ring[i]] - g.body.centroid[p];
                const double w = 1.0 / dot(dx, dx);
                const double x = dot(dx, e1), y = dot(dx, e2);
                const double gx = w * (m22 * x - m12 * y) / det;
                const double gy = w * (m11 * y - m12 * x) / det;
                g.grad_index.push_back(ring[i]);
                g.grad_weight.push_back(e1 * gx + e2 * gy);
            }
            done = true;
        }
        g.grad_offset.push_back(static_cast<std::uint32_t>(g.grad_index.size()));
    }
    return g;
}

}  // namespace potflow::detail
