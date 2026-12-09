#include "core/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "core/edge_sort.hpp"
#include "core/parallel.hpp"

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
    sort_edge_uses(uses, mesh.vertices.size());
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

using Barriers = std::vector<std::array<bool, 3>>;

// Appends face p's gradient stencil (neighbours and weights) to index and weight; ring is scratch.
void stencil(const Geometry& g, const Neighbours& nb, const Barriers& barrier, std::uint32_t p,
             std::vector<std::uint32_t>& ring, std::vector<std::uint32_t>& index,
             std::vector<Vec3d>& weight) {
    const Vec3d np = g.body.normal[p];
    const Vec3d e1 = any_perpendicular(np), e2 = cross(np, e1);
    for (int attempt = 0; attempt < 3; ++attempt) {
        const int depth = attempt == 0 ? 2 : 3;
        const bool cross_barriers = attempt == 2;
        ring.assign(1, p);
        std::size_t begin = 0;
        for (int level = 0; level < depth; ++level) {
            const std::size_t end = ring.size();
            for (std::size_t i = begin; i < end; ++i) {
                const std::uint32_t f = ring[i];
                for (std::uint32_t k = 0; k < 3; ++k) {
                    const std::uint32_t o = nb[f][k];
                    if (o == kNone || (barrier[f][k] && !cross_barriers) ||
                        std::ranges::find(ring, o) != ring.end()) {
                        continue;
                    }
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
            index.push_back(ring[i]);
            weight.push_back(e1 * gx + e2 * gy);
        }
        return;
    }
}

}  // namespace

void PanelSet::resize(std::size_t n) {
    for (auto* v : {&v0, &v1, &v2, &centroid, &normal, &area}) {
        v->resize(n);
    }
    size.resize(n);
}

void PanelSet::set(std::size_t i, const Vec3d& a, const Vec3d& b, const Vec3d& c) {
    v0[i] = a;
    v1[i] = b;
    v2[i] = c;
    const Vec3d m = (a + b + c) / 3.0;
    centroid[i] = m;
    const Vec3d av = cross(b - a, c - a) * 0.5;
    area[i] = av;
    normal[i] = normalized(av);
    size[i] = std::max({norm(a - m), norm(b - m), norm(c - m)});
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
    g.body.resize(mesh.num_faces());
    parallel_for(mesh.num_faces(), [&](std::size_t i) {
        const auto& f = mesh.faces[i];
        g.body.set(i, vertex(f[0]), vertex(f[1]), vertex(f[2]));
    });

    const Neighbours nb = face_neighbours(mesh);
    // Edges that stencils must not cross: trailing edges and sharp feature edges.
    Barriers barrier(mesh.num_faces(), {false, false, false});
    const double cos_feature = std::cos(feature_angle_deg * std::numbers::pi / 180);

    if (wakes) {
        const Vec3d d = normalized(options.direction);
        const double cos_te = std::cos(options.min_angle_deg * std::numbers::pi / 180);
        g.wake.direction = d;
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
                g.wake.a.push_back(b);
                g.wake.b.push_back(a);
                g.wake.upper.push_back(f1);
                g.wake.lower.push_back(f2);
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
    // Built in chunks of faces in parallel, then joined in order.
    const std::size_t n = mesh.num_faces();
    constexpr std::size_t kChunk = 1024;
    const std::size_t chunks = (n + kChunk - 1) / kChunk;
    std::vector<std::vector<std::uint32_t>> chunk_index(chunks);
    std::vector<std::vector<Vec3d>> chunk_weight(chunks);
    g.grad_offset.assign(n + 1, 0);
    parallel_for(chunks, [&](std::size_t c) {
        std::vector<std::uint32_t> ring;
        for (std::size_t p = c * kChunk, pe = std::min(n, p + kChunk); p < pe; ++p) {
            const std::size_t before = chunk_index[c].size();
            stencil(g, nb, barrier, static_cast<std::uint32_t>(p), ring, chunk_index[c],
                    chunk_weight[c]);
            g.grad_offset[p + 1] = static_cast<std::uint32_t>(chunk_index[c].size() - before);
        }
    });
    for (std::size_t p = 0; p < n; ++p) {
        g.grad_offset[p + 1] += g.grad_offset[p];
    }
    g.grad_index.resize(g.grad_offset[n]);
    g.grad_weight.resize(g.grad_offset[n]);
    parallel_for(chunks, [&](std::size_t c) {
        const std::size_t at = g.grad_offset[c * kChunk];
        std::ranges::copy(chunk_index[c], g.grad_index.begin() + static_cast<std::ptrdiff_t>(at));
        std::ranges::copy(chunk_weight[c],
                          g.grad_weight.begin() + static_cast<std::ptrdiff_t>(at));
    });
    return g;
}

}  // namespace potflow::detail
