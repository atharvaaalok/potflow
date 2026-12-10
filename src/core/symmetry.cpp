#include "core/symmetry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace potflow::detail {
namespace {

// Vertices closer to a plane than this times the mesh's size lie on it (single-precision STL
// coordinates of a vertex meant to be on it are off by about 1e-7 of that).
constexpr double kOnPlane = 1e-6;

}  // namespace

Mirrored mirror(const TriMesh& mesh, std::span<const Plane> planes) {
    if (planes.size() > 3) {
        throw std::invalid_argument("potflow: at most three symmetry planes");
    }
    std::vector<Vec3d> normal;
    for (const Plane& p : planes) {
        if (norm(p.normal) == 0) {
            throw std::invalid_argument("potflow: a symmetry plane needs a nonzero normal");
        }
        normal.push_back(normalized(p.normal));
    }
    for (std::size_t i = 0; i < normal.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (std::abs(dot(normal[i], normal[j])) > 1e-9) {
                throw std::invalid_argument("potflow: symmetry planes must be at right angles");
            }
        }
    }
    Mirrored m;
    m.own.vertices = mesh.vertices;
    // Only the vertices faces use count (a file may hold others).
    std::vector<bool> used(mesh.vertices.size(), false);
    for (const auto& f : mesh.faces) {
        used[f[0]] = used[f[1]] = used[f[2]] = true;
    }
    Vec3d lo = mesh.faces.empty() ? Vec3d{} : mesh.vertices[mesh.faces[0][0]], hi = lo;
    for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
        if (used[v]) {
            const Vec3d& x = mesh.vertices[v];
            lo = {std::min(lo.x, x.x), std::min(lo.y, x.y), std::min(lo.z, x.z)};
            hi = {std::max(hi.x, x.x), std::max(hi.y, x.y), std::max(hi.z, x.z)};
        }
    }
    const double tol = kOnPlane * norm(hi - lo);
    // on[v]: bit p set if vertex v lies on plane p.
    std::vector<std::uint8_t> on(mesh.vertices.size(), 0);
    for (std::size_t p = 0; p < planes.size(); ++p) {
        double below = 0, above = 0;
        for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
            if (!used[v]) {
                continue;
            }
            const double d = dot(mesh.vertices[v] - planes[p].point, normal[p]);
            below = std::min(below, d), above = std::max(above, d);
            if (std::abs(d) <= tol) {
                m.own.vertices[v] -= normal[p] * d;
                on[v] |= static_cast<std::uint8_t>(1u << p);
            }
        }
        if (below < -tol && above > tol) {
            throw std::invalid_argument("potflow: the mesh lies on both sides of a symmetry plane");
        }
    }
    for (const auto& f : mesh.faces) {
        if ((on[f[0]] & on[f[1]] & on[f[2]]) == 0) {
            m.own.faces.push_back(f);
        }
    }
    if (m.own.faces.empty()) {
        throw std::invalid_argument("potflow: every face lies on a symmetry plane");
    }
    m.map.on = on;
    m.map.normal = normal;

    // Copy k reflects across the planes whose bits k has. A vertex's image across planes it lies
    // on is itself, so it takes the index of the copy without those reflections.
    m.copies = std::size_t{1} << planes.size();
    const std::size_t nv = mesh.vertices.size();
    std::vector<std::uint32_t> index(nv * m.copies, UINT32_MAX);
    auto vertex = [&](std::size_t k, std::uint32_t v) {
        const std::size_t c = k & ~static_cast<std::size_t>(on[v]);
        std::uint32_t& i = index[c * nv + v];
        if (i == UINT32_MAX) {
            Vec3d x = m.own.vertices[v];
            for (std::size_t p = 0; p < planes.size(); ++p) {
                if ((c >> p) & 1) {
                    x -= normal[p] * (2 * dot(x - planes[p].point, normal[p]));
                }
            }
            i = static_cast<std::uint32_t>(m.all.vertices.size());
            m.all.vertices.push_back(x);
            m.map.source.push_back(v);
            m.map.copy.push_back(static_cast<std::uint8_t>(c));
        }
        return i;
    };
    m.all.faces.reserve(m.own.faces.size() * m.copies);
    for (std::size_t k = 0; k < m.copies; ++k) {
        const bool flip = std::popcount(k) % 2 == 1;  // an odd number of reflections turns faces
        for (const auto& f : m.own.faces) {
            const std::uint32_t a = vertex(k, f[0]), b = vertex(k, f[1]), c = vertex(k, f[2]);
            m.all.faces.push_back(flip ? std::array{a, c, b} : std::array{a, b, c});
        }
    }
    return m;
}

void MirrorMap::pull_back(std::span<const Vec3d> all_bar, std::span<Vec3d> own_bar) const {
    // Reflections and projections onto the planes, which are at right angles, are symmetric and
    // commute: the transpose of reflecting a projected vertex is projecting a reflected cotangent.
    for (std::size_t i = 0; i < source.size(); ++i) {
        Vec3d x = all_bar[i];
        const std::uint32_t v = source[i];
        for (std::size_t p = 0; p < normal.size(); ++p) {
            if ((copy[i] >> p) & 1) {
                x -= normal[p] * (2 * dot(x, normal[p]));
            }
            if ((on[v] >> p) & 1) {
                x -= normal[p] * dot(x, normal[p]);
            }
        }
        own_bar[v] += x;
    }
}

bool symmetric(const Conditions& c, std::span<const Plane> planes) {
    for (const Plane& p : planes) {
        const Vec3d n = normalized(p.normal);
        const Vec3d across = c.rotation - n * dot(c.rotation, n);
        if (std::abs(dot(c.velocity, n)) > 1e-9 * norm(c.velocity) ||
            norm(across) > 1e-9 * norm(c.rotation)) {
            return false;
        }
    }
    return true;
}

}  // namespace potflow::detail
