// Welding, cleaning and orienting triangle meshes so that panels see consistent outward normals.
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>

#include "core/edge_sort.hpp"
#include "core/mesh_repair.hpp"
#include "potflow/mesh.hpp"

namespace potflow {
namespace {

using Face = std::array<std::uint32_t, 3>;
constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();

// A set of faces (as sorted vertex triples), by open addressing: no allocation per face.
class FaceSet {
public:
    explicit FaceSet(std::size_t n) {
        std::size_t capacity = 16;
        while (capacity < 2 * n) {
            capacity <<= 1;
        }
        faces_.assign(capacity, {kNone, kNone, kNone});
        mask_ = capacity - 1;
    }

    // Adds f; false if it was there already.
    bool insert(const Face& f) {
        std::uint64_t h = 0x9E3779B97F4A7C15ull;
        for (std::uint32_t i : f) {
            h = (h ^ i) * 0xBF58476D1CE4E5B9ull;
            h ^= h >> 31;
        }
        for (std::size_t i = h & mask_;; i = (i + 1) & mask_) {
            if (faces_[i] == f) {
                return false;
            }
            if (faces_[i][0] == kNone) {
                faces_[i] = f;
                return true;
            }
        }
    }

private:
    std::vector<Face> faces_;
    std::size_t mask_ = 0;
};

double bbox_diagonal(const std::vector<Vec3d>& v) {
    if (v.empty()) {
        return 0.0;
    }
    Vec3d lo = v[0], hi = v[0];
    for (const Vec3d& p : v) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    return norm(hi - lo);
}

// Open addressing from cell keys (below 2^63) to the last vertex kept in each cell.
class CellTable {
public:
    explicit CellTable(std::size_t n) {
        std::size_t capacity = 16;
        while (capacity < 2 * n) {
            capacity <<= 1;
        }
        keys_.assign(capacity, kEmpty);
        heads_.resize(capacity);
        mask_ = capacity - 1;
    }

    // The slot of key: its head if `found`, else where to put it.
    std::uint32_t& slot(std::uint64_t key, bool& found) {
        std::size_t i = (key * 0x9E3779B97F4A7C15ull >> 20) & mask_;
        while (keys_[i] != key && keys_[i] != kEmpty) {
            i = (i + 1) & mask_;
        }
        found = keys_[i] == key;
        keys_[i] = key;
        return heads_[i];
    }

    [[nodiscard]] std::uint32_t head(std::uint64_t key) const {
        for (std::size_t i = (key * 0x9E3779B97F4A7C15ull >> 20) & mask_; keys_[i] != kEmpty;
             i = (i + 1) & mask_) {
            if (keys_[i] == key) {
                return heads_[i];
            }
        }
        return kNone;
    }

private:
    static constexpr std::uint64_t kEmpty = ~std::uint64_t{0};
    std::vector<std::uint64_t> keys_;
    std::vector<std::uint32_t> heads_;
    std::size_t mask_ = 0;
};

// Merges vertices closer than h, keeping the first one seen. Returns the old-to-new index map and
// the number of vertices merged away.
std::size_t weld(std::vector<Vec3d>& verts, double h, std::vector<std::uint32_t>& remap) {
    remap.assign(verts.size(), kNone);
    if (verts.empty() || !(h > 0.0)) {
        std::iota(remap.begin(), remap.end(), 0u);
        return 0;
    }
    // Cells a little over 2h wide: a vertex within h of p lies in p's cell or, along each axis, in
    // the neighbour on the side of the cell's middle p is on: 8 cells to search, not 27.
    const double inv = 1.0 / (2.000001 * h);
    auto key = [](std::int64_t i, std::int64_t j, std::int64_t k) {
        // 21 bits per axis is enough for 1 million cells per side of the bounding box at the
        // default tolerance; collisions beyond that only cost a distance check.
        constexpr std::int64_t m = (1 << 21) - 1;
        return static_cast<std::uint64_t>((i & m) | ((j & m) << 21) | ((k & m) << 42));
    };

    CellTable head(verts.size());
    std::vector<std::uint32_t> next;  // chain of kept vertices sharing a cell
    std::vector<Vec3d> kept;
    kept.reserve(verts.size());
    const double h2 = h * h;

    for (std::size_t v = 0; v < verts.size(); ++v) {
        const Vec3d p = verts[v];
        const double x = p.x * inv, y = p.y * inv, z = p.z * inv;
        const double fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
        const auto ci = static_cast<std::int64_t>(fx), cj = static_cast<std::int64_t>(fy),
                   ck = static_cast<std::int64_t>(fz);
        const std::int64_t si = x - fx < 0.5 ? -1 : 1, sj = y - fy < 0.5 ? -1 : 1,
                           sk = z - fz < 0.5 ? -1 : 1;
        std::uint32_t found = kNone;
        for (int c = 0; c < 8 && found == kNone; ++c) {
            const std::uint64_t cell = key(ci + ((c & 1) != 0 ? si : 0),
                                           cj + ((c & 2) != 0 ? sj : 0),
                                           ck + ((c & 4) != 0 ? sk : 0));
            for (std::uint32_t q = head.head(cell); q != kNone; q = next[q]) {
                const Vec3d d = kept[q] - p;
                if (dot(d, d) <= h2) {
                    found = q;
                    break;
                }
            }
        }
        if (found == kNone) {
            found = static_cast<std::uint32_t>(kept.size());
            kept.push_back(p);
            bool had = false;
            std::uint32_t& first = head.slot(key(ci, cj, ck), had);
            next.push_back(had ? first : kNone);
            first = found;
        }
        remap[v] = found;
    }
    const std::size_t merged = verts.size() - kept.size();
    verts = std::move(kept);
    return merged;
}

struct EdgeUse {
    std::uint64_t key;    // (min vertex, max vertex)
    std::uint32_t face;
    bool forward;         // the face walks the edge from min to max vertex
};

std::uint64_t edge_key(std::uint32_t a, std::uint32_t b) {
    const auto lo = std::min(a, b), hi = std::max(a, b);
    return (std::uint64_t{lo} << 32) | hi;
}

// All edge uses, sorted so that the uses of one edge are adjacent.
std::vector<EdgeUse> edge_uses(const std::vector<Face>& faces, std::size_t vertices) {
    std::vector<EdgeUse> uses;
    uses.reserve(3 * faces.size());
    for (std::uint32_t f = 0; f < faces.size(); ++f) {
        for (int k = 0; k < 3; ++k) {
            const auto a = faces[f][static_cast<std::size_t>(k)];
            const auto b = faces[f][static_cast<std::size_t>((k + 1) % 3)];
            uses.push_back({edge_key(a, b), f, a < b});
        }
    }
    detail::sort_edge_uses(uses, vertices);
    return uses;
}

struct UnionFind {
    std::vector<std::uint32_t> parent;
    explicit UnionFind(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
    std::uint32_t find(std::uint32_t x) {
        while (parent[x] != x) {
            x = parent[x] = parent[parent[x]];
        }
        return x;
    }
    void unite(std::uint32_t a, std::uint32_t b) { parent[find(a)] = find(b); }
};

}  // namespace

RepairReport repair(TriMesh& mesh, const RepairOptions& options) {
    std::vector<std::uint32_t> source;
    return detail::repair(mesh, options, source);
}

RepairReport detail::repair(TriMesh& mesh, const RepairOptions& options,
                            std::vector<std::uint32_t>& source) {
    RepairReport report;

    // 1. Weld coincident vertices.
    std::vector<std::uint32_t> remap;
    report.welded_vertices =
        weld(mesh.vertices, options.weld_tolerance * bbox_diagonal(mesh.vertices), remap);
    std::vector<std::uint32_t> first(mesh.vertices.size(), kNone);  // welded -> given
    for (std::uint32_t v = static_cast<std::uint32_t>(remap.size()); v-- > 0;) {
        first[remap[v]] = v;
    }
    for (Face& f : mesh.faces) {
        for (auto& i : f) {
            i = remap[i];
        }
    }

    // 2. Drop degenerate faces (repeated vertex or no area) and duplicates of a face already kept.
    const double diag = bbox_diagonal(mesh.vertices);
    const double min_area2 = std::pow(1e-12 * diag * diag, 2);
    FaceSet seen(mesh.faces.size());
    std::vector<Face> faces;
    faces.reserve(mesh.faces.size());
    for (const Face& f : mesh.faces) {
        if (f[0] == f[1] || f[1] == f[2] || f[0] == f[2]) {
            continue;
        }
        const Vec3d n = cross(mesh.vertices[f[1]] - mesh.vertices[f[0]],
                              mesh.vertices[f[2]] - mesh.vertices[f[0]]);
        if (dot(n, n) <= min_area2) {
            continue;
        }
        Face s = f;
        std::ranges::sort(s);
        if (!seen.insert(s)) {
            continue;
        }
        faces.push_back(f);
    }
    report.removed_faces = mesh.faces.size() - faces.size();

    // 3. Edge topology and connected pieces.
    const std::vector<EdgeUse> uses = edge_uses(faces, mesh.vertices.size());
    UnionFind pieces(faces.size());
    // Adjacency across manifold edges: for each face edge, the neighbour face and whether the two
    // walk the shared edge the same way (which means their windings disagree).
    std::vector<std::array<std::uint32_t, 3>> neighbour(faces.size(), {kNone, kNone, kNone});
    std::vector<std::array<bool, 3>> same_direction(faces.size());
    std::vector<bool> face_on_boundary(faces.size(), false);
    auto local_edge = [&](std::uint32_t f, std::uint64_t key) {
        for (int k = 0; k < 3; ++k) {
            if (edge_key(faces[f][static_cast<std::size_t>(k)],
                         faces[f][static_cast<std::size_t>((k + 1) % 3)]) == key) {
                return static_cast<std::size_t>(k);
            }
        }
        return std::size_t{0};
    };
    for (std::size_t i = 0; i < uses.size();) {
        std::size_t j = i;
        while (j < uses.size() && uses[j].key == uses[i].key) {
            ++j;
        }
        const std::size_t count = j - i;
        if (count == 1) {
            ++report.boundary_edges;
            face_on_boundary[uses[i].face] = true;
        } else if (count == 2) {
            const EdgeUse& a = uses[i];
            const EdgeUse& b = uses[i + 1];
            pieces.unite(a.face, b.face);
            const std::size_t ka = local_edge(a.face, a.key), kb = local_edge(b.face, b.key);
            neighbour[a.face][ka] = b.face;
            neighbour[b.face][kb] = a.face;
            same_direction[a.face][ka] = same_direction[b.face][kb] = (a.forward == b.forward);
        } else {
            ++report.nonmanifold_edges;
            for (std::size_t u = i; u < j; ++u) {
                pieces.unite(uses[u].face, uses[i].face);
                face_on_boundary[uses[u].face] = true;  // the piece is not a closed surface
            }
        }
        i = j;
    }

    // 4. Consistent winding within each piece, by breadth-first flips across manifold edges.
    if (options.orient) {
        std::vector<bool> visited(faces.size(), false), flipped(faces.size(), false);
        std::queue<std::uint32_t> queue;
        for (std::uint32_t seed = 0; seed < faces.size(); ++seed) {
            if (visited[seed]) {
                continue;
            }
            visited[seed] = true;
            queue.push(seed);
            while (!queue.empty()) {
                const std::uint32_t f = queue.front();
                queue.pop();
                for (std::size_t k = 0; k < 3; ++k) {
                    const std::uint32_t g = neighbour[f][k];
                    if (g == kNone || visited[g]) {
                        continue;
                    }
                    visited[g] = true;
                    // Neighbours must walk a shared edge in opposite directions. Each face's own
                    // flip toggles that relation, so g flips when the stored relation, corrected
                    // for f's flip, says they agree.
                    flipped[g] = same_direction[f][k] != flipped[f];
                    queue.push(g);
                }
            }
        }
        for (std::uint32_t f = 0; f < faces.size(); ++f) {
            if (flipped[f]) {
                std::swap(faces[f][1], faces[f][2]);
                ++report.flipped_faces;
            }
        }
    }

    // 5. Turn each closed piece outward: its signed volume must be positive.
    std::vector<std::uint32_t> piece_index(faces.size(), kNone);  // by the piece's root face
    std::vector<double> volume;
    std::vector<bool> closed;
    std::vector<std::size_t> piece_of(faces.size());
    for (std::uint32_t f = 0; f < faces.size(); ++f) {
        std::uint32_t& index = piece_index[pieces.find(f)];
        if (index == kNone) {
            index = static_cast<std::uint32_t>(volume.size());
            volume.push_back(0.0);
            closed.push_back(true);
        }
        const std::size_t p = index;
        piece_of[f] = p;
        const Vec3d& a = mesh.vertices[faces[f][0]];
        const Vec3d& b = mesh.vertices[faces[f][1]];
        const Vec3d& c = mesh.vertices[faces[f][2]];
        volume[p] += dot(a, cross(b, c));
        if (face_on_boundary[f]) {
            closed[p] = false;
        }
    }
    report.components = volume.size();
    report.closed_components = static_cast<std::size_t>(std::ranges::count(closed, true));
    if (options.orient) {
        for (std::uint32_t f = 0; f < faces.size(); ++f) {
            const std::size_t p = piece_of[f];
            if (closed[p] && volume[p] < 0.0) {
                std::swap(faces[f][1], faces[f][2]);
                ++report.flipped_faces;
            }
        }
    }

    // 6. Drop vertices no face uses.
    std::vector<std::uint32_t> used(mesh.vertices.size(), kNone);
    std::vector<Vec3d> verts;
    verts.reserve(mesh.vertices.size());
    source.clear();
    for (Face& f : faces) {
        for (auto& i : f) {
            if (used[i] == kNone) {
                used[i] = static_cast<std::uint32_t>(verts.size());
                verts.push_back(mesh.vertices[i]);
                source.push_back(first[i]);
            }
            i = used[i];
        }
    }
    mesh.vertices = std::move(verts);
    mesh.faces = std::move(faces);
    return report;
}

}  // namespace potflow
