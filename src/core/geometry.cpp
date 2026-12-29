#include "core/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <span>
#include <functional>
#include <unordered_map>
#include <unordered_set>

#include "core/edge_sort.hpp"
#include "core/parallel.hpp"
#include "core/row_scale.hpp"
#include "kernels/panel.hpp"

namespace potflow::detail {
namespace {

constexpr std::uint32_t kNone = kNoPanel;

// For each face edge k (from vertex k to k+1), the face across it, or kNone.
using Neighbours = std::vector<std::array<std::uint32_t, 3>>;

// The face across each face edge, where exactly two faces share it; open[f][k] marks the edges
// only face f uses (not those three or more share).
Neighbours face_neighbours(const TriMesh& mesh, std::vector<std::array<bool, 3>>* open = nullptr) {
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
    if (open) {
        open->assign(mesh.num_faces(), {false, false, false});
    }
    for (std::size_t i = 0; i < uses.size();) {
        std::size_t j = i;
        while (j < uses.size() && uses[j].key == uses[i].key) {
            ++j;
        }
        if (j - i == 2) {  // manifold edges only
            nb[uses[i].face][uses[i].edge] = uses[i + 1].face;
            nb[uses[i + 1].face][uses[i + 1].edge] = uses[i].face;
        } else if (j - i == 1 && open) {
            (*open)[uses[i].face][uses[i].edge] = true;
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
             std::vector<std::uint32_t>& ring, std::vector<double>& xyw,
             std::vector<std::uint32_t>& index, std::vector<Vec3d>& weight) {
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
        // Weighted least squares in the tangent plane of p: each neighbour's offset (x, y) and
        // weight once, in xyw.
        double m11 = 0, m12 = 0, m22 = 0;
        xyw.resize(3 * ring.size());
        for (std::size_t i = 1; i < ring.size(); ++i) {
            const Vec3d dx = g.body.centroid[ring[i]] - g.body.centroid[p];
            const double w = 1.0 / dot(dx, dx);
            const double x = dot(dx, e1), y = dot(dx, e2);
            m11 += w * x * x, m12 += w * x * y, m22 += w * y * y;
            xyw[3 * i] = x, xyw[3 * i + 1] = y, xyw[3 * i + 2] = w;
        }
        const double det = m11 * m22 - m12 * m12;
        if (ring.size() < 3 || !(det > 1e-6 * (m11 + m22) * (m11 + m22))) {
            continue;
        }
        const double inv = 1.0 / det;
        for (std::size_t i = 1; i < ring.size(); ++i) {
            const double x = xyw[3 * i], y = xyw[3 * i + 1], w = xyw[3 * i + 2] * inv;
            const double gx = w * (m22 * x - m12 * y);
            const double gy = w * (m11 * y - m12 * x);
            index.push_back(ring[i]);
            weight.push_back(e1 * gx + e2 * gy);
        }
        return;
    }
}

// Faces around each vertex, CSR.
struct Incidence {
    std::vector<std::uint32_t> offset, face;
    [[nodiscard]] std::span<const std::uint32_t> of(std::uint32_t v) const {
        return {face.data() + offset[v], face.data() + offset[v + 1]};
    }
};

Incidence vertex_faces(const TriMesh& mesh) {
    Incidence inc;
    inc.offset.assign(mesh.vertices.size() + 1, 0);
    for (const auto& f : mesh.faces) {
        for (std::uint32_t v : f) {
            ++inc.offset[v + 1];
        }
    }
    for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
        inc.offset[v + 1] += inc.offset[v];
    }
    inc.face.resize(inc.offset.back());
    std::vector<std::uint32_t> at(inc.offset.begin(), inc.offset.end() - 1);
    for (std::uint32_t f = 0; f < mesh.num_faces(); ++f) {
        for (std::uint32_t v : mesh.faces[f]) {
            inc.face[at[v]++] = f;
        }
    }
    return inc;
}

// Wakes joined to the bodies they leave. A trailing edge that ends on another body (a wing's root
// on a fuselage) sheds a strip whose inner edge runs along that body, or close to it: a free vortex
// where the flow has none, and the body's panels beside it see it. Instead the wake meets the body
// along the curve where the strip's plane cuts the body, from the trailing edge to the body's aft
// end, and the doublet strength jumps across that curve on the body as it does across the wake.
// The curve follows mesh edges, whose vertices are moved along the surface onto the plane (by less
// than half an edge). Further strips of the same strength, one from each of the curve's edges,
// carry the wake's inner edge along it: they sum to the wake between the curve and the strip's
// straight inner edge, all in its plane. Gradient stencils do not cross the curve. A vertex whose
// move would spoil a face stays, and its strips leave from just off the surface.
void attach_wakes(const TriMesh& mesh, std::vector<Vec3d>& pos, const Neighbours& nb,
                  Geometry& g, Barriers& barrier) {
    const std::size_t nverts = pos.size(), nf = mesh.num_faces();
    const std::size_t strips = g.wake.count();
    if (strips == 0) {
        return;
    }
    const Incidence inc = vertex_faces(mesh);
    const Vec3d d = g.wake.direction;
    std::vector<std::uint32_t> te_uses(nverts, 0);
    std::vector<bool> te_face(nf, false);
    for (std::size_t s = 0; s < strips; ++s) {
        ++te_uses[g.wake.edges[s][0]];
        ++te_uses[g.wake.edges[s][1]];
        te_face[g.wake.upper[s]] = true;
        if (g.wake.lower[s] != kNone) {
            te_face[g.wake.lower[s]] = true;
        }
    }
    auto area_vector = [&](std::uint32_t f) {
        const auto& v = mesh.faces[f];
        return cross(pos[v[1]] - pos[v[0]], pos[v[2]] - pos[v[0]]);
    };
    auto mark = [&](std::uint32_t a, std::uint32_t b) {
        for (std::uint32_t f : inc.of(a)) {
            for (std::uint32_t k = 0; k < 3; ++k) {
                const std::uint32_t p = mesh.faces[f][k], q = mesh.faces[f][(k + 1) % 3];
                if ((p == a && q == b) || (p == b && q == a)) {
                    barrier[f][k] = true;
                }
            }
        }
    };
    const double cos_smooth = std::cos(25 * std::numbers::pi / 180);
    const double kAft = std::sin(10 * std::numbers::pi / 180);
    // A cut follows the surface where the wake's plane meets it at 8 degrees or more: on a rounded
    // underside that sweeps up it grazes for a long way before it leaves the body.
    const double kGrazing = std::cos(8 * std::numbers::pi / 180);
    std::vector<bool> fixed(nverts, false);  // on a cut: stays where it is from then on
    std::unordered_set<std::uint32_t> touched;
    // Adds a strip carrying strip s's wake edge from vertex p to vertex q, for a cut that leaves
    // strip s's end a (else b).
    auto carry = [&](std::size_t s, bool at_a, std::uint32_t pv, const Vec3d& p, std::uint32_t qv,
                     const Vec3d& q) {
        if (norm(cross(q - p, d)) <= 1e-6 * norm(q - p)) {
            return;  // along the flow: no width
        }
        g.wake.a.push_back(at_a ? q : p);
        g.wake.b.push_back(at_a ? p : q);
        g.wake.ends.push_back(at_a ? std::array{qv, pv} : std::array{pv, qv});
        g.wake.upper.push_back(g.wake.upper[s]);
        g.wake.lower.push_back(g.wake.lower[s]);
    };
    struct End {
        std::size_t strip;
        bool at_a;
        std::uint32_t vertex;
        double length;  // from its trailing edge
    };
    std::vector<End> ends;

    auto unit_normal = [&](std::uint32_t f) { return normalized(area_vector(f)); };
    auto vertex_normal = [&](std::uint32_t v) {
        Vec3d n{};
        for (std::uint32_t f : inc.of(v)) {
            n = n + area_vector(f);
        }
        return normalized(n);
    };
    // A vertex lifted off the surface along its normal: by a thousandth of its longest edge, or
    // more where the surface bends (enough to keep a strip to a neighbour clear of it).
    auto lifted = [&](std::uint32_t v) {
        const Vec3d n = vertex_normal(v);
        double edge = 0, bend = 0;
        for (std::uint32_t f : inc.of(v)) {
            bend = std::max(bend, std::acos(std::clamp(dot(n, unit_normal(f)), -1.0, 1.0)));
            for (std::uint32_t w : mesh.faces[f]) {
                edge = std::max(edge, norm(pos[w] - pos[v]));
            }
        }
        return pos[v] + n * (edge * std::max(1e-3, bend));
    };
    // Where a wake's edge leaves vertex v: on it where the surface faces aft (the strip leaves
    // the surface at once), else just off it.
    auto off = [&](std::uint32_t v) {
        return dot(vertex_normal(v), d) > kAft ? pos[v] : lifted(v);
    };
    auto smooth_at = [&](std::uint32_t v, const Vec3d& nv) {
        for (std::uint32_t f : inc.of(v)) {
            if (dot(unit_normal(f), nv) <= cos_smooth) {
                return false;
            }
        }
        return true;
    };
    // The step that moves vertex v by a unit distance along the plane's normal np while staying
    // on the surface: within the tangent plane if v is smooth, along the crease if it lies on one
    // sharp edge. None at a corner, or where the surface is nearly parallel to the plane.
    auto surface_step = [&](std::uint32_t v, const Vec3d& nv,
                            const Vec3d& np) -> std::optional<Vec3d> {
        if (smooth_at(v, nv)) {
            const double c = dot(np, nv);
            if (std::abs(c) > kGrazing) {
                return std::nullopt;
            }
            return (np - nv * c) / (1 - c * c);
        }
        const Vec3d na = unit_normal(inc.of(v)[0]);
        Vec3d nb2 = na;
        for (std::uint32_t f : inc.of(v)) {
            if (const Vec3d n = unit_normal(f); dot(n, na) < dot(nb2, na)) {
                nb2 = n;
            }
        }
        for (std::uint32_t f : inc.of(v)) {
            const Vec3d n = unit_normal(f);
            if (std::max(dot(n, na), dot(n, nb2)) <= cos_smooth) {
                return std::nullopt;
            }
        }
        const Vec3d t = normalized(cross(na, nb2));
        const double den = dot(t, np);
        if (std::abs(den) < 0.3) {
            return std::nullopt;
        }
        return t / den;
    };
    // Moves the vertices to their targets and relaxes the smooth, free vertices within two rings
    // of them along their tangent planes (a few Laplacian sweeps). Undoes it all if faces would
    // shrink to a fifth or turn by more than 25 degrees, and returns those.
    auto relax = [&](const std::vector<std::pair<std::uint32_t, Vec3d>>& targets) {
        std::vector<std::uint32_t> ring;
        std::unordered_set<std::uint32_t> in_ring;
        for (const auto& [u, x] : targets) {
            ring.push_back(u);
            in_ring.insert(u);
        }
        for (std::size_t level = 0, begin = 0; level < 2; ++level) {
            const std::size_t end = ring.size();
            for (std::size_t i = begin; i < end; ++i) {
                for (std::uint32_t f : inc.of(ring[i])) {
                    for (std::uint32_t w : mesh.faces[f]) {
                        if (in_ring.insert(w).second) {
                            ring.push_back(w);
                        }
                    }
                }
            }
            begin = end;
        }
        std::unordered_map<std::uint32_t, Vec3d> before_face;
        std::vector<std::uint32_t> spoiled;
        for (std::uint32_t v : ring) {
            for (std::uint32_t f : inc.of(v)) {
                before_face.emplace(f, area_vector(f));
            }
        }
        std::vector<std::pair<std::uint32_t, Vec3d>> free;  // vertex, its normal
        for (std::uint32_t v : ring) {
            const Vec3d nv = vertex_normal(v);
            if (!fixed[v] && te_uses[v] == 0 && smooth_at(v, nv)) {
                free.emplace_back(v, nv);
            }
        }
        std::vector<Vec3d> before(ring.size());
        for (std::size_t i = 0; i < ring.size(); ++i) {
            before[i] = pos[ring[i]];
        }
        for (const auto& [u, x] : targets) {
            pos[u] = x;
        }
        for (int sweep = 0; sweep < 8; ++sweep) {
            for (const auto& [v, nrm] : free) {
                Vec3d sum{};
                double count = 0;
                for (std::uint32_t f : inc.of(v)) {
                    for (std::uint32_t w : mesh.faces[f]) {
                        if (w != v) {
                            sum = sum + pos[w];
                            count += 1;
                        }
                    }
                }
                const Vec3d step = sum / count - pos[v];
                pos[v] = pos[v] + (step - nrm * dot(step, nrm)) * 0.5;
            }
        }
        for (const auto& [f, a0] : before_face) {
            const Vec3d a1 = area_vector(f);
            if (!(norm(a1) > 0.2 * norm(a0) && dot(normalized(a0), normalized(a1)) > cos_smooth)) {
                spoiled.push_back(f);
            }
        }
        for (std::size_t i = 0; !spoiled.empty() && i < ring.size(); ++i) {
            pos[ring[i]] = before[i];
        }
        for (const auto& [f, a0] : before_face) {
            if (spoiled.empty()) {
                touched.insert(f);
            }
        }
        return spoiled;
    };

    for (std::size_t s = 0; s < strips; ++s) {
        for (int end = 0; end < 2; ++end) {
            // The strip runs from a (the edge's second vertex) to b (its first).
            const std::uint32_t J = g.wake.edges[s][end == 0 ? 1 : 0];
            if (te_uses[J] != 1) {
                continue;  // not the end of a run of trailing edges
            }
            const Vec3d pj = pos[J];
            // A tip has nothing behind it. By vertices, not centroids: a wall's first ring of
            // cells about a root can be thin enough that every centroid at J lies upstream of it.
            bool downstream = false;
            for (std::uint32_t f : inc.of(J)) {
                for (std::uint32_t w : mesh.faces[f]) {
                    downstream = downstream || (!te_face[f] && dot(pos[w] - pj, d) > 0);
                }
            }
            if (!downstream) {
                continue;
            }
            const Vec3d np = normalized(cross(g.wake.b[s] - g.wake.a[s], d));
            auto side = [&](std::uint32_t v) { return dot(pos[v] - pj, np); };

            // Where the plane cuts the surface downstream of J: the edges it crosses, in order.
            struct Crossing {
                std::uint32_t p, q;
            };
            auto progress = [&](const Crossing& c) {
                const double sp = side(c.p), sq = side(c.q);
                return dot(pos[c.p] + (pos[c.q] - pos[c.p]) * (sp / (sp - sq)) - pj, d);
            };
            auto crosses = [&](std::uint32_t p, std::uint32_t q) {
                return (side(p) >= 0) != (side(q) >= 0);
            };
            auto steep = [&](std::uint32_t f) {  // the plane cuts the face cleanly
                return std::abs(dot(unit_normal(f), np)) < kGrazing;
            };
            std::uint32_t face = kNone;
            Crossing first{};
            double best = 0;
            for (std::uint32_t f : inc.of(J)) {
                const auto& v = mesh.faces[f];
                const std::uint32_t k = v[0] == J ? 0 : v[1] == J ? 1 : 2;
                const Crossing c{v[(k + 1) % 3], v[(k + 2) % 3]};
                if (te_face[f] || !crosses(c.p, c.q) || !steep(f)) {
                    continue;
                }
                if (const double pr = progress(c); pr > best) {
                    best = pr, face = f, first = c;
                }
            }
            if (face == kNone) {
                continue;
            }
            std::vector<Crossing> path{first};
            std::unordered_set<std::uint32_t> visited{face};
            double top = best;
            std::size_t at_top = 0;
            while (path.size() < nf) {
                const Crossing c = path.back();
                std::uint32_t next = kNone;
                for (std::uint32_t k = 0; k < 3; ++k) {
                    const std::uint32_t p = mesh.faces[face][k], q = mesh.faces[face][(k + 1) % 3];
                    if ((p == c.p && q == c.q) || (p == c.q && q == c.p)) {
                        next = nb[face][k];
                    }
                }
                if (next == kNone || te_face[next] || visited.contains(next) || !steep(next)) {
                    break;
                }
                const auto& v = mesh.faces[next];
                const std::uint32_t r = v[0] != c.p && v[0] != c.q   ? v[0]
                                        : v[1] != c.p && v[1] != c.q ? v[1]
                                                                     : v[2];
                const Crossing e = crosses(c.p, r) ? Crossing{c.p, r} : Crossing{c.q, r};
                path.push_back(e);
                visited.insert(next);
                face = next;
                // Up to the aft-most point; past it the cut turns back upstream.
                const double pr = progress(e);
                if (pr > top + 1e-9 * g.length) {
                    top = pr, at_top = path.size() - 1;
                } else if (pr < top - 2 * g.body.size[next]) {
                    break;
                }
            }
            path.resize(at_top + 1);

            // The mesh edges along the cut: of each crossed edge, the end nearer the plane, unless
            // it lies on the wing itself (upstream of the trailing edge).
            auto wing = [&](std::uint32_t v) {
                if (dot(pos[v] - pj, d) <= 0) {
                    return true;
                }
                return std::ranges::any_of(inc.of(v), [&](std::uint32_t f) { return te_face[f]; });
            };
            std::vector<std::uint32_t> chain{J};
            for (const Crossing& c : path) {
                const bool p_ok = !wing(c.p), q_ok = !wing(c.q);
                const bool nearer_p = std::abs(side(c.p)) <= std::abs(side(c.q));
                const std::uint32_t u = p_ok && (nearer_p || !q_ok) ? c.p : q_ok ? c.q : chain.back();
                if (u == chain.back()) {
                    continue;
                }
                if (std::ranges::find(chain, u) != chain.end()) {
                    break;
                }
                chain.push_back(u);
            }
            // No shortcut skipped: a face with all three vertices on the cut would collapse.
            auto adjacent = [&](std::uint32_t a, std::uint32_t b) {
                for (std::uint32_t f : inc.of(a)) {
                    if (std::ranges::find(mesh.faces[f], b) != mesh.faces[f].end()) {
                        return true;
                    }
                }
                return false;
            };
            for (std::size_t q = 0; q + 2 < chain.size();) {
                if (adjacent(chain[q], chain[q + 2])) {
                    chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(q + 1));
                } else {
                    ++q;
                }
            }
            // Strips from the cut's edges would lie on a surface that runs with the flow, or meet
            // it again behind a facet that faces aft: the vertices move onto the plane along the
            // surface, within the tangent plane at smooth vertices, along the crease at a sharp
            // edge's, and the smooth vertices around them relax along the surface to keep the
            // faces' shapes. One that cannot move (a corner, a trailing edge's, another cut's)
            // stays where the surface faces aft (the strips leave it at once), else ends the cut.
            std::vector<std::pair<std::uint32_t, Vec3d>> targets;
            std::size_t keep = 1;
            for (; keep < chain.size(); ++keep) {
                const std::uint32_t u = chain[keep];
                const double su = side(u);
                if (std::abs(su) <= 1e-9 * g.length) {
                    continue;
                }
                const Vec3d nu = vertex_normal(u);
                const auto step =
                    te_uses[u] > 0 || fixed[u] ? std::nullopt : surface_step(u, nu, np);
                if (step) {
                    targets.emplace_back(u, pos[u] - *step * su);
                } else if (dot(nu, d) <= kAft) {
                    break;
                }
            }
            chain.resize(keep);
            for (std::uint32_t u : chain) {
                fixed[u] = true;
            }
            // Where a face would shrink or turn over (cells thin across the cut), the vertex
            // nearest to it stays, until the others can move: one bad face must not undo the join.
            for (auto spoiled = relax(targets); !spoiled.empty(); spoiled = relax(targets)) {
                for (std::uint32_t f : spoiled) {
                    const auto nearest = std::ranges::min_element(targets, {}, [&](const auto& t) {
                        return norm(pos[t.first] - g.body.centroid[f]);
                    });
                    if (nearest != targets.end()) {
                        targets.erase(nearest);
                    }
                }
            }
            std::vector<Vec3d> at(chain.size());
            for (std::size_t q = 0; q < chain.size(); ++q) {
                const std::uint32_t u = chain[q];
                at[q] = std::abs(side(u)) <= 1e-9 * g.length ? pos[u] : off(u);
            }

            // The wake's inner edge along the cut: strips of the same strength from its edges,
            // oriented so that their rays cancel in pairs (an edge along the flow adds nothing).
            const bool at_a = end == 0;
            for (std::size_t i = 0; i + 1 < chain.size(); ++i) {
                mark(chain[i], chain[i + 1]);
                carry(s, at_a, chain[i], at[i], chain[i + 1], at[i + 1]);
            }
            if (chain.size() > 1) {
                ends.push_back({s, at_a, chain.back(), norm(pos[chain.back()] - pj)});
            }
        }
    }
    // Cuts that end close together, next to their lengths (a wing's two roots meeting under or
    // behind the fuselage), are joined along the shortest path of mesh edges: their wakes' inner
    // edges then leave the body at one point rather than as a close pair of free vortices.
    for (std::size_t i = 0; i < ends.size(); ++i) {
        for (std::size_t j = i + 1; j < ends.size(); ++j) {
            const std::uint32_t vi = ends[i].vertex, vj = ends[j].vertex;
            const double gap = norm(pos[vi] - pos[vj]);
            if (vi == vj || gap > 0.25 * std::min(ends[i].length, ends[j].length)) {
                continue;
            }
            double reach = 1.5 * gap;
            for (std::uint32_t f : inc.of(vj)) {
                reach = std::max(reach, 1.5 * gap + 2 * g.body.size[f]);
            }
            // Dijkstra from vi, within the ball of radius `reach` about vj.
            std::unordered_map<std::uint32_t, std::pair<double, std::uint32_t>> best{{vi, {0, vi}}};
            std::vector<std::pair<double, std::uint32_t>> open{{0, vi}};
            while (!open.empty()) {
                std::ranges::pop_heap(open, std::greater<>());
                const auto [dist, v] = open.back();
                open.pop_back();
                if (v == vj) {
                    break;
                }
                if (dist > best[v].first) {
                    continue;
                }
                for (std::uint32_t f : inc.of(v)) {
                    for (std::uint32_t w : mesh.faces[f]) {
                        const double dw = dist + norm(pos[w] - pos[v]);
                        if (w == v || norm(pos[w] - pos[vj]) > reach) {
                            continue;
                        }
                        if (auto it = best.find(w); it == best.end() || dw < it->second.first) {
                            best[w] = {dw, v};
                            open.emplace_back(dw, w);
                            std::ranges::push_heap(open, std::greater<>());
                        }
                    }
                }
            }
            if (!best.contains(vj)) {
                continue;
            }
            for (std::uint32_t w = vj; w != vi;) {
                const std::uint32_t v = best[w].second;
                mark(v, w);
                carry(ends[i].strip, ends[i].at_a, v, off(v), w, off(w));
                w = v;
            }
            ends[i].vertex = vj;
        }
    }
    for (std::uint32_t f : touched) {
        const auto& v = mesh.faces[f];
        g.body.set(f, pos[v[0]], pos[v[1]], pos[v[2]]);
    }
}

// A Neumann row's scale (Geometry::sheet, Geometry::neumann).
Vec3d sheet_scale(const PanelSet& b, std::size_t f) {
    const auto v = [](const Vec3d& p) { return pf::make_v3(p.x, p.y, p.z); };
    const auto q = row_scale(v(b.v0[f]), v(b.v1[f]), v(b.v2[f]));
    return {q.x, q.y, q.z};
}

// Marks the panels of open pieces as thin sheets: pieces of faces joined across edges two faces
// share, with an edge only one face uses. Each sheet panel's row is scaled so that its diagonal,
// the normal velocity its own vortex ring induces at its centroid, is -2 pi.
void find_sheets(const TriMesh& mesh, const Neighbours& nb,
                 const std::vector<std::array<bool, 3>>& open, Geometry& g) {
    const std::size_t n = mesh.num_faces();
    std::vector<std::uint32_t> piece(n, kNone), stack;
    std::vector<bool> piece_open;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> edges;  // a piece's open edges, a -> b
    for (std::uint32_t f0 = 0; f0 < n; ++f0) {
        if (piece[f0] != kNone) {
            continue;
        }
        const auto id = static_cast<std::uint32_t>(piece_open.size());
        double area = 0;
        edges.clear();
        piece[f0] = id;
        stack.push_back(f0);
        while (!stack.empty()) {
            const std::uint32_t f = stack.back();
            stack.pop_back();
            area += norm(g.body.area[f]);
            for (std::uint32_t k = 0; k < 3; ++k) {
                if (open[f][k]) {
                    edges.emplace_back(mesh.faces[f][k], mesh.faces[f][(k + 1) % 3]);
                }
                const std::uint32_t o = nb[f][k];
                if (o != kNone && piece[o] == kNone) {
                    piece[o] = id;
                    stack.push_back(o);
                }
            }
        }
        // The open edges' loops and their vector areas, 1/2 sum a x b (relative to a point of the
        // piece, for precision; a chain that does not close is taken as it is).
        double opening = 0;
        if (!edges.empty()) {
            const Vec3d o = mesh.vertices[edges[0].first];
            std::unordered_multimap<std::uint32_t, std::size_t> from;
            for (std::size_t e = 0; e < edges.size(); ++e) {
                from.emplace(edges[e].first, e);
            }
            std::vector<bool> used(edges.size(), false);
            for (std::size_t e0 = 0; e0 < edges.size(); ++e0) {
                Vec3d loop{};
                for (std::size_t e = e0; !used[e];) {
                    used[e] = true;
                    const auto [a, b] = edges[e];
                    loop = loop + cross(mesh.vertices[a] - o, mesh.vertices[b] - o) * 0.5;
                    auto [lo, hi] = from.equal_range(b);
                    while (lo != hi && used[lo->second]) {
                        ++lo;
                    }
                    if (lo == hi) {
                        break;
                    }
                    e = lo->second;
                }
                opening += norm(loop);
            }
        }
        const bool sheet = !edges.empty() && opening >= kSheetOpening * area;
        if (!sheet) {
            g.hole_edges += edges.size();
        }
        piece_open.push_back(sheet);
    }
    if (std::ranges::none_of(piece_open, [](bool b) { return b; })) {
        return;
    }
    g.sheet.assign(n, Vec3d{});
    for (std::size_t f = 0; f < n; ++f) {
        if (piece_open[piece[f]]) {
            g.sheet[f] = sheet_scale(g.body, f);
            ++g.sheet_panels;
        }
    }
}

// A thin sheet sheds a wake from the edges the flow leaves it across: those whose outward direction
// in the sheet's plane is within 80 degrees of the wake's (a swept trailing edge's is its sweep; a
// circular wing's, the whole rear half but its ends). Its side edges (a wing's tips) run with the
// flow, and its leading edges face upstream.
void shed_sheet_wakes(const TriMesh& mesh, const std::vector<Vec3d>& pos,
                      const std::vector<std::array<bool, 3>>& open, Geometry& g,
                      std::vector<std::array<bool, 3>>& sheds) {
    const Vec3d d = g.wake.direction;
    for (std::uint32_t f = 0; f < mesh.num_faces(); ++f) {
        if (!g.is_sheet(f)) {
            continue;
        }
        for (std::uint32_t k = 0; k < 3; ++k) {
            if (!open[f][k]) {
                continue;
            }
            ++g.sharp_edges;  // a sheet's edge is as sharp as an edge can be
            const std::uint32_t ia = mesh.faces[f][k], ib = mesh.faces[f][(k + 1) % 3];
            const Vec3d out = cross(normalized(pos[ib] - pos[ia]), g.body.normal[f]);
            if (dot(out, d) <= std::sin(10 * std::numbers::pi / 180)) {
                continue;
            }
            // The face walks a -> b; the wake continues its surface, so it walks b -> a.
            g.wake.a.push_back(pos[ib]);
            g.wake.b.push_back(pos[ia]);
            g.wake.ends.push_back({ib, ia});
            g.wake.upper.push_back(f);
            g.wake.lower.push_back(kNone);
            g.wake.edges.push_back({ia, ib});
            sheds[f][k] = true;
        }
    }
}

// Geometry::neumann: the sheets' rows, and closed bodies' panels within kTrailingLayers vertex
// steps of a trailing edge that lie along its surfaces. Each vertex reached carries the direction
// across the edge (the difference of its two faces' normals), and a face takes a Neumann row only
// if its normal is within 60 degrees of it: a wing tip's cap or a fuselage beside a wing root keeps
// its Dirichlet row, as the body is not thin across it, and the trailing vortex that leaves the
// edge's end beside it would otherwise drive the velocity at its collocation points (Cp -73 on a
// tip cap's last panel).
void mark_neumann_rows(const TriMesh& mesh, const Neighbours& nb, Geometry& g) {
    const std::size_t n = mesh.num_faces();
    const Wake& w = g.wake;
    std::vector<char> row(n, 0);
    std::vector<Vec3d> across(mesh.vertices.size());  // zero where no trailing edge is near
    for (std::size_t e = 0; e < w.edges.size(); ++e) {
        if (w.lower[e] != kNoPanel) {
            const Vec3d m = normalized(g.body.normal[w.upper[e]] - g.body.normal[w.lower[e]]);
            across[w.edges[e][0]] = across[w.edges[e][1]] = m;
        }
    }
    std::vector<Vec3d> along(n);  // the direction across the edge a marked face lies along
    for (int layer = 0; layer < kTrailingLayers && !w.edges.empty(); ++layer) {
        for (std::size_t f = 0; f < n; ++f) {
            for (const std::uint32_t k : mesh.faces[f]) {
                if (!row[f] && std::abs(dot(g.body.normal[f], across[k])) > 0.5) {
                    row[f] = 1;
                    along[f] = across[k];
                }
            }
        }
        for (std::size_t f = 0; f < n; ++f) {
            for (const std::uint32_t k : mesh.faces[f]) {
                if (row[f] && dot(across[k], across[k]) == 0) {
                    across[k] = along[f];
                }
            }
        }
    }
    g.neumann.assign(n, Vec3d{});
    g.neumann_rows = 0;
    for (std::size_t f = 0; f < n; ++f) {
        if (g.is_sheet(f)) {
            g.neumann[f] = g.sheet[f];
        } else if (row[f]) {
            g.neumann[f] = sheet_scale(g.body, f);
        } else {
            continue;
        }
        ++g.neumann_rows;
    }
    if (g.neumann_rows == 0) {
        g.neumann.clear();
    }
    const auto edge = [&](std::size_t f, std::size_t k) {
        const std::array<Vec3d, 3> v{g.body.v0[f], g.body.v1[f], g.body.v2[f]};
        return norm(v[(k + 1) % 3] - v[k]);
    };
    const auto longest = [&](std::size_t f) {
        return std::max({edge(f, 0), edge(f, 1), edge(f, 2)});
    };
    for (std::uint32_t f = 0; f < n; ++f) {
        if (g.is_sheet(f) || !row[f]) {
            continue;
        }
        Geometry::TrailingRow t{f, 0, {kNoPanel, kNoPanel, kNoPanel}};
        for (std::size_t k = 0; k < 3; ++k) {
            const std::uint32_t o = nb[f][k];
            if (o != kNone && kShortEdge * edge(f, k) >= std::max(longest(f), longest(o))) {
                ++t.edges;
                t.beside[k] = row[o] && !g.is_sheet(o) ? o : kNoPanel;
            }
        }
        t.edges = std::max(t.edges, 1u);
        g.trailing.push_back(t);
    }
}

// The sheets' Green-Gauss gradients (Geometry::sheet_grad_*); sheds marks trailing edges.
void sheet_gradients(const TriMesh& mesh, const Neighbours& nb,
                     const std::vector<std::array<bool, 3>>& sheds, Geometry& g) {
    const PanelSet& b = g.body;
    const std::size_t n = mesh.num_faces();
    g.sheet_grad_offset.assign(n + 1, 0);
    for (std::uint32_t f = 0; f < n; ++f) {
        if (g.is_sheet(f)) {
            const double inv_a = 1 / norm(b.area[f]);
            const Vec3d v[3] = {b.v0[f], b.v1[f], b.v2[f]};
            Vec3d own{};
            std::uint8_t own_halves = 0;
            for (std::uint32_t k = 0; k < 3; ++k) {
                const Vec3d out = cross(v[(k + 1) % 3] - v[k], b.normal[f]) * inv_a;  // nu l / A
                if (const std::uint32_t o = nb[f][k]; o != kNone) {
                    own += out * 0.5;
                    own_halves += static_cast<std::uint8_t>(1u << (2 * k));
                    g.sheet_grad_index.push_back(o);
                    g.sheet_grad_weight.push_back(out * 0.5);
                    g.sheet_grad_halves.push_back(static_cast<std::uint8_t>(1u << (2 * k)));
                } else if (sheds[f][k]) {
                    own += out;
                    own_halves += static_cast<std::uint8_t>(2u << (2 * k));
                }
            }
            g.sheet_grad_index.push_back(f);
            g.sheet_grad_weight.push_back(own);
            g.sheet_grad_halves.push_back(own_halves);
        }
        g.sheet_grad_offset[f + 1] = static_cast<std::uint32_t>(g.sheet_grad_index.size());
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
    std::vector<Vec3d> pos(mesh.vertices.size());
    for (std::size_t i = 0; i < pos.size(); ++i) {
        pos[i] = mesh.vertices[i] - g.origin;
    }
    g.body.resize(mesh.num_faces());
    parallel_for(mesh.num_faces(), [&](std::size_t i) {
        const auto& f = mesh.faces[i];
        g.body.set(i, pos[f[0]], pos[f[1]], pos[f[2]]);
    });

    std::vector<std::array<bool, 3>> open;
    const Neighbours nb = face_neighbours(mesh, &open);
    // Edges that stencils must not cross: trailing edges and sharp feature edges.
    Barriers barrier(mesh.num_faces(), {false, false, false});
    const double cos_feature = std::cos(feature_angle_deg * std::numbers::pi / 180);
    std::vector<std::array<bool, 3>> sheds(mesh.num_faces(), {false, false, false});
    if (options.sheets) {
        find_sheets(mesh, nb, open, g);
    } else {
        for (const auto& f : open) {
            g.hole_edges += static_cast<std::size_t>(std::ranges::count(f, true));
        }
    }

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
                const Vec3d a = pos[ia], b = pos[ib];
                const Vec3d mid = (a + b) * 0.5;
                if (dot(n1, g.body.centroid[f2] - mid) > 0) {
                    continue;  // concave
                }
                ++g.sharp_edges;
                const Vec3d t = normalized(b - a);
                if (std::abs(dot(t, d)) > 0.95) {
                    continue;  // edge runs with the flow: a chine, not a trailing edge
                }
                // Both faces must lie upstream of the edge, measured across it: a swept edge's
                // long panels reach downstream of its midpoint along the flow.
                const Vec3d across = d - t * dot(d, t);
                if (dot(g.body.centroid[f1] - mid, across) >= 0 ||
                    dot(g.body.centroid[f2] - mid, across) >= 0) {
                    continue;
                }
                // f1 walks a -> b; the wake continues f1's surface, so it walks b -> a.
                g.wake.a.push_back(b);
                g.wake.b.push_back(a);
                g.wake.ends.push_back({ib, ia});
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
        if (g.sheet_panels > 0) {
            shed_sheet_wakes(mesh, pos, open, g, sheds);
        }
        if (options.attach) {
            attach_wakes(mesh, pos, nb, g, barrier);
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
        std::vector<double> xyw;
        chunk_index[c].reserve(10 * kChunk);  // some 9 neighbours a face
        chunk_weight[c].reserve(10 * kChunk);
        for (std::size_t p = c * kChunk, pe = std::min(n, p + kChunk); p < pe; ++p) {
            const std::size_t before = chunk_index[c].size();
            stencil(g, nb, barrier, static_cast<std::uint32_t>(p), ring, xyw, chunk_index[c],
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
    if (g.sheet_panels > 0) {
        sheet_gradients(mesh, nb, sheds, g);
    }
    mark_neumann_rows(mesh, nb, g);
    return g;
}

Geometry stretched(const Geometry& g, const Vec3d& axis, double factor) {
    const auto s = [&](const Vec3d& p) { return p + axis * ((factor - 1) * dot(p, axis)); };
    Geometry t;
    t.origin = g.origin;
    t.copies = g.copies;
    t.length = g.length;
    t.sharp_edges = g.sharp_edges;
    t.sheet_panels = g.sheet_panels;
    t.neumann_rows = g.neumann_rows;
    t.trailing = g.trailing;
    t.hole_edges = g.hole_edges;
    t.body.resize(g.body.count());
    t.sheet.resize(g.sheet.size());
    t.neumann.resize(g.neumann.size());
    parallel_for(g.body.count(), [&](std::size_t i) {
        t.body.set(i, s(g.body.v0[i]), s(g.body.v1[i]), s(g.body.v2[i]));
        if (g.is_sheet(i)) {
            t.sheet[i] = sheet_scale(t.body, i);
        }
        if (g.is_neumann(i)) {
            t.neumann[i] = sheet_scale(t.body, i);
        }
    });
    t.wake = g.wake;
    for (std::size_t i = 0; i < t.wake.count(); ++i) {
        t.wake.a[i] = s(t.wake.a[i]);
        t.wake.b[i] = s(t.wake.b[i]);
    }
    return t;
}

}  // namespace potflow::detail
