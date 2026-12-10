#include "backends/treecode.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <utility>

#include "core/parallel.hpp"
#include "kernels/dual.hpp"

namespace potflow::detail {
namespace {

// The moment shift m'_k += sum_{l <= k} C(k, l) delta^(k - l) m_l as a list of its nonzero terms
// (k, l), with exponents k - l and the binomial factor.
struct ShiftTerm {
    std::uint8_t k, l;
    std::array<std::uint8_t, 3> e;
    double binomial;
};

constexpr std::size_t count_shift_terms() {
    std::size_t n = 0;
    for (const auto& k : kTerms.k) {
        n += static_cast<std::size_t>((k[0] + 1) * (k[1] + 1) * (k[2] + 1));
    }
    return n;
}

constexpr auto make_shift_terms() {
    std::array<ShiftTerm, count_shift_terms()> out{};
    auto binomial = [](int n, int r) {
        double b = 1;
        for (int i = 1; i <= r; ++i) {
            b = b * (n - r + i) / i;
        }
        return b;
    };
    std::size_t n = 0;
    for (std::size_t i = 0; i < kTreeTerms; ++i) {
        for (std::size_t l = 0; l < kTreeTerms; ++l) {
            const auto& ki = kTerms.k[i];
            const auto& kl = kTerms.k[l];
            if (kl[0] > ki[0] || kl[1] > ki[1] || kl[2] > ki[2]) {
                continue;
            }
            ShiftTerm& st = out[n++];
            st.k = static_cast<std::uint8_t>(i);
            st.l = static_cast<std::uint8_t>(l);
            st.binomial = 1;
            for (std::size_t a = 0; a < 3; ++a) {
                st.e[a] = static_cast<std::uint8_t>(ki[a] - kl[a]);
                st.binomial *= binomial(ki[a], kl[a]);
            }
        }
    }
    return out;
}

constexpr auto kShiftTerms = make_shift_terms();

// Adds a child's moments mc (k vectors), shifted by delta (its centre relative to the parent's),
// into the parent's ma.
void shift_moments(const Vec3d& delta, const double* mc, double* ma, std::size_t k) {
    double pw[3][kTreeOrder + 1];
    for (std::size_t a = 0; a < 3; ++a) {
        const double x = a == 0 ? delta.x : (a == 1 ? delta.y : delta.z);
        pw[a][0] = 1;
        for (int e = 1; e <= kTreeOrder; ++e) {
            pw[a][e] = pw[a][e - 1] * x;
        }
    }
    for (const ShiftTerm& st : kShiftTerms) {
        const double w = st.binomial * pw[0][st.e[0]] * pw[1][st.e[1]] * pw[2][st.e[2]];
        for (std::size_t c = 0; c < k; ++c) {
            ma[c * kTreeTerms + st.k] += w * mc[c * kTreeTerms + st.l];
        }
    }
}

// A group's interaction lists. Its points [begin, end) lie in a few leaves of their tree (cuts:
// where leaves begin), which lie far apart where the group straddles subtrees: a cluster is far
// from the group, and acts by expansion, if it is far from the ball about all its points or from
// each of the balls about each leaf's; leaves that are not go to near, as ranges of panels. Far:
// the cluster's radius at most th times the distance from its centre to the ball's nearest point.
// Strip clusters likewise, with th kStripTheta and the distance from the ray from their centre.
struct GroupLists {
    std::vector<std::uint32_t> far, near, strip_far, strip_near;
};

void group_lists(const PanelData& d, const TreeCode& t, const float* x, const float* y,
                 const float* z, std::size_t begin, std::size_t end,
                 const std::vector<std::uint32_t>& cuts, double th, GroupLists& out) {
    struct Ball {
        Vec3d c;
        double r;
    };
    const auto ball = [&](std::size_t s0, std::size_t s1) {
        Vec3d l{1e300, 1e300, 1e300}, h{-1e300, -1e300, -1e300};
        for (std::size_t s = s0; s < s1; ++s) {
            const Vec3d p{x[s], y[s], z[s]};
            l = {std::min(l.x, p.x), std::min(l.y, p.y), std::min(l.z, p.z)};
            h = {std::max(h.x, p.x), std::max(h.y, p.y), std::max(h.z, p.z)};
        }
        Ball b{(l + h) * 0.5, 0.0};
        for (std::size_t s = s0; s < s1; ++s) {
            b.r = std::max(b.r, norm(Vec3d{x[s], y[s], z[s]} - b.c));
        }
        return b;
    };
    const Ball all = ball(begin, end);
    Ball part[kTreeGroup];
    std::size_t parts = 0;
    auto cut = std::upper_bound(cuts.begin(), cuts.end(), begin);
    for (std::size_t s = begin; s < end; ++cut) {
        const std::size_t e = cut == cuts.end() ? end : std::min<std::size_t>(*cut, end);
        part[parts++] = ball(s, e);
        s = e;
    }
    // Walks a tree: far(a, ball) for its clusters, near ranges (begin, end) at its leaves.
    const auto walk = [&](const std::vector<std::int32_t>& left,
                          const std::vector<std::int32_t>& right, auto&& is_far, auto&& range,
                          std::vector<std::uint32_t>& far, std::vector<std::uint32_t>& near) {
        std::int32_t stack[128];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const auto a = static_cast<std::size_t>(stack[--top]);
            if (is_far(a, all) ||
                (parts > 1 && std::all_of(part, part + parts,
                                          [&](const Ball& b) { return is_far(a, b); }))) {
                far.push_back(static_cast<std::uint32_t>(a));
            } else if (left[a] < 0) {
                const auto [b0, b1] = range(a);
                if (!near.empty() && near.back() == b0) {
                    near.back() = b1;  // continues the previous range
                } else {
                    near.push_back(b0);
                    near.push_back(b1);
                }
            } else {
                stack[top++] = right[a];  // left first: ranges in order, adjacent ones merge
                stack[top++] = left[a];
            }
        }
    };
    // Far tests squared, without a square root: r <= th (|v| - b.r) as (r / th + b.r)^2 <= |v|^2.
    const double inv = 1 / th, inv_strip = 1 / (th * kStripTheta);
    walk(
        t.left, t.right,
        [&](std::size_t a, const Ball& b) {
            const Vec3d v = Vec3d{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]} - b.c;
            const double reach = t.radius[a] * inv + b.r;
            return reach * reach <= dot(v, v);
        },
        [&](std::size_t a) { return std::pair{d.tree[a].begin, d.tree[a].end}; }, out.far,
        out.near);
    if (t.strip_nodes == 0) {
        return;
    }
    const Vec3d e{t.frame[6], t.frame[7], t.frame[8]};
    walk(
        t.strip_left, t.strip_right,
        [&](std::size_t a, const Ball& b) {
            const Vec3d v = b.c - Vec3d{t.strip_center[4 * a], t.strip_center[4 * a + 1],
                                        t.strip_center[4 * a + 2]};
            const double u = dot(v, e);
            const Vec3d w = u > 0 ? v - e * u : v;
            const double reach = t.strip_radius[a] * inv_strip + b.r;
            return reach * reach <= dot(w, w);
        },
        [&](std::size_t a) { return std::pair{t.strip_range[2 * a], t.strip_range[2 * a + 1]}; },
        out.strip_far, out.strip_near);
}

// Concatenates groups' lists into l's offset arrays.
template <class L>
void join_lists(const std::vector<GroupLists>& groups, L& l) {
    const auto join = [&](auto member, std::vector<std::uint32_t>& offset,
                          std::vector<std::uint32_t>& list) {
        offset.assign(1, 0);
        for (const GroupLists& g : groups) {
            list.insert(list.end(), (g.*member).begin(), (g.*member).end());
            offset.push_back(static_cast<std::uint32_t>(list.size()));
        }
    };
    join(&GroupLists::far, l.far_offset, l.far);
    join(&GroupLists::near, l.near_offset, l.near);
    join(&GroupLists::strip_far, l.strip_far_offset, l.strip_far);
    join(&GroupLists::strip_near, l.strip_near_offset, l.strip_near);
}

// The strip clusters of d's strip tree, as TreeCode's.
void strip_clusters(const PanelData& d, TreeCode& t) {
    const std::vector<KdTree::Node>& st = d.strip_tree;
    t.strip_nodes = st.size();
    if (t.strip_nodes == 0) {
        return;
    }
    Vec3d e{d.dir[0], d.dir[1], d.dir[2]};
    e = e * (1 / norm(e));
    Vec3d u1 = cross(std::abs(e.x) < 0.9 ? Vec3d{1, 0, 0} : Vec3d{0, 1, 0}, e);
    u1 = u1 * (1 / norm(u1));
    const Vec3d rows[3] = {u1, cross(e, u1), e};
    Vec3d f[3];  // the rows as rounded, as the GPUs see them
    for (std::size_t r = 0; r < 3; ++r) {
        t.frame[3 * r] = static_cast<float>(rows[r].x);
        t.frame[3 * r + 1] = static_cast<float>(rows[r].y);
        t.frame[3 * r + 2] = static_cast<float>(rows[r].z);
        f[r] = {t.frame[3 * r], t.frame[3 * r + 1], t.frame[3 * r + 2]};
    }
    const auto rot = [&](const Vec3d& v) {
        return pf::make_v3(dot(f[0], v), dot(f[1], v), dot(f[2], v));
    };
    const auto ends = [&](std::size_t j) {
        const StripRecord& s = d.strips[j];
        const Vec3d a{s.a[0] + double(s.a_lo[0]), s.a[1] + double(s.a_lo[1]),
                      s.a[2] + double(s.a_lo[2])};
        const Vec3d l{s.l[0] + double(s.l_lo[0]), s.l[1] + double(s.l_lo[1]),
                      s.l[2] + double(s.l_lo[2])};
        return std::pair{a, l};
    };
    const std::size_t n = t.strip_nodes;
    t.strip_center.resize(4 * n);
    t.strip_radius.resize(n);
    t.strip_left.resize(n);
    t.strip_right.resize(n);
    t.strip_range.resize(2 * n);
    t.strip_table_offset.resize(n);
    std::size_t rows_total = 0;
    for (std::size_t a = 0; a < n; ++a) {
        t.strip_left[a] = st[a].left;
        t.strip_right[a] = st[a].right;
        t.strip_range[2 * a] = st[a].begin;
        t.strip_range[2 * a + 1] = st[a].end;
        t.strip_table_offset[a] = static_cast<std::uint32_t>(rows_total);
        rows_total += st[a].end - st[a].begin;
    }
    t.strip_table.resize(rows_total * kTreeTerms);
    t.strip_extreme.resize(6 * n);
    parallel_for(n, [&](std::size_t a) {
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        std::uint32_t* ex = &t.strip_extreme[6 * a];
        for (std::uint32_t j = st[a].begin; j < st[a].end; ++j) {
            const auto [p, l] = ends(j);
            const Vec3d b = p + l;
            const double xs[2][3] = {{p.x, p.y, p.z}, {b.x, b.y, b.z}};
            for (std::uint32_t end = 0; end < 2; ++end) {
                for (int c = 0; c < 3; ++c) {
                    if (xs[end][c] < lo[c]) {
                        lo[c] = xs[end][c], ex[2 * c] = 2 * j + end;
                    }
                    if (xs[end][c] > hi[c]) {
                        hi[c] = xs[end][c], ex[2 * c + 1] = 2 * j + end;
                    }
                }
            }
        }
        const Vec3d mid = (Vec3d{lo[0], lo[1], lo[2]} + Vec3d{hi[0], hi[1], hi[2]}) * 0.5;
        float* ca = &t.strip_center[4 * a];
        ca[0] = static_cast<float>(mid.x), ca[1] = static_cast<float>(mid.y);
        ca[2] = static_cast<float>(mid.z);
        const Vec3d c{ca[0], ca[1], ca[2]};
        double r = 0;
        float* row = &t.strip_table[std::size_t{t.strip_table_offset[a]} * kTreeTerms];
        for (std::uint32_t j = st[a].begin; j < st[a].end; ++j, row += kTreeTerms) {
            const auto [p, l] = ends(j);
            r = std::max({r, norm(p - c), norm(p + l - c)});
            const pf::Moments<double> m = pf::strip_moments(rot(p - c), rot(l));
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                row[i] = static_cast<float>(m.m[i]);
            }
        }
        t.strip_radius[a] = r;
        ca[3] = static_cast<float>(r);
    });
}

}  // namespace

TreeCode make_treecode(const PanelData& d, double theta, unsigned parts) {
    TreeCode t;
    const auto& tree = d.tree;
    t.nodes = tree.size();
    t.theta = theta;
    t.center.resize(4 * t.nodes);
    t.left.resize(t.nodes);
    t.right.resize(t.nodes);
    // Centre (bounding box of the panels' vertices) and radius, from the leaves up: children follow
    // their parent in the node array.
    std::vector<Vec3d> lo(t.nodes), hi(t.nodes);
    std::vector<double>& radius = t.radius;
    radius.resize(t.nodes);
    t.extreme.resize(6 * t.nodes);
    for (std::size_t a = t.nodes; a-- > 0;) {
        const KdTree::Node& nd = tree[a];
        t.left[a] = nd.left;
        t.right[a] = nd.right;
        Vec3d l{1e300, 1e300, 1e300}, h{-1e300, -1e300, -1e300};
        std::uint32_t* ex = &t.extreme[6 * a];
        // Point x (vertex id) extends the box: the first to reach a side keeps it.
        const auto extend = [&](const Vec3d& xl, const Vec3d& xh, const std::uint32_t* il,
                                const std::uint32_t* ih) {
            const double xs[2][3] = {{xl.x, xl.y, xl.z}, {xh.x, xh.y, xh.z}};
            double* ls[3] = {&l.x, &l.y, &l.z};
            double* hs[3] = {&h.x, &h.y, &h.z};
            for (int c = 0; c < 3; ++c) {
                if (xs[0][c] < *ls[c]) {
                    *ls[c] = xs[0][c], ex[2 * c] = il[c];
                }
                if (xs[1][c] > *hs[c]) {
                    *hs[c] = xs[1][c], ex[2 * c + 1] = ih[c];
                }
            }
        };
        if (nd.left < 0) {
            for (std::uint32_t j = nd.begin; j < nd.end; ++j) {
                Vec3d v[3];
                vertices(d.panels[j], v);
                for (std::uint32_t k = 0; k < 3; ++k) {
                    const std::uint32_t id[3] = {3 * j + k, 3 * j + k, 3 * j + k};
                    extend(v[k], v[k], id, id);
                }
            }
        } else {
            for (const std::int32_t c : {nd.left, nd.right}) {
                const auto cc = static_cast<std::size_t>(c);
                const std::uint32_t* e = &t.extreme[6 * cc];
                const std::uint32_t il[3] = {e[0], e[2], e[4]}, ih[3] = {e[1], e[3], e[5]};
                extend(lo[cc], hi[cc], il, ih);
            }
        }
        lo[a] = l;
        hi[a] = h;
        const Vec3d c = (l + h) * 0.5;
        double r = 0;
        if (nd.left < 0) {
            for (std::uint32_t j = nd.begin; j < nd.end; ++j) {
                Vec3d v[3];
                vertices(d.panels[j], v);
                for (const Vec3d& x : v) {
                    r = std::max(r, norm(x - c));
                }
            }
        } else {
            for (const std::int32_t ch : {nd.left, nd.right}) {
                const auto cc = static_cast<std::size_t>(ch);
                const Vec3d cch{t.center[4 * cc], t.center[4 * cc + 1], t.center[4 * cc + 2]};
                r = std::max(r, norm(cch - c) + radius[cc]);
            }
        }
        radius[a] = r;
        t.center[4 * a] = static_cast<float>(c.x);
        t.center[4 * a + 1] = static_cast<float>(c.y);
        t.center[4 * a + 2] = static_cast<float>(c.z);
        t.center[4 * a + 3] = static_cast<float>(r);
    }

    // Each panel's integrals of h^k about its leaf's centre (pf::panel_integrals).
    static_assert(kTreeOrder <= 5, "the panel integrals are exact up to degree 5");
    t.basis.resize((parts & kTreeBasis) != 0 ? d.n * kTreeTerms : 0);
    parallel_for(t.basis.empty() ? 0 : t.nodes, [&](std::size_t a) {
        if (t.left[a] >= 0) {
            return;
        }
        const Vec3d c{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
        auto v3 = [](const Vec3d& v) { return pf::make_v3(v.x, v.y, v.z); };
        for (std::uint32_t j = tree[a].begin; j < tree[a].end; ++j) {
            Vec3d v[3];
            vertices(d.panels[j], v);
            const Vec3d g = (v[0] + v[1] + v[2]) / 3.0;
            const pf::Moments<double> m = pf::panel_integrals(
                v3(g - c), v3(v[0] - g), v3(v[1] - g), v3(v[2] - g), double(d.area[j]));
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                t.basis[j * kTreeTerms + i] = static_cast<float>(m.m[i]);
            }
        }
    });

    // Subtrees for the upward pass: split the root's level by level until there are enough to
    // keep every thread busy; the split nodes form the top, done last, children first.
    {
        std::vector<std::uint32_t> front{0};
        const std::size_t want = 8 * static_cast<std::size_t>(num_threads());
        while (front.size() < want) {
            std::vector<std::uint32_t> next;
            bool split = false;
            for (const std::uint32_t a : front) {
                if (t.left[a] >= 0) {
                    t.top.push_back(a);
                    next.push_back(static_cast<std::uint32_t>(t.left[a]));
                    next.push_back(static_cast<std::uint32_t>(t.right[a]));
                    split = true;
                } else {
                    next.push_back(a);
                }
            }
            front = std::move(next);
            if (!split) {
                break;
            }
        }
        t.subtrees = std::move(front);
        std::sort(t.top.begin(), t.top.end(), std::greater<>());  // children after parents
    }

    // Leaves, and the other nodes by depth, deepest first.
    {
        std::vector<int> depth(t.nodes, 0);
        int deepest = 0;
        for (std::size_t a = 0; a < t.nodes; ++a) {
            if (t.left[a] < 0) {
                t.leaves.push_back(static_cast<std::uint32_t>(a));
                t.leaf_range.push_back(tree[a].begin);
                t.leaf_range.push_back(tree[a].end);
                continue;
            }
            for (const std::int32_t ch : {t.left[a], t.right[a]}) {
                depth[static_cast<std::size_t>(ch)] = depth[a] + 1;
            }
            deepest = std::max(deepest, depth[a]);
        }
        std::vector<std::vector<std::uint32_t>> by_depth(static_cast<std::size_t>(deepest) + 1);
        for (std::size_t a = 0; a < t.nodes; ++a) {
            if (t.left[a] >= 0) {
                const auto lv = static_cast<std::size_t>(depth[a]);
                by_depth[lv].push_back(static_cast<std::uint32_t>(a));
            }
        }
        t.level_offset.assign(1, 0);
        for (auto lv = by_depth.rbegin(); lv != by_depth.rend(); ++lv) {
            t.level.insert(t.level.end(), lv->begin(), lv->end());
            t.level_offset.push_back(static_cast<std::uint32_t>(t.level.size()));
        }
    }

    strip_clusters(d, t);
    if ((parts & kTreeLists) == 0) {
        return t;
    }
    // Interaction lists, group by group.
    std::vector<std::uint32_t> cuts;  // where leaves begin
    for (const KdTree::Node& nd : tree) {
        if (nd.left < 0) {
            cuts.push_back(nd.begin);
        }
    }
    std::sort(cuts.begin(), cuts.end());
    const std::size_t groups = d.npad / kTreeGroup;
    std::vector<GroupLists> per(groups);
    parallel_for(groups, [&](std::size_t g) {
        // The group's targets solved: not mirror images (their sums are not read), and a group of
        // padding alone takes no lists.
        const std::size_t begin = g * kTreeGroup;
        const std::size_t end = std::min(begin + kTreeGroup, d.m == d.n ? d.npad : d.m);
        if (begin >= end) {
            return;
        }
        bool sheet = false;  // the group holds a thin sheet's target (kSheetTheta)
        for (std::size_t s = begin; !d.reach.empty() && s < end; ++s) {
            sheet = sheet || d.reach[s] > 1.0f;
        }
        group_lists(d, t, d.tx.data(), d.ty.data(), d.tz.data(), begin, end, cuts,
                    sheet ? theta * kSheetTheta : theta, per[g]);
    });
    join_lists(per, t);
    return t;
}

namespace {

// Panel j's unit moments about its leaf's centre: a source layer's int h^k dA, a doublet layer's
// sum_i n_i k_i int h^(k - e_i) dA, n the unit normal.
void panel_layer(const PanelData& d, const TreeCode& t, std::size_t j, bool doublet,
                 double* layer) {
    const float* bj = &t.basis[j * kTreeTerms];
    if (!doublet) {
        for (std::size_t i = 0; i < kTreeTerms; ++i) {
            layer[i] = bj[i];
        }
        return;
    }
    const PanelRecord& p = d.panels[j];
    const double inv = 1.0 / d.area[j];
    const double n[3] = {p.area[0] * inv, p.area[1] * inv, p.area[2] * inv};
    for (std::size_t i = 0; i < kTreeTerms; ++i) {
        double v = 0;
        for (std::size_t x = 0; x < 3; ++x) {
            const int lower = kTerms.minus1[i][x];
            if (lower < kTreeTerms) {
                v += n[x] * kTerms.k[i][x] * bj[lower];
            }
        }
        layer[i] = v;
    }
}

// Nodes from the root down, parents before children: those above the subtrees, then each subtree
// (in parallel) in pre-order. f(a) for each.
template <class F>
void top_down(const TreeCode& t, F&& f) {
    for (auto a = t.top.rbegin(); a != t.top.rend(); ++a) {
        f(*a);
    }
    parallel_for(t.subtrees.size(), [&](std::size_t q) {
        const std::size_t root = t.subtrees[q];
        std::size_t last = root;
        while (t.right[last] >= 0) {
            last = static_cast<std::size_t>(t.right[last]);
        }
        for (std::size_t a = root; a <= last; ++a) {
            f(a);
        }
    });
}

// The transpose of shift_moments: a child's cotangents lc gain those of its parent's, la.
void shift_transposed(const Vec3d& delta, const double* la, double* lc, std::size_t k) {
    double pw[3][kTreeOrder + 1];
    for (std::size_t a = 0; a < 3; ++a) {
        const double x = a == 0 ? delta.x : (a == 1 ? delta.y : delta.z);
        pw[a][0] = 1;
        for (int e = 1; e <= kTreeOrder; ++e) {
            pw[a][e] = pw[a][e - 1] * x;
        }
    }
    for (const ShiftTerm& st : kShiftTerms) {
        const double w = st.binomial * pw[0][st.e[0]] * pw[1][st.e[1]] * pw[2][st.e[2]];
        for (std::size_t c = 0; c < k; ++c) {
            lc[c * kTreeTerms + st.l] += w * la[c * kTreeTerms + st.k];
        }
    }
}

// For each group g's ranges (begin, end) in offset/list, every item from item[begin] to
// item[end - 1] is listed by g: per item, its groups (CSR).
void invert_ranges(const std::vector<std::uint32_t>& offset, const std::vector<std::uint32_t>& list,
                   std::size_t groups, const std::vector<std::uint32_t>& item, std::size_t items,
                   std::vector<std::uint32_t>& out_offset, std::vector<std::uint32_t>& out) {
    out_offset.assign(items + 1, 0);
    const auto each = [&](auto&& f) {
        for (std::size_t g = 0; g < groups; ++g) {
            for (std::uint32_t q = offset[g]; q < offset[g + 1]; q += 2) {
                const std::uint32_t last = item[list[q + 1] - 1];
                for (std::uint32_t a = item[list[q]]; a <= last; ++a) {
                    f(a, g);
                }
            }
        }
    };
    each([&](std::uint32_t a, std::size_t) { ++out_offset[a + 1]; });
    for (std::size_t a = 0; a < items; ++a) {
        out_offset[a + 1] += out_offset[a];
    }
    out.resize(out_offset.back());
    std::vector<std::uint32_t> at(out_offset.begin(), out_offset.end() - 1);
    each([&](std::uint32_t a, std::size_t g) { out[at[a]++] = static_cast<std::uint32_t>(g); });
}

// Likewise for lists of single items.
void invert_items(const std::vector<std::uint32_t>& offset, const std::vector<std::uint32_t>& list,
                  std::size_t groups, std::size_t items, std::vector<std::uint32_t>& out_offset,
                  std::vector<std::uint32_t>& out) {
    out_offset.assign(items + 1, 0);
    for (std::size_t q = 0; q < offset[groups]; ++q) {
        ++out_offset[list[q] + 1];
    }
    for (std::size_t a = 0; a < items; ++a) {
        out_offset[a + 1] += out_offset[a];
    }
    out.resize(out_offset.back());
    std::vector<std::uint32_t> at(out_offset.begin(), out_offset.end() - 1);
    for (std::size_t g = 0; g < groups; ++g) {
        for (std::uint32_t q = offset[g]; q < offset[g + 1]; ++q) {
            out[at[list[q]]++] = static_cast<std::uint32_t>(g);
        }
    }
}

}  // namespace

template <class Lists>
InverseLists invert_lists(const PanelData& d, const TreeCode& t, const Lists& l,
                          std::size_t groups) {
    InverseLists v;
    std::vector<std::uint32_t> leaf_of(d.n);
    for (std::uint32_t a = 0; a < t.nodes; ++a) {
        if (t.left[a] < 0) {
            v.leaf.push_back(a);
        }
    }
    std::ranges::sort(v.leaf, {}, [&](std::uint32_t a) { return d.tree[a].begin; });
    for (std::uint32_t q = 0; q < v.leaf.size(); ++q) {
        for (std::uint32_t j = d.tree[v.leaf[q]].begin; j < d.tree[v.leaf[q]].end; ++j) {
            leaf_of[j] = q;
        }
    }
    invert_ranges(l.near_offset, l.near, groups, leaf_of, v.leaf.size(), v.near_offset, v.near);
    invert_items(l.far_offset, l.far, groups, t.nodes, v.far_offset, v.far);
    if (t.strip_nodes > 0) {
        std::vector<std::uint32_t> strip(d.strips.size());
        for (std::uint32_t w = 0; w < strip.size(); ++w) {
            strip[w] = w;
        }
        invert_ranges(l.strip_near_offset, l.strip_near, groups, strip, strip.size(),
                      v.strip_near_offset, v.strip_near);
        invert_items(l.strip_far_offset, l.strip_far, groups, t.strip_nodes, v.strip_far_offset,
                     v.strip_far);
    }
    return v;
}
template InverseLists invert_lists(const PanelData&, const TreeCode&, const TreeCode&,
                                   std::size_t);
template InverseLists invert_lists(const PanelData&, const TreeCode&, const FieldLists&,
                                   std::size_t);

namespace {

// L (k vectors, per node) pushed down the tree by the moment shifts transposed, leaf(a) called
// for each leaf once its L is complete.
template <class Leaf>
void push_down(const TreeCode& t, double* L, std::size_t kk, Leaf&& leaf) {
    const auto at = [&](std::size_t c, std::size_t a) {
        return L + (c * t.nodes + a) * kTreeTerms;
    };
    auto centre = [&](std::size_t a) {
        return Vec3d{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
    };
    top_down(t, [&](std::size_t a) {
        if (t.left[a] < 0) {
            leaf(a);
            return;
        }
        for (const std::int32_t ch : {t.left[a], t.right[a]}) {
            const auto cc = static_cast<std::size_t>(ch);
            double la[6 * kTreeTerms], lc[6 * kTreeTerms];
            for (std::size_t c0 = 0; c0 < kk; c0 += 6) {
                const std::size_t c1 = std::min(kk, c0 + 6);
                for (std::size_t c = c0; c < c1; ++c) {
                    std::copy_n(at(c, a), kTreeTerms, la + (c - c0) * kTreeTerms);
                    std::fill_n(lc + (c - c0) * kTreeTerms, kTreeTerms, 0.0);
                }
                shift_transposed(centre(cc) - centre(a), la, lc, c1 - c0);
                for (std::size_t c = c0; c < c1; ++c) {
                    double* out = at(c, cc);
                    for (std::size_t i = 0; i < kTreeTerms; ++i) {
                        out[i] += lc[(c - c0) * kTreeTerms + i];
                    }
                }
            }
        }
    });
}

}  // namespace

void tree_moments_transposed(const PanelData& d, const TreeCode& t, double* L, int k,
                             double* doublet, double* source) {
    const auto kk = static_cast<std::size_t>(k);
    push_down(t, L, kk, [&](std::size_t a) {
        for (std::uint32_t j = d.tree[a].begin; j < d.tree[a].end; ++j) {
            for (double* z : {doublet, source}) {
                if (z == nullptr) {
                    continue;
                }
                double layer[kTreeTerms];
                panel_layer(d, t, j, z == doublet, layer);
                for (std::size_t c = 0; c < kk; ++c) {
                    const double* la = L + (c * t.nodes + a) * kTreeTerms;
                    double v = 0;
                    for (std::size_t i = 0; i < kTreeTerms; ++i) {
                        v += la[i] * layer[i];
                    }
                    z[c * d.n + j] += v;
                }
            }
        }
    });
}

void tree_moments_shape(const PanelData& d, const TreeCode& t, double* L, const float* mu,
                        const float* sigma, double* gv) {
    using D9 = pf::Dual<double, 9>;
    push_down(t, L, 1, [&](std::size_t a) {
        const double* la = L + a * kTreeTerms;
        const Vec3d c{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
        for (std::uint32_t j = d.tree[a].begin; j < d.tree[a].end; ++j) {
            if (mu[j] == 0 && sigma[j] == 0) {
                continue;
            }
            const PanelRecord& p = d.panels[j];
            const PanelLo& lo = d.lo[j];
            const Vec3d ref = Vec3d{p.c[0], p.c[1], p.c[2]} - c;
            pf::V3<D9> v[3];
            const float* o[3] = {p.o0, p.o1, p.o2};
            const float* ol[3] = {lo.o0, lo.o1, lo.o2};
            for (int k = 0; k < 3; ++k) {
                v[k] = pf::make_v3(D9::variable(ref.x + o[k][0] + double(ol[k][0]), 3 * k),
                                   D9::variable(ref.y + o[k][1] + double(ol[k][1]), 3 * k + 1),
                                   D9::variable(ref.z + o[k][2] + double(ol[k][2]), 3 * k + 2));
            }
            const pf::V3<D9> g = (v[0] + v[1] + v[2]) * D9(1.0 / 3.0);
            const pf::V3<D9> area = pf::cross(v[1] - v[0], v[2] - v[0]) * D9(0.5);
            const D9 size = pf::pf_sqrt(pf::dot(area, area));
            const pf::V3<D9> n = area * (D9(1.0) / size);
            const pf::Moments<D9> m = pf::panel_integrals(g, v[0] - g, v[1] - g, v[2] - g, size);
            const D9 nn[3] = {n.x, n.y, n.z};
            D9 f(0.0);
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                D9 dbl(0.0);
                for (std::size_t x = 0; x < 3; ++x) {
                    const int lower = kTerms.minus1[i][x];
                    if (lower < kTreeTerms) {
                        dbl = dbl + nn[x] * D9(double(kTerms.k[i][x])) * m.m[lower];
                    }
                }
                f = f + D9(la[i]) * (m.m[i] * D9(double(sigma[j])) - dbl * D9(double(mu[j])));
            }
            for (int q = 0; q < 9; ++q) {
                gv[9 * j + static_cast<std::size_t>(q)] += f.d[q];
            }
        }
    });
}

void strip_moments_transposed(const PanelData& d, const TreeCode& t, const double* L, int k,
                              double* zw) {
    const std::size_t ns = d.strips.size();
    for (std::size_t a = 0; a < t.strip_nodes; ++a) {
        const std::uint32_t b0 = t.strip_range[2 * a], b1 = t.strip_range[2 * a + 1];
        const float* rows = &t.strip_table[std::size_t{t.strip_table_offset[a]} * kTreeTerms];
        for (std::size_t c = 0; c < static_cast<std::size_t>(k); ++c) {
            const double* la = L + (c * t.strip_nodes + a) * kTreeTerms;
            for (std::uint32_t j = b0; j < b1; ++j) {
                const float* r = rows + std::size_t{j - b0} * kTreeTerms;
                double v = 0;
                for (std::size_t i = 0; i < kTreeTerms; ++i) {
                    v += la[i] * r[i];
                }
                zw[c * ns + j] += v;
            }
        }
    }
}

Vec3d strip_moments_shape(const PanelData& d, const TreeCode& t, const double* SL,
                          const float* sw, double* gs) {
    using D6 = pf::Dual<double, 6>;
    const auto lift = [](const Vec3d& x) { return pf::make_v3(D6(x.x), D6(x.y), D6(x.z)); };
    Vec3d f[3];
    for (std::size_t r = 0; r < 3; ++r) {
        f[r] = {t.frame[3 * r], t.frame[3 * r + 1], t.frame[3 * r + 2]};
    }
    const auto rot = [&](const pf::V3<D6>& v) {
        return pf::make_v3(pf::dot(lift(f[0]), v), pf::dot(lift(f[1]), v), pf::dot(lift(f[2]), v));
    };
    std::vector<Vec3d> torque(d.strips.size());
    parallel_for(d.strips.size(), [&](std::size_t j) {
        if (sw[j] == 0) {
            return;
        }
        const StripRecord& s = d.strips[j];
        const Vec3d a{s.a[0] + double(s.a_lo[0]), s.a[1] + double(s.a_lo[1]),
                      s.a[2] + double(s.a_lo[2])};
        const Vec3d b = a + Vec3d{s.l[0] + double(s.l_lo[0]), s.l[1] + double(s.l_lo[1]),
                                  s.l[2] + double(s.l_lo[2])};
        const pf::V3<D6> av = pf::make_v3(D6::variable(a.x, 0), D6::variable(a.y, 1),
                                          D6::variable(a.z, 2));
        const pf::V3<D6> bv = pf::make_v3(D6::variable(b.x, 3), D6::variable(b.y, 4),
                                          D6::variable(b.z, 5));
        D6 sum(0.0);
        // The clusters holding strip j.
        for (std::size_t c = 0; c < t.strip_nodes; ++c) {
            if (j < t.strip_range[2 * c] || j >= t.strip_range[2 * c + 1]) {
                continue;
            }
            const double* la = SL + c * kTreeTerms;
            if (std::all_of(la, la + kTreeTerms, [](double x) { return x == 0; })) {
                continue;  // in no target's far list
            }
            const Vec3d ctr{t.strip_center[4 * c], t.strip_center[4 * c + 1],
                            t.strip_center[4 * c + 2]};
            const pf::Moments<D6> m = pf::strip_moments(rot(av - lift(ctr)), rot(bv - av));
            D6 part(0.0);
            for (std::size_t i = 1; i < kTreeTerms; ++i) {
                part = part + D6(la[i]) * m.m[i];
            }
            const double w = -double(sw[j]);
            torque[j] += cross(a - ctr, Vec3d{part.d[0], part.d[1], part.d[2]} * w) +
                         cross(b - ctr, Vec3d{part.d[3], part.d[4], part.d[5]} * w);
            sum = sum + part;
        }
        for (int q = 0; q < 6; ++q) {
            gs[6 * j + static_cast<std::size_t>(q)] -= double(sw[j]) * sum.d[q];
        }
    });
    Vec3d total{};
    for (const Vec3d& x : torque) {
        total += x;
    }
    return total;
}

namespace {

// A centre's derivative from its cluster's T (kTreeTop, order p + 1) and moments m:
// sum_(|k| = p) (k_i + 1) m_k T_(k + e_i), per axis i.
std::array<double, 3> centre_derivative(const double* T, const float* m) {
    std::array<double, 3> g{};
    for (std::size_t i = kTreeTerms - (kTreeOrder + 1) * (kTreeOrder + 2) / 2; i < kTreeTerms;
         ++i) {
        for (std::size_t x = 0; x < 3; ++x) {
            g[x] += double(kTerms.k[i][x] + 1) * double(m[i]) *
                    T[static_cast<std::size_t>(kTerms.plus1[i][x] - kTreeTerms)];
        }
    }
    return g;
}

}  // namespace

void tree_centres_shape(const TreeCode& t, const double* T, const float* moments, double* gv) {
    for (std::size_t a = 0; a < t.nodes; ++a) {
        const std::array<double, 3> g =
            centre_derivative(T + a * kTreeTop, moments + a * kTreeTerms);
        for (std::size_t x = 0; x < 3; ++x) {
            for (std::size_t side = 0; side < 2; ++side) {
                gv[3 * std::size_t{t.extreme[6 * a + 2 * x + side]} + x] += 0.5 * g[x];
            }
        }
    }
}

void strip_centres_shape(const TreeCode& t, const double* ST, const float* moments, double* gs) {
    for (std::size_t a = 0; a < t.strip_nodes; ++a) {
        // In the strips' frame, and their terms are -SL . moments.
        const std::array<double, 3> gf =
            centre_derivative(ST + a * kTreeTop, moments + a * kTreeTerms);
        for (std::size_t x = 0; x < 3; ++x) {
            const double g =
                -(gf[0] * t.frame[x] + gf[1] * t.frame[3 + x] + gf[2] * t.frame[6 + x]);
            for (std::size_t side = 0; side < 2; ++side) {
                gs[3 * std::size_t{t.strip_extreme[6 * a + 2 * x + side]} + x] += 0.5 * g;
            }
        }
    }
}

void tree_moments(const PanelData& d, const TreeCode& t, const float* s, int k, bool doublet,
                  float* moments, std::vector<double>& work) {
    const auto kk = static_cast<std::size_t>(k);
    const std::size_t stride = kk * kTreeTerms;  // per node, while summing
    work.resize(t.nodes * stride);
    auto centre = [&](std::size_t a) {
        return Vec3d{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
    };
    auto leaf = [&](std::size_t a, double* ma) {
        std::fill(ma, ma + stride, 0.0);
        for (std::uint32_t j = d.tree[a].begin; j < d.tree[a].end; ++j) {
            double layer[kTreeTerms];
            panel_layer(d, t, j, doublet, layer);
            for (std::size_t c = 0; c < kk; ++c) {
                const double sj = s[c * d.n + j];
                double* mc = ma + c * kTreeTerms;
                for (std::size_t i = 0; i < kTreeTerms; ++i) {
                    mc[i] += sj * layer[i];
                }
            }
        }
    };
    // Node a's moments, its children's being done; then its floats, by vector.
    auto node = [&](std::size_t a) {
        double* ma = &work[a * stride];
        if (t.left[a] < 0) {
            leaf(a, ma);
        } else {
            std::fill(ma, ma + stride, 0.0);
            for (const std::int32_t ch : {t.left[a], t.right[a]}) {
                const auto cc = static_cast<std::size_t>(ch);
                shift_moments(centre(cc) - centre(a), &work[cc * stride], ma, kk);
            }
        }
        for (std::size_t c = 0; c < kk; ++c) {
            float* out = moments + (c * t.nodes + a) * kTreeTerms;
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                out[i] = static_cast<float>(ma[c * kTreeTerms + i]);
            }
        }
    };
    // A subtree's nodes are numbered in pre-order from its root to its rightmost leaf, children
    // after their parent, so a backward sweep over that range does children first.
    parallel_for(t.subtrees.size(), [&](std::size_t q) {
        const std::size_t root = t.subtrees[q];
        std::size_t last = root;
        while (t.right[last] >= 0) {
            last = static_cast<std::size_t>(t.right[last]);
        }
        for (std::size_t a = last + 1; a-- > root;) {
            node(a);
        }
    });
    for (const std::uint32_t a : t.top) {
        node(a);
    }
}

namespace {

// x's lowest 21 bits spread to every third bit.
std::uint64_t spread(std::uint64_t x) {
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffff;
    x = (x | x << 16) & 0x1f0000ff0000ff;
    x = (x | x << 8) & 0x100f00f00f00f00f;
    x = (x | x << 4) & 0x10c30c30c30c30c3;
    x = (x | x << 2) & 0x1249249249249249;
    return x;
}

// Sorts keys stably by their bits [lo, hi), by least-significant-digit radix sort: digits of at
// most 11 bits, each pass's histogram and scatter split over threads, and passes whose digit all
// keys share skipped.
void radix_sort(std::vector<std::uint64_t>& key, int lo, int hi) {
    constexpr int kMaxBits = 11;
    const int passes = (hi - lo + kMaxBits - 1) / kMaxBits;
    const int digit = (hi - lo + passes - 1) / passes;
    const std::size_t buckets = std::size_t{1} << digit;
    const std::uint64_t mask = buckets - 1;
    const std::size_t n = key.size();
    const std::size_t chunks =
        std::max<std::size_t>(1, std::min(static_cast<std::size_t>(num_threads()), n / 65536));
    const std::size_t per = (n + chunks - 1) / chunks;
    std::vector<std::uint64_t> key2(n);
    std::vector<std::size_t> count(chunks * buckets);
    for (int shift = lo; shift < lo + passes * digit; shift += digit) {
        std::fill(count.begin(), count.end(), 0);
        parallel_for(chunks, [&](std::size_t c) {
            std::size_t* h = &count[c * buckets];
            for (std::size_t i = c * per, e = std::min(n, i + per); i < e; ++i) {
                ++h[(key[i] >> shift) & mask];
            }
        });
        // Offsets: by bucket, then by chunk; a pass with one bucket in use changes nothing.
        std::size_t used = 0, at = 0;
        for (std::size_t b = 0; b < buckets; ++b) {
            std::size_t total = 0;
            for (std::size_t c = 0; c < chunks; ++c) {
                const std::size_t k = count[c * buckets + b];
                count[c * buckets + b] = at;
                at += k;
                total += k;
            }
            used += total > 0 ? 1 : 0;
        }
        if (used <= 1) {
            continue;
        }
        parallel_for(chunks, [&](std::size_t c) {
            std::size_t* o = &count[c * buckets];
            for (std::size_t i = c * per, e = std::min(n, i + per); i < e; ++i) {
                key2[o[(key[i] >> shift) & mask]++] = key[i];
            }
        });
        key.swap(key2);
    }
}

}  // namespace

std::size_t field_padded(std::size_t m) { return (m + kTreeGroup - 1) / kTreeGroup * kTreeGroup; }

// A cell per point and three levels finer: groups come out as compact as with 21 bits an axis, in
// fewer passes of the sort (a million points: 10 bits, three passes for six).
MortonBits morton_bits(std::size_t m) {
    const int index = std::max(1, static_cast<int>(std::bit_width(m - 1)));
    return {index, std::min(std::clamp((index + 2) / 3 + 3, 4, 21), (64 - index) / 3)};
}

FieldPoints sort_points(const Vec3d* points, std::size_t m, const FieldMap& map, float* into) {
    FieldPoints p;
    p.m = m;
    p.mpad = field_padded(m);
    // The points' bounding box, a chunk per thread.
    const std::size_t chunks =
        std::max<std::size_t>(1, std::min(static_cast<std::size_t>(num_threads()), m / 16384));
    const std::size_t per = (m + chunks - 1) / chunks;
    const Vec3d first = map.to_solved(points[0]);
    std::vector<Vec3d> clo(chunks, first), chi(chunks, first);
    parallel_for(chunks, [&](std::size_t c) {
        Vec3d l = first, h = l;  // in registers: chunks' bounds share cache lines
        for (std::size_t i = c * per, e = std::min(m, i + per); i < e; ++i) {
            const Vec3d q = map.to_solved(points[i]);
            l = {std::min(l.x, q.x), std::min(l.y, q.y), std::min(l.z, q.z)};
            h = {std::max(h.x, q.x), std::max(h.y, q.y), std::max(h.z, q.z)};
        }
        clo[c] = l;
        chi[c] = h;
    });
    Vec3d lo = clo[0], hi = chi[0];
    for (std::size_t c = 1; c < chunks; ++c) {
        lo = {std::min(lo.x, clo[c].x), std::min(lo.y, clo[c].y), std::min(lo.z, clo[c].z)};
        hi = {std::max(hi.x, chi[c].x), std::max(hi.y, chi[c].y), std::max(hi.z, chi[c].z)};
    }
    // Morton (Z-order) keys of the points quantised across their bounding box (morton_bits), each
    // above its point's index, in one word: the sort moves 8 bytes a point, and equal keys keep
    // the points' order.
    const auto [index_bits, bits] = morton_bits(m);
    const double span = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-300});
    const double scale = std::ldexp(1.0, bits) / span * (1 - 1e-12);
    std::vector<std::uint64_t> key(m);
    parallel_for(m, [&](std::size_t i) {
        const Vec3d q = (map.to_solved(points[i]) - lo) * scale;
        key[i] = (spread(static_cast<std::uint64_t>(q.x)) << 2 |
                  spread(static_cast<std::uint64_t>(q.y)) << 1 |
                  spread(static_cast<std::uint64_t>(q.z)))
                     << index_bits |
                 i;
    });
    radix_sort(key, index_bits, index_bits + 3 * bits);
    p.order.resize(m);
    const std::uint64_t index_mask = (std::uint64_t{1} << index_bits) - 1;
    parallel_for(m, [&](std::size_t s) {
        p.order[s] = static_cast<std::uint32_t>(key[s] & index_mask);
        key[s] >>= index_bits;
    });
    // Each group's parts: the runs of points in the same child of the smallest octree cell that
    // holds the group (a group may straddle a jump of the curve).
    const std::size_t groups = p.mpad / kTreeGroup;
    p.part.assign(p.mpad, 0);
    parallel_for(groups, [&](std::size_t g) {
        const std::size_t b = g * kTreeGroup, e = std::min(b + kTreeGroup, m);
        const std::uint64_t diff = key[b] ^ key[e - 1];
        if (diff == 0) {
            return;
        }
        const int shift = (63 - std::countl_zero(diff)) / 3 * 3;
        std::uint8_t q = 0;
        for (std::size_t s = b + 1; s < b + kTreeGroup; ++s) {
            if (s < e && (key[s] >> shift) != (key[s - 1] >> shift)) {
                ++q;
            }
            p.part[s] = q;  // the padding: the last point's
        }
    });
    for (std::size_t s = 1; s < m; ++s) {
        if (p.part[s] != p.part[s - 1] && s % kTreeGroup != 0) {
            p.cuts.push_back(static_cast<std::uint32_t>(s));
        }
    }
    if (into == nullptr) {
        p.own.resize(6 * p.mpad);
        into = p.own.data();
    }
    p.xyz = into;
    const std::size_t S = p.mpad;
    parallel_for(S, [&](std::size_t s) {
        float h[3], l[3];
        split(map.to_solved(points[p.order[std::min(s, m - 1)]]), h, l);
        into[s] = h[0], into[S + s] = h[1], into[2 * S + s] = h[2];
        into[3 * S + s] = l[0], into[4 * S + s] = l[1], into[5 * S + s] = l[2];
    });
    return p;
}

FieldLists field_lists(const PanelData& d, const TreeCode& t, const FieldPoints& p,
                       std::size_t g0, std::size_t g1) {
    std::vector<GroupLists> per(g1 - g0);
    parallel_for(g1 - g0, [&](std::size_t q) {
        const std::size_t begin = (g0 + q) * kTreeGroup;
        group_lists(d, t, p.x(), p.y(), p.z(), begin, std::min(begin + kTreeGroup, p.m), p.cuts,
                    t.theta, per[q]);
    });
    FieldLists l;
    join_lists(per, l);
    return l;
}

void strip_moments(const PanelData& d, const TreeCode& t, const float* sw, int k, float* moments) {
    const std::size_t ns = d.strips.size();
    parallel_for(t.strip_nodes, [&](std::size_t a) {
        const std::uint32_t b0 = t.strip_range[2 * a], b1 = t.strip_range[2 * a + 1];
        const float* rows = &t.strip_table[std::size_t{t.strip_table_offset[a]} * kTreeTerms];
        for (std::size_t c = 0; c < static_cast<std::size_t>(k); ++c) {
            double acc[kTreeTerms] = {};
            for (std::uint32_t j = b0; j < b1; ++j) {
                const double w = sw[c * ns + j];
                const float* r = rows + std::size_t{j - b0} * kTreeTerms;
                for (std::size_t i = 0; i < kTreeTerms; ++i) {
                    acc[i] += w * r[i];
                }
            }
            float* out = moments + (c * t.strip_nodes + a) * kTreeTerms;
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                out[i] = static_cast<float>(acc[i]);
            }
        }
    });
}

}  // namespace potflow::detail
