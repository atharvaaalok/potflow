#include "backends/treecode.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <utility>

#include "core/parallel.hpp"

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

// h^k for every term, and 0 in the slot kTreeTerms that stands for missing terms.
void monomials(const Vec3d& h, double* pw) {
    pw[0] = 1;
    for (std::size_t i = 1; i < kTreeTerms; ++i) {
        const auto& k1 = kTerms.minus1[i];
        const int axis = k1[0] < kTreeTerms ? 0 : (k1[1] < kTreeTerms ? 1 : 2);
        const double hc = axis == 0 ? h.x : (axis == 1 ? h.y : h.z);
        pw[i] = pw[static_cast<std::size_t>(k1[static_cast<std::size_t>(axis)])] * hc;
    }
    pw[kTreeTerms] = 0;
}

}  // namespace

namespace {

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
    walk(
        t.left, t.right,
        [&](std::size_t a, const Ball& b) {
            const Vec3d c{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
            return t.radius[a] <= th * (norm(c - b.c) - b.r);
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
            return t.strip_radius[a] <= th * kStripTheta * (norm(u > 0 ? v - e * u : v) - b.r);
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
    parallel_for(n, [&](std::size_t a) {
        Vec3d lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
        for (std::uint32_t j = st[a].begin; j < st[a].end; ++j) {
            const auto [p, l] = ends(j);
            for (const Vec3d& x : {p, p + l}) {
                lo = {std::min(lo.x, x.x), std::min(lo.y, x.y), std::min(lo.z, x.z)};
                hi = {std::max(hi.x, x.x), std::max(hi.y, x.y), std::max(hi.z, x.z)};
            }
        }
        const Vec3d mid = (lo + hi) * 0.5;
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

TreeCode make_treecode(const PanelData& d, double theta, bool lists) {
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
    for (std::size_t a = t.nodes; a-- > 0;) {
        const KdTree::Node& nd = tree[a];
        t.left[a] = nd.left;
        t.right[a] = nd.right;
        Vec3d l{1e300, 1e300, 1e300}, h{-1e300, -1e300, -1e300};
        if (nd.left < 0) {
            for (std::uint32_t j = nd.begin; j < nd.end; ++j) {
                Vec3d v[3];
                vertices(d.panels[j], v);
                for (const Vec3d& x : v) {
                    l = {std::min(l.x, x.x), std::min(l.y, x.y), std::min(l.z, x.z)};
                    h = {std::max(h.x, x.x), std::max(h.y, x.y), std::max(h.z, x.z)};
                }
            }
        } else {
            for (const std::int32_t c : {nd.left, nd.right}) {
                const auto cc = static_cast<std::size_t>(c);
                l = {std::min(l.x, lo[cc].x), std::min(l.y, lo[cc].y), std::min(l.z, lo[cc].z)};
                h = {std::max(h.x, hi[cc].x), std::max(h.y, hi[cc].y), std::max(h.z, hi[cc].z)};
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

    // Each panel's integrals of h^k about its leaf's centre, by the 7-point rule exact for
    // polynomials of degree 5 (Radon): the centroid and two triples of points.
    static_assert(kTreeOrder <= 5, "the panel integrals are exact up to degree 5");
    t.basis.assign(d.n * kTreeTerms, 0.0f);
    parallel_for(t.nodes, [&](std::size_t a) {
        if (t.left[a] >= 0) {
            return;
        }
        constexpr double r1 = 0.470142064105115, r2 = 0.101286507323456;
        constexpr double w0 = 0.225, w1 = 0.132394152788506, w2 = 0.125939180544827;
        const Vec3d c{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
        for (std::uint32_t j = tree[a].begin; j < tree[a].end; ++j) {
            Vec3d v[3];
            vertices(d.panels[j], v);
            const Vec3d v0 = v[0] - c, v1 = v[1] - c, v2 = v[2] - c;
            auto at = [&](double b0, double b1) { return v0 * b0 + v1 * b1 + v2 * (1 - b0 - b1); };
            const std::pair<Vec3d, double> points[7] = {
                {at(1.0 / 3, 1.0 / 3), w0},     {at(r1, r1), w1}, {at(r1, 1 - 2 * r1), w1},
                {at(1 - 2 * r1, r1), w1},       {at(r2, r2), w2}, {at(r2, 1 - 2 * r2), w2},
                {at(1 - 2 * r2, r2), w2}};
            double sum[kTreeTerms] = {};
            for (const auto& [h, w] : points) {
                double pw[kTreeTerms + 1];
                monomials(h, pw);
                for (std::size_t i = 0; i < kTreeTerms; ++i) {
                    sum[i] += w * pw[i];
                }
            }
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                t.basis[j * kTreeTerms + i] = static_cast<float>(d.area[j] * sum[i]);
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
    if (!lists) {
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

void tree_moments(const PanelData& d, const TreeCode& t, const float* s, int k, bool doublet,
                  float* moments, std::vector<double>& work) {
    const auto kk = static_cast<std::size_t>(k);
    const std::size_t stride = kk * kTreeTerms;  // per node, while summing
    work.resize(t.nodes * stride);
    auto centre = [&](std::size_t a) {
        return Vec3d{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
    };
    // A leaf's moments from its panels: a source layer's are sigma int h^k dA, and a doublet
    // layer's mu sum_i n_i k_i int h^(k - e_i) dA, n the unit normal.
    auto leaf = [&](std::size_t a, double* ma) {
        std::fill(ma, ma + stride, 0.0);
        for (std::uint32_t j = d.tree[a].begin; j < d.tree[a].end; ++j) {
            const float* bj = &t.basis[j * kTreeTerms];
            double layer[kTreeTerms];
            if (doublet) {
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
            } else {
                for (std::size_t i = 0; i < kTreeTerms; ++i) {
                    layer[i] = bj[i];
                }
            }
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

FieldPoints sort_points(const Vec3d* points, std::size_t m, float* into) {
    FieldPoints p;
    p.m = m;
    p.mpad = field_padded(m);
    // The points' bounding box, a chunk per thread.
    const std::size_t chunks =
        std::max<std::size_t>(1, std::min(static_cast<std::size_t>(num_threads()), m / 16384));
    const std::size_t per = (m + chunks - 1) / chunks;
    std::vector<Vec3d> clo(chunks, points[0]), chi(chunks, points[0]);
    parallel_for(chunks, [&](std::size_t c) {
        Vec3d l = points[0], h = l;  // in registers: chunks' bounds share cache lines
        for (std::size_t i = c * per, e = std::min(m, i + per); i < e; ++i) {
            const Vec3d q = points[i];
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
    // Morton (Z-order) keys of the points quantised across their bounding box, to about a cell per
    // point and three levels finer: groups come out as compact as with 21 bits an axis, in fewer
    // passes of the sort (a million points: 10 bits, three passes for six). Each above its point's
    // index, in one word: the sort moves 8 bytes a point, and equal keys keep the points' order.
    const int index_bits = std::max(1, static_cast<int>(std::bit_width(m - 1)));
    const int bits = std::min(std::clamp((index_bits + 2) / 3 + 3, 4, 21), (64 - index_bits) / 3);
    const double span = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-300});
    const double scale = std::ldexp(1.0, bits) / span * (1 - 1e-12);
    std::vector<std::uint64_t> key(m);
    parallel_for(m, [&](std::size_t i) {
        const Vec3d q = (points[i] - lo) * scale;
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
        split(points[p.order[std::min(s, m - 1)]], h, l);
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
