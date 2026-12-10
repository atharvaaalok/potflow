#include "backends/treecode.hpp"

#include <algorithm>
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
void group_lists(const PanelData& d, const TreeCode& t, const float* x, const float* y,
                 const float* z, std::size_t begin, std::size_t end,
                 const std::vector<std::uint32_t>& cuts, double th,
                 std::vector<std::uint32_t>& far, std::vector<std::uint32_t>& near) {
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
    const auto far_from = [&](std::size_t a, const Vec3d& c, const Ball& b) {
        return t.radius[a] <= th * (norm(c - b.c) - b.r);
    };
    std::int32_t stack[128];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const auto a = static_cast<std::size_t>(stack[--top]);
        const Vec3d c{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
        if (far_from(a, c, all) ||
            (parts > 1 && std::all_of(part, part + parts,
                                      [&](const Ball& b) { return far_from(a, c, b); }))) {
            far.push_back(static_cast<std::uint32_t>(a));
        } else if (t.left[a] < 0) {
            if (!near.empty() && near.back() == d.tree[a].begin) {
                near.back() = d.tree[a].end;  // continues the previous range
            } else {
                near.push_back(d.tree[a].begin);
                near.push_back(d.tree[a].end);
            }
        } else {
            stack[top++] = t.right[a];  // left first: ranges in order, adjacent ones merge
            stack[top++] = t.left[a];
        }
    }
}

}  // namespace

TreeCode make_treecode(const PanelData& d, double theta) {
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

    // Interaction lists, group by group.
    std::vector<std::uint32_t> cuts;  // where leaves begin
    for (const KdTree::Node& nd : tree) {
        if (nd.left < 0) {
            cuts.push_back(nd.begin);
        }
    }
    std::sort(cuts.begin(), cuts.end());
    const std::size_t groups = d.npad / kTreeGroup;
    std::vector<std::vector<std::uint32_t>> far(groups), near(groups);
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
                    sheet ? theta * kSheetTheta : theta, far[g], near[g]);
    });
    t.far_offset.assign(1, 0);
    t.near_offset.assign(1, 0);
    for (std::size_t g = 0; g < groups; ++g) {
        t.far.insert(t.far.end(), far[g].begin(), far[g].end());
        t.near.insert(t.near.end(), near[g].begin(), near[g].end());
        t.far_offset.push_back(static_cast<std::uint32_t>(t.far.size()));
        t.near_offset.push_back(static_cast<std::uint32_t>(t.near.size()));
    }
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

}  // namespace potflow::detail
