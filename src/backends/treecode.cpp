#include "backends/treecode.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "core/parallel.hpp"

namespace potflow::detail {
namespace {

double binomial(int n, int k) {
    double r = 1;
    for (int i = 1; i <= k; ++i) {
        r = r * (n - k + i) / i;
    }
    return r;
}

// Moments of a child about its parent's centre, added into the parent's: m'_k += sum_{l <= k}
// C(k, l) delta^(k - l) m_l, delta the child's centre relative to the parent's.
void shift_moments(const Vec3d& delta, const double* mc, double* ma, std::size_t k) {
    double pw[3][kTreeOrder + 1];
    for (int e = 0; e <= kTreeOrder; ++e) {
        pw[0][e] = std::pow(delta.x, e);
        pw[1][e] = std::pow(delta.y, e);
        pw[2][e] = std::pow(delta.z, e);
    }
    static const auto table = [] {
        std::array<std::array<double, kTreeOrder + 1>, kTreeOrder + 1> b{};
        for (int n = 0; n <= kTreeOrder; ++n) {
            for (int r = 0; r <= n; ++r) {
                b[static_cast<std::size_t>(n)][static_cast<std::size_t>(r)] = binomial(n, r);
            }
        }
        return b;
    }();
    for (std::size_t i = 0; i < kTreeTerms; ++i) {
        const auto& ki = kTerms.k[i];
        for (std::size_t l = 0; l <= i; ++l) {
            const auto& kl = kTerms.k[l];
            if (kl[0] > ki[0] || kl[1] > ki[1] || kl[2] > ki[2]) {
                continue;
            }
            double w = 1;
            for (std::size_t a = 0; a < 3; ++a) {
                const auto n = static_cast<std::size_t>(ki[a]), r = static_cast<std::size_t>(kl[a]);
                w *= table[n][r] * pw[a][n - r];
            }
            for (std::size_t c = 0; c < k; ++c) {
                ma[c * kTreeTerms + i] += w * mc[c * kTreeTerms + l];
            }
        }
    }
}

Vec3d vec(const float* p) { return {p[0], p[1], p[2]}; }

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

TreeCode make_treecode(const PanelData& d, double theta) {
    TreeCode t;
    const auto& tree = d.tree;
    t.nodes = tree.size();
    t.center.resize(4 * t.nodes);
    t.left.resize(t.nodes);
    t.right.resize(t.nodes);
    // Centre (bounding box of the panels' vertices) and radius, from the leaves up: children follow
    // their parent in the node array.
    std::vector<Vec3d> lo(t.nodes), hi(t.nodes);
    std::vector<double> radius(t.nodes);
    for (std::size_t a = t.nodes; a-- > 0;) {
        const KdTree::Node& nd = tree[a];
        t.left[a] = nd.left;
        t.right[a] = nd.right;
        Vec3d l{1e300, 1e300, 1e300}, h{-1e300, -1e300, -1e300};
        if (nd.left < 0) {
            for (std::uint32_t j = nd.begin; j < nd.end; ++j) {
                const PanelRecord& p = d.panels[j];
                for (const float* v : {p.v0, p.v1, p.v2}) {
                    l = {std::min(l.x, double(v[0])), std::min(l.y, double(v[1])),
                         std::min(l.z, double(v[2]))};
                    h = {std::max(h.x, double(v[0])), std::max(h.y, double(v[1])),
                         std::max(h.z, double(v[2]))};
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
                const PanelRecord& p = d.panels[j];
                for (const float* v : {p.v0, p.v1, p.v2}) {
                    r = std::max(r, norm(vec(v) - c));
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
            const PanelRecord& p = d.panels[j];
            const Vec3d v0 = vec(p.v0) - c, v1 = vec(p.v1) - c, v2 = vec(p.v2) - c;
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

    // Internal nodes by depth, deepest first, for the upward pass.
    {
        std::vector<int> depth(t.nodes, 0);
        int deepest = 0;
        for (std::size_t a = 0; a < t.nodes; ++a) {
            for (const std::int32_t ch : {t.left[a], t.right[a]}) {
                if (ch >= 0) {
                    depth[static_cast<std::size_t>(ch)] = depth[a] + 1;
                    deepest = std::max(deepest, depth[a] + 1);
                }
            }
        }
        t.level_offset.assign(1, 0);
        for (int lv = deepest; lv >= 0; --lv) {
            for (std::size_t a = 0; a < t.nodes; ++a) {
                if (depth[a] == lv && t.left[a] >= 0) {
                    t.level.push_back(static_cast<std::uint32_t>(a));
                }
            }
            t.level_offset.push_back(static_cast<std::uint32_t>(t.level.size()));
        }
    }

    // Interaction lists, group by group.
    const std::size_t groups = d.npad / kTreeGroup;
    std::vector<std::vector<std::uint32_t>> far(groups), near(groups);
    parallel_for(groups, [&](std::size_t g) {
        Vec3d l{1e300, 1e300, 1e300}, h{-1e300, -1e300, -1e300};
        for (std::size_t s = g * kTreeGroup; s < (g + 1) * kTreeGroup; ++s) {
            const Vec3d p{d.tx[s], d.ty[s], d.tz[s]};
            l = {std::min(l.x, p.x), std::min(l.y, p.y), std::min(l.z, p.z)};
            h = {std::max(h.x, p.x), std::max(h.y, p.y), std::max(h.z, p.z)};
        }
        const Vec3d cg = (l + h) * 0.5;
        double rg = 0;
        for (std::size_t s = g * kTreeGroup; s < (g + 1) * kTreeGroup; ++s) {
            rg = std::max(rg, norm(Vec3d{d.tx[s], d.ty[s], d.tz[s]} - cg));
        }
        std::int32_t stack[128];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const auto a = static_cast<std::size_t>(stack[--top]);
            const Vec3d c{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
            const double gap = norm(c - cg) - rg;  // distance from the nearest target to c
            if (radius[a] <= theta * gap) {
                far[g].push_back(static_cast<std::uint32_t>(a));
            } else if (t.left[a] < 0) {
                auto& nr = near[g];
                if (!nr.empty() && nr.back() == tree[a].begin) {
                    nr.back() = tree[a].end;  // continues the previous range
                } else {
                    nr.push_back(tree[a].begin);
                    nr.push_back(tree[a].end);
                }
            } else {
                stack[top++] = t.right[a];  // left first: ranges in order, adjacent ones merge
                stack[top++] = t.left[a];
            }
        }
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
                  std::vector<float>& moments) {
    const auto kk = static_cast<std::size_t>(k);
    const std::size_t stride = kk * kTreeTerms;  // per node, while summing
    std::vector<double> m(t.nodes * stride, 0.0);
    auto centre = [&](std::size_t a) {
        return Vec3d{t.center[4 * a], t.center[4 * a + 1], t.center[4 * a + 2]};
    };
    // Leaves, from their panels: a source layer's moments are sigma int h^k dA, and a doublet
    // layer's mu sum_i n_i k_i int h^(k - e_i) dA, n the unit normal.
    parallel_for(t.nodes, [&](std::size_t a) {
        if (t.left[a] >= 0) {
            return;
        }
        double* ma = &m[a * stride];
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
    });
    // Parents from their children, a level at a time from the deepest.
    for (std::size_t lv = 0; lv + 1 < t.level_offset.size(); ++lv) {
        const std::size_t b = t.level_offset[lv], e = t.level_offset[lv + 1];
        parallel_for(e - b, [&](std::size_t q) {
            const std::size_t a = t.level[b + q];
            for (const std::int32_t ch : {t.left[a], t.right[a]}) {
                const auto cc = static_cast<std::size_t>(ch);
                shift_moments(centre(cc) - centre(a), &m[cc * stride], &m[a * stride], kk);
            }
        });
    }
    // To floats, by vector.
    moments.resize(m.size());
    parallel_for(t.nodes, [&](std::size_t a) {
        for (std::size_t c = 0; c < kk; ++c) {
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                moments[(c * t.nodes + a) * kTreeTerms + i] =
                    static_cast<float>(m[a * stride + c * kTreeTerms + i]);
            }
        }
    });
}

}  // namespace potflow::detail
