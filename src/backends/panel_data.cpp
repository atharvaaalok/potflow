#include "backends/panel_data.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel.hpp"
#include "kernels/panel.hpp"

namespace potflow::detail {
namespace {

void put(float* dst, const Vec3d& v) {
    dst[0] = static_cast<float>(v.x);
    dst[1] = static_cast<float>(v.y);
    dst[2] = static_cast<float>(v.z);
}

}  // namespace

PanelData make_panel_data(const Geometry& g, double far_field_ratio, std::size_t width) {
    // Positions are in the body frame, centred on the body, so floats keep their precision for
    // meshes far from the origin.
    const PanelSet& b = g.body;
    PanelData d;
    d.n = b.count();
    d.m = g.unknowns();
    d.npad = (d.m + width - 1) / width * width;
    {
        // The unknowns' plain rows, thin sheets', trailing edges', then these's mirror images and
        // the others, each in a subtree of its own: the targets solved come first, kernels taking
        // targets in groups (SIMD lanes, GPU SIMD groups) rarely see two kinds of rows in one
        // group, the GPUs run the kernels with Neumann rows over the last targets only, and
        // trailing edges' potentials are the last targets' alone.
        std::vector<std::uint8_t> classes;
        if (g.neumann_rows > 0 || d.m < d.n) {
            classes.resize(d.n);
            for (std::size_t i = 0; i < d.n; ++i) {
                const bool neumann = g.is_neumann(i), sheet = g.is_sheet(i);
                classes[i] = neumann && !sheet ? (i < d.m ? 2 : 3) : i >= d.m ? 4 : sheet ? 1 : 0;
            }
        }
        const KdTree kd(b.centroid, kLeafSize, classes);
        d.order = kd.order();
        d.tree = kd.nodes();
        if (!g.trailing.empty()) {
            while (classes[d.order[d.trailing_begin]] < 2) {
                ++d.trailing_begin;
            }
            d.trailing_end = d.trailing_begin + g.trailing.size();
        }
    }
    d.rank.resize(d.n);
    for (std::uint32_t s = 0; s < d.n; ++s) {
        d.rank[d.order[s]] = s;
    }
    d.rows = d.npad;
    if (d.trailing_begin < d.trailing_end) {
        d.rows += d.npad - d.trailing_begin / width * width;
        d.beside.resize(d.trailing_end - d.trailing_begin);
        for (const Geometry::TrailingRow& t : g.trailing) {
            auto& to = d.beside[d.rank[t.row] - d.trailing_begin];
            to[3] = t.edges;
            for (std::size_t k = 0; k < 3; ++k) {
                to[k] =
                    t.beside[k] != kNoPanel ? d.rank[g.in_copy_of(t.row, t.beside[k])] : kNoPanel;
            }
        }
    }
    if (d.m < d.n) {
        d.unknown.resize(d.n);
        for (std::uint32_t s = 0; s < d.n; ++s) {
            d.unknown[s] = d.rank[d.order[s] % d.m];
        }
    }
    const std::size_t targets = std::max(d.n, d.npad);
    d.panels.resize(d.n);
    d.area.resize(d.n);
    d.size.resize(d.n);
    d.lo.resize(d.n);
    d.tx.resize(targets);
    d.ty.resize(targets);
    d.tz.resize(targets);
    d.lx.resize(targets);
    d.ly.resize(targets);
    d.lz.resize(targets);
    if (g.neumann_rows > 0) {
        d.qx.assign(targets, 0.0f);
        d.qy.assign(targets, 0.0f);
        d.qz.assign(targets, 0.0f);
        d.reach.assign(targets, 1.0f);
    }
    for (std::size_t s = 0; s < targets; ++s) {
        const std::uint32_t i = d.order[s < d.n ? s : d.m - 1];
        float c[3], cl[3];
        split(b.centroid[i], c, cl);
        d.tx[s] = c[0];
        d.ty[s] = c[1];
        d.tz[s] = c[2];
        d.lx[s] = cl[0];
        d.ly[s] = cl[1];
        d.lz[s] = cl[2];
        if (s >= d.n) {
            continue;
        }
        if (g.is_neumann(i)) {
            put(c, g.neumann[i]);
            d.qx[s] = c[0];
            d.qy[s] = c[1];
            d.qz[s] = c[2];
            d.reach[s] = g.is_sheet(i) ? kSheetFar2 : 1.0f;
        }
        PanelRecord& p = d.panels[s];
        put(p.c, b.centroid[i]);
        const Vec3d ref{p.c[0], p.c[1], p.c[2]};
        split(b.v0[i] - ref, p.o0, d.lo[s].o0);
        split(b.v1[i] - ref, p.o1, d.lo[s].o1);
        split(b.v2[i] - ref, p.o2, d.lo[s].o2);
        put(p.area, b.area[i]);
        d.area[s] = static_cast<float>(norm(b.area[i]));
        d.size[s] = static_cast<float>(b.size[i]);
        const double r = far_field_ratio * b.size[i];
        p.far2 = static_cast<float>(r * r);
    }
    const Wake& wk = g.wake;
    put(d.dir, wk.direction);
    std::vector<Vec3d> mid(wk.count());
    for (std::size_t s = 0; s < wk.count(); ++s) {
        mid[s] = (wk.a[s] + wk.b[s]) * 0.5;
    }
    std::vector<std::uint32_t> by_tree;
    if (!mid.empty()) {
        const KdTree kd(mid, kLeafSize);
        by_tree = kd.order();
        d.strip_tree = kd.nodes();
    }
    for (const std::uint32_t s : by_tree) {
        StripRecord rec{};
        split(wk.a[s], rec.a, rec.a_lo);
        split(wk.b[s] - wk.a[s], rec.l, rec.l_lo);
        const Vec3d l = wk.b[s] - wk.a[s];
        const double l2 = dot(l, l);
        rec.inv_l2 = l2 > 0 ? static_cast<float>(1 / l2) : 0.0f;
        d.strips.push_back(rec);
        d.strip_order.push_back(s);
        d.strip_upper.push_back(d.rank[wk.upper[s]]);
        d.strip_lower.push_back(wk.lower[s] != kNoPanel ? d.rank[wk.lower[s]] : kNoPanel);
    }
    return d;
}

void gather_sorted(const PanelData& d, const double* x, int k, float* out) {
    for (int c = 0; c < k; ++c) {
        const double* xc = x + static_cast<std::size_t>(c) * d.m;
        float* oc = out + static_cast<std::size_t>(c) * d.n;
        if (d.unknown.empty()) {
            for (std::size_t s = 0; s < d.n; ++s) {
                oc[s] = static_cast<float>(xc[d.order[s]]);
            }
        } else {
            for (std::size_t s = 0; s < d.n; ++s) {
                oc[s] = static_cast<float>(xc[d.order[s] % d.m]);
            }
        }
    }
}

void scatter_sorted(const PanelData& d, const double* out, int k, double* y) {
    for (int c = 0; c < k; ++c) {
        const double* oc = out + static_cast<std::size_t>(c) * d.rows;
        double* yc = y + static_cast<std::size_t>(c) * d.m;
        for (std::size_t s = 0; s < d.m; ++s) {
            double row = oc[s];
            d.each_potential(s,
                             [&](std::size_t t, double w) { row += w * oc[d.potential_row(t)]; });
            yc[d.order[s]] = row;
        }
    }
}

void strip_strengths(const PanelData& d, const float* s, int k, float* sw) {
    const std::size_t ns = d.strips.size();
    for (int c = 0; c < k; ++c) {
        const float* sc = s + static_cast<std::size_t>(c) * d.n;
        for (std::size_t w = 0; w < ns; ++w) {
            const std::uint32_t lo = d.strip_lower[w];
            sw[static_cast<std::size_t>(c) * ns + w] =
                sc[d.strip_upper[w]] - (lo != kNoPanel ? sc[lo] : 0.0f);
        }
    }
}

void gather_sorted_transposed(const PanelData& d, const double* out, int k, double* x) {
    for (int c = 0; c < k; ++c) {
        const double* oc = out + static_cast<std::size_t>(c) * d.n;
        double* xc = x + static_cast<std::size_t>(c) * d.m;
        std::fill(xc, xc + d.m, 0.0);
        for (std::size_t s = 0; s < d.n; ++s) {
            xc[d.order[s] % d.m] += oc[s];
        }
    }
}

void scatter_sorted_transposed(const PanelData& d, const double* y, int k, float* lambda) {
    for (int c = 0; c < k; ++c) {
        const double* yc = y + static_cast<std::size_t>(c) * d.m;
        float* lc = lambda + static_cast<std::size_t>(c) * d.rows;
        for (std::size_t r = 0; r < d.rows; ++r) {
            const std::size_t s = d.target(r);
            if (r < d.npad) {
                lc[r] = s < d.m ? static_cast<float>(yc[d.order[s]]) : 0.0f;
                continue;
            }
            double sum = 0;  // a potential's weights in the rows, which are symmetric
            if (s < d.m) {
                d.each_potential(s, [&](std::size_t t, double w) { sum += w * yc[d.order[t]]; });
            }
            lc[r] = static_cast<float>(sum);
        }
    }
}

void strip_strengths_transposed(const PanelData& d, const double* zw, int k, double* z) {
    const std::size_t ns = d.strips.size();
    for (int c = 0; c < k; ++c) {
        double* zc = z + static_cast<std::size_t>(c) * d.n;
        for (std::size_t w = 0; w < ns; ++w) {
            const double v = zw[static_cast<std::size_t>(c) * ns + w];
            zc[d.strip_upper[w]] += v;
            if (d.strip_lower[w] != kNoPanel) {
                zc[d.strip_lower[w]] -= v;
            }
        }
    }
}

std::vector<std::array<std::uint32_t, 2>> precise_pairs(const PanelData& d) {
    auto sheet = [&](std::size_t i) { return !d.reach.empty() && d.reach[i] > 1.0f; };
    struct Box {
        Vec3d lo, hi;
        [[nodiscard]] bool meets(const Vec3d& a, const Vec3d& b) const {  // without branches
            return static_cast<bool>(static_cast<int>(a.x <= hi.x) & static_cast<int>(b.x >= lo.x) &
                                     static_cast<int>(a.y <= hi.y) & static_cast<int>(b.y >= lo.y) &
                                     static_cast<int>(a.z <= hi.z) & static_cast<int>(b.z >= lo.z));
        }
    };
    std::vector<Vec3d> targets(d.n);
    parallel_for(d.n, [&](std::size_t i) {
        targets[i] = {double(d.tx[i]) + d.lx[i], double(d.ty[i]) + d.ly[i],
                      double(d.tz[i]) + d.lz[i]};
    });
    // Panels and targets share the tree's sorted order, so a leaf's panels search together: one
    // walk for the leaf, then each panel against the targets of the leaves the walk found.
    std::vector<std::uint32_t> leaves;
    for (std::uint32_t a = 0; a < d.tree.size(); ++a) {
        if (d.tree[a].left < 0) {
            leaves.push_back(a);
        }
    }
    std::vector<std::vector<std::array<std::uint32_t, 2>>> found(leaves.size());
    parallel_for(leaves.size(), [&](std::size_t q) {
        const KdTree::Node& leaf = d.tree[leaves[q]];
        struct Panel {
            Vec3d v0, v1, v2, area;
            Box box;
        };
        std::vector<Panel> panels;
        Box all{{1e300, 1e300, 1e300}, {-1e300, -1e300, -1e300}};
        for (std::size_t j = leaf.begin; j < leaf.end; ++j) {
            const PanelRecord& p = d.panels[j];
            const PanelLo& lo = d.lo[j];
            const Vec3d ref{p.c[0], p.c[1], p.c[2]};
            auto vertex = [&](const float* o, const float* l) {
                return ref + Vec3d{double(o[0]) + l[0], double(o[1]) + l[1], double(o[2]) + l[2]};
            };
            Panel pn;
            pn.v0 = vertex(p.o0, lo.o0);
            pn.v1 = vertex(p.o1, lo.o1);
            pn.v2 = vertex(p.o2, lo.o2);
            pn.area = cross(pn.v1 - pn.v0, pn.v2 - pn.v0) * 0.5;
            // A point next to an edge, within 1e-3 of its length, lies in the panel's bounding
            // box widened by 1% of its longest edge.
            const double m = 0.01 * std::sqrt(std::max({dot(pn.v1 - pn.v0, pn.v1 - pn.v0),
                                                        dot(pn.v2 - pn.v1, pn.v2 - pn.v1),
                                                        dot(pn.v0 - pn.v2, pn.v0 - pn.v2)}));
            pn.box.lo = {std::min({pn.v0.x, pn.v1.x, pn.v2.x}) - m,
                         std::min({pn.v0.y, pn.v1.y, pn.v2.y}) - m,
                         std::min({pn.v0.z, pn.v1.z, pn.v2.z}) - m};
            pn.box.hi = {std::max({pn.v0.x, pn.v1.x, pn.v2.x}) + m,
                         std::max({pn.v0.y, pn.v1.y, pn.v2.y}) + m,
                         std::max({pn.v0.z, pn.v1.z, pn.v2.z}) + m};
            all.lo = {std::min(all.lo.x, pn.box.lo.x), std::min(all.lo.y, pn.box.lo.y),
                      std::min(all.lo.z, pn.box.lo.z)};
            all.hi = {std::max(all.hi.x, pn.box.hi.x), std::max(all.hi.y, pn.box.hi.y),
                      std::max(all.hi.z, pn.box.hi.z)};
            panels.push_back(pn);
        }
        std::vector<std::uint32_t> near;  // the target leaves meeting the leaf's boxes
        std::int32_t stack[128];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const std::int32_t a = stack[--top];
            const KdTree::Node& nd = d.tree[static_cast<std::size_t>(a)];
            if (!all.meets(nd.lo, nd.hi)) {
                continue;
            }
            if (nd.left >= 0) {
                stack[top++] = nd.left;
                stack[top++] = nd.right;
            } else {
                near.push_back(static_cast<std::uint32_t>(a));
            }
        }
        for (std::size_t k = 0; k < panels.size(); ++k) {
            const Panel& pn = panels[k];
            const std::size_t j = leaf.begin + k;
            for (const std::uint32_t a : near) {
                const KdTree::Node& nd = d.tree[a];
                if (!pn.box.meets(nd.lo, nd.hi)) {
                    continue;
                }
                for (std::size_t i = nd.begin; i < nd.end; ++i) {
                    const Vec3d& t = targets[i];
                    if (i >= d.m || !pn.box.meets(t, t) || i == j || sheet(i)) {
                        continue;
                    }
                    const Vec3d d0 = pn.v0 - t, d1 = pn.v1 - t, d2 = pn.v2 - t;
                    const double r0 = norm(d0), r1 = norm(d1), r2 = norm(d2);
                    const double scale = r0 * r1 * r2;
                    const double den =
                        scale + dot(d0, d1) * r2 + dot(d0, d2) * r1 + dot(d1, d2) * r0;
                    const double num = -2 * dot(pn.area, d0);
                    if (num * num + den * den < 1e-6 * scale * scale) {
                        found[q].push_back({static_cast<std::uint32_t>(i),
                                            static_cast<std::uint32_t>(j)});
                    }
                }
            }
        }
    });
    std::vector<std::array<std::uint32_t, 2>> pairs;
    for (const auto& f : found) {
        pairs.insert(pairs.end(), f.begin(), f.end());
    }
    std::ranges::sort(pairs);
    return pairs;
}

double precise_solid_angle(const PanelData& d, std::size_t i, std::size_t j) {
    const PanelRecord& p = d.panels[j];
    const PanelLo& lo = d.lo[j];
    const pf::V3<double> dd = pf::make_v3((double(d.tx[i]) - p.c[0]) + d.lx[i],
                                          (double(d.ty[i]) - p.c[1]) + d.ly[i],
                                          (double(d.tz[i]) - p.c[2]) + d.lz[i]);
    auto both = [](const float* hi, const float* l) {
        return pf::make_v3(double(hi[0]) + l[0], double(hi[1]) + l[1], double(hi[2]) + l[2]);
    };
    return pf::solid_angle_precise(dd, both(p.o0, lo.o0), both(p.o1, lo.o1), both(p.o2, lo.o2));
}

}  // namespace potflow::detail
