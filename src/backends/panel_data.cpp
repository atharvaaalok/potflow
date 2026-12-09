#include "backends/panel_data.hpp"

#include <algorithm>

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
    d.npad = (d.n + width - 1) / width * width;
    {
        const KdTree kd(b.centroid, kLeafSize);
        d.order = kd.order();
        d.tree = kd.nodes();
    }
    d.rank.resize(d.n);
    for (std::uint32_t s = 0; s < d.n; ++s) {
        d.rank[d.order[s]] = s;
    }
    d.panels.resize(d.n);
    d.area.resize(d.n);
    d.size.resize(d.n);
    d.lo.resize(d.n);
    d.tx.resize(d.npad);
    d.ty.resize(d.npad);
    d.tz.resize(d.npad);
    d.lx.resize(d.npad);
    d.ly.resize(d.npad);
    d.lz.resize(d.npad);
    if (g.sheet_panels > 0) {
        d.qx.assign(d.npad, 0.0f);
        d.qy.assign(d.npad, 0.0f);
        d.qz.assign(d.npad, 0.0f);
    }
    for (std::size_t s = 0; s < d.npad; ++s) {
        const std::uint32_t i = d.order[std::min(s, d.n - 1)];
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
        if (g.is_sheet(i)) {
            put(c, g.sheet[i]);
            d.qx[s] = c[0];
            d.qy[s] = c[1];
            d.qz[s] = c[2];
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
    for (std::size_t s = 0; s < wk.count(); ++s) {
        StripRecord rec{};
        split(wk.a[s], rec.a, rec.a_lo);
        split(wk.b[s] - wk.a[s], rec.l, rec.l_lo);
        const Vec3d l = wk.b[s] - wk.a[s];
        const double l2 = dot(l, l);
        rec.inv_l2 = l2 > 0 ? static_cast<float>(1 / l2) : 0.0f;
        d.strips.push_back(rec);
        d.strip_upper.push_back(d.rank[wk.upper[s]]);
        d.strip_lower.push_back(wk.lower[s] != kNoPanel ? d.rank[wk.lower[s]] : kNoPanel);
    }
    return d;
}

void gather_sorted(const PanelData& d, const double* x, int k, float* out) {
    for (int c = 0; c < k; ++c) {
        const std::size_t off = static_cast<std::size_t>(c) * d.n;
        for (std::size_t s = 0; s < d.n; ++s) {
            out[off + s] = static_cast<float>(x[off + d.order[s]]);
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

}  // namespace potflow::detail
