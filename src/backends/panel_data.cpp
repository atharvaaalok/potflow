#include "backends/panel_data.hpp"

#include <algorithm>
#include <numeric>

namespace potflow::detail {
namespace {

// Interleaves the low 21 bits of x, y, z into a 63-bit Morton code.
std::uint64_t spread(std::uint64_t v) {
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffull;
    v = (v | v << 16) & 0x1f0000ff0000ffull;
    v = (v | v << 8) & 0x100f00f00f00f00full;
    v = (v | v << 4) & 0x10c30c30c30c30c3ull;
    v = (v | v << 2) & 0x1249249249249249ull;
    return v;
}

std::vector<std::uint32_t> morton_order(const std::vector<Vec3d>& points) {
    Vec3d lo = points.front(), hi = lo;
    for (const Vec3d& p : points) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    const double extent = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-300});
    const double scale = static_cast<double>((1u << 21) - 1) / extent;
    std::vector<std::uint64_t> code(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        const Vec3d q = (points[i] - lo) * scale;
        code[i] = spread(static_cast<std::uint64_t>(q.x)) |
                  spread(static_cast<std::uint64_t>(q.y)) << 1 |
                  spread(static_cast<std::uint64_t>(q.z)) << 2;
    }
    std::vector<std::uint32_t> order(points.size());
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::sort(order, [&](std::uint32_t a, std::uint32_t b) { return code[a] < code[b]; });
    return order;
}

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
    d.order = morton_order(b.centroid);
    d.rank.resize(d.n);
    for (std::uint32_t s = 0; s < d.n; ++s) {
        d.rank[d.order[s]] = s;
    }
    d.panels.resize(d.n);
    d.area.resize(d.n);
    d.tx.resize(d.npad);
    d.ty.resize(d.npad);
    d.tz.resize(d.npad);
    for (std::size_t s = 0; s < d.npad; ++s) {
        const std::uint32_t i = d.order[std::min(s, d.n - 1)];
        float c[3];
        put(c, b.centroid[i]);
        d.tx[s] = c[0];
        d.ty[s] = c[1];
        d.tz[s] = c[2];
        if (s >= d.n) {
            continue;
        }
        PanelRecord& p = d.panels[s];
        put(p.v0, b.v0[i]);
        put(p.v1, b.v1[i]);
        put(p.v2, b.v2[i]);
        put(p.area, b.area[i]);
        d.area[s] = static_cast<float>(norm(b.area[i]));
        put(p.c, b.centroid[i]);
        const double r = far_field_ratio * b.size[i];
        p.far2 = static_cast<float>(r * r);
    }
    const Wake& wk = g.wake;
    put(d.dir, wk.direction);
    for (std::size_t s = 0; s < wk.count(); ++s) {
        StripRecord rec{};
        put(rec.a, wk.a[s]);
        put(rec.b, wk.b[s]);
        d.strips.push_back(rec);
        d.strip_upper.push_back(d.rank[wk.upper[s]]);
        d.strip_lower.push_back(d.rank[wk.lower[s]]);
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
            sw[static_cast<std::size_t>(c) * ns + w] = sc[d.strip_upper[w]] - sc[d.strip_lower[w]];
        }
    }
}

}  // namespace potflow::detail
