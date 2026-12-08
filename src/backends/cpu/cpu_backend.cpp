// The CPU backend: float SIMD kernels on Morton-sorted panels, threaded over target batches.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>

#include "backends/cpu/cpu_kernels.hpp"
#include "core/backend.hpp"

namespace potflow::detail {
namespace cpu {

const Kernels& best_kernels() {
    const char* force = std::getenv("POTFLOW_CPU_ISA");
    const std::string want = force ? force : "";
#if defined(__x86_64__) || defined(_M_X64)
    const bool avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                        __builtin_cpu_supports("avx512vl");
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (want == "generic") {
        return kernels_generic();
    }
    if (avx512 && (want.empty() || want == "avx512")) {
        return kernels_avx512();
    }
    if (avx2 && (want.empty() || want == "avx2" || want == "avx512")) {
        return kernels_avx2();
    }
#endif
    return kernels_generic();
}

}  // namespace cpu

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

class CpuBackend final : public Backend {
public:
    CpuBackend(const Geometry& g, const BackendOptions& options) : k_(cpu::best_kernels()) {
        // Positions are in the body frame, centred on the body, so floats keep their precision for
        // meshes far from the origin.
        const PanelSet& b = g.body;
        cpu::Data& d = d_;
        d.n = b.count();
        const auto w = static_cast<std::size_t>(k_.width);
        d.npad = (d.n + w - 1) / w * w;
        d.order = morton_order(b.centroid);
        d.rank.resize(d.n);
        for (std::uint32_t s = 0; s < d.n; ++s) {
            d.rank[d.order[s]] = s;
        }
        d.panels.resize(d.n);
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
            cpu::PanelRecord& p = d.panels[s];
            put(p.v0, b.v0[i]);
            put(p.v1, b.v1[i]);
            put(p.v2, b.v2[i]);
            put(p.area, b.area[i]);
            put(p.c, b.centroid[i]);
            const double r = options.far_field_ratio * b.size[i];
            p.far2 = static_cast<float>(r * r);
        }
        const Wake& wk = g.wake;
        put(d.dir, wk.direction);
        for (std::size_t s = 0; s < wk.count(); ++s) {
            cpu::StripRecord rec{};
            put(rec.a, wk.a[s]);
            put(rec.b, wk.b[s]);
            d.strips.push_back(rec);
            d.strip_upper.push_back(d.rank[wk.upper[s]]);
            d.strip_lower.push_back(d.rank[wk.lower[s]]);
        }
    }

    [[nodiscard]] std::string name() const override { return std::string("cpu-") + k_.isa; }

    void apply(const double* mu, double* y, int k) override {
        to_sorted(mu, k);
        strip_strengths(k);
        out_.resize(static_cast<std::size_t>(k) * d_.npad);
        k_.apply(d_, s_.data(), sw_.data(), out_.data(), k);
        from_sorted(y, k);
    }

    void source(const double* sigma, double* b, int k) override {
        to_sorted(sigma, k);
        out_.resize(static_cast<std::size_t>(k) * d_.npad);
        k_.source(d_, s_.data(), out_.data(), k);
        from_sorted(b, k);
    }

    void velocity(const Vec3d* points, std::size_t m, const double* mu, const double* sigma,
                  Vec3d* grad) override {
        if (m == 0) {
            return;
        }
        to_sorted(mu, 1);
        strip_strengths(1);
        std::vector<float> sig(d_.n), pts(3 * m);
        for (std::size_t s = 0; s < d_.n; ++s) {
            sig[s] = static_cast<float>(sigma[d_.order[s]]);
        }
        for (std::size_t i = 0; i < m; ++i) {
            put(&pts[3 * i], points[i]);
        }
        std::vector<double> g(3 * m);
        k_.velocity(d_, pts.data(), m, s_.data(), sw_.data(), sig.data(), g.data());
        for (std::size_t i = 0; i < m; ++i) {
            grad[i] = {g[3 * i], g[3 * i + 1], g[3 * i + 2]};
        }
    }

private:
    void to_sorted(const double* x, int k) {
        s_.resize(static_cast<std::size_t>(k) * d_.n);
        for (int c = 0; c < k; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * d_.n;
            for (std::size_t s = 0; s < d_.n; ++s) {
                s_[off + s] = static_cast<float>(x[off + d_.order[s]]);
            }
        }
    }
    void from_sorted(double* y, int k) const {
        for (int c = 0; c < k; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * d_.n;
            const std::size_t pad = static_cast<std::size_t>(c) * d_.npad;
            for (std::size_t s = 0; s < d_.n; ++s) {
                y[off + d_.order[s]] = out_[pad + s];
            }
        }
    }
    void strip_strengths(int k) {
        const std::size_t ns = d_.strips.size();
        sw_.resize(static_cast<std::size_t>(k) * ns + 1);
        for (int c = 0; c < k; ++c) {
            const float* s = s_.data() + static_cast<std::size_t>(c) * d_.n;
            for (std::size_t w = 0; w < ns; ++w) {
                sw_[static_cast<std::size_t>(c) * ns + w] =
                    s[d_.strip_upper[w]] - s[d_.strip_lower[w]];
            }
        }
    }

    const cpu::Kernels& k_;
    cpu::Data d_;
    std::vector<float> s_, sw_;
    std::vector<double> out_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(const Geometry& geometry, const BackendOptions& options) {
    return std::make_unique<CpuBackend>(geometry, options);
}

}  // namespace potflow::detail
