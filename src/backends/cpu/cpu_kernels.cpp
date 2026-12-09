// CPU SIMD kernels. This file is compiled once per instruction set, with POTFLOW_ISA naming it
// (generic, avx2, avx512: the entry point is kernels_<isa>) and POTFLOW_WIDTH the float lanes.
//
// Each SIMD lane is a different target (collocation or field point); each source panel is broadcast
// to all lanes, so there are no gathers. A batch of targets takes the cheap far-field forms for a
// source panel when every lane is far from it, and the exact kernels otherwise.
#include <cmath>
#include <numbers>

#include "backends/cpu/batch.hpp"
#include "backends/cpu/cpu_kernels.hpp"
#include "core/parallel.hpp"
#include "kernels/panel.hpp"

#ifndef POTFLOW_ISA
#error "POTFLOW_ISA must name this kernel set"
#endif

namespace potflow::detail::cpu {
namespace {

constexpr int W = POTFLOW_WIDTH;
using B = pf::Batch<W>;
using IB = pf::IBatch<W>;
using V = pf::V3<B>;

// Partial sums move from float lanes into double every kTile source panels, so long sums keep
// double-precision accuracy at float speed.
constexpr std::size_t kTile = 256;

V broadcast(const float* p) { return pf::make_v3(B(p[0]), B(p[1]), B(p[2])); }

V targets(const Data& d, std::size_t i0) {
    return pf::make_v3(B::load(&d.tx[i0]), B::load(&d.ty[i0]), B::load(&d.tz[i0]));
}

IB lane_index(std::size_t i0) {
    IB idx;
    for (int l = 0; l < W; ++l) {
        idx.v[l] = static_cast<std::int32_t>(i0) + l;
    }
    return idx;
}

// The exact kernels for one source panel and a batch of targets. Needed only when some lane is in
// the panel's near field, so kept out of line: the far-field loop keeps its registers.
[[gnu::noinline]] B near_doublet(const V& t, const PanelRecord& p, std::size_t i0, std::size_t j) {
    const B om =
        pf::solid_angle(t, broadcast(p.v0), broadcast(p.v1), broadcast(p.v2), broadcast(p.area));
    return pf::pf_select(lane_index(i0) == IB(static_cast<std::int32_t>(j)),
                         B(-2.0f * std::numbers::pi_v<float>), om);
}

[[gnu::noinline]] B near_source(const V& t, const PanelRecord& p, float inv_a) {
    const V normal = pf::make_v3(B(p.area[0] * inv_a), B(p.area[1] * inv_a), B(p.area[2] * inv_a));
    return pf::source_doublet(t, broadcast(p.v0), broadcast(p.v1), broadcast(p.v2), normal,
                              broadcast(p.area))
        .source;
}

// Sums over the source panels of a kernel times K strengths for one batch of targets, added into
// acc. far(j, k) sets k to the point form for panel j and returns false, or returns true when some
// lane is in the panel's near field; such panels are listed and, after each tile, take the exact
// kernel near(j) for all lanes. Keeping the exact kernels out of the far-field loop leaves it its
// registers.
template <int K, class Far, class Near>
void panel_sums(const Data& d, const float* s, double (&acc)[K][W], Far&& far, Near&& near) {
    const std::size_t n = d.n;
    B part[K];
    std::uint32_t listed[kTile];
    for (std::size_t j0 = 0; j0 < n; j0 += kTile) {
        for (int c = 0; c < K; ++c) {
            part[c] = B(0.0f);
        }
        std::size_t m = 0;
        const std::size_t j1 = std::min(n, j0 + kTile);
        for (std::size_t j = j0; j < j1; ++j) {
            B k;
            if (far(j, k)) {
                listed[m++] = static_cast<std::uint32_t>(j);
                continue;
            }
            for (int c = 0; c < K; ++c) {
                part[c] = part[c] + k * B(s[static_cast<std::size_t>(c) * n + j]);
            }
        }
        for (std::size_t q = 0; q < m; ++q) {
            const std::size_t j = listed[q];
            const B k = near(j);
            for (int c = 0; c < K; ++c) {
                part[c] = part[c] + k * B(s[static_cast<std::size_t>(c) * n + j]);
            }
        }
        for (int c = 0; c < K; ++c) {
            for (int l = 0; l < W; ++l) {
                acc[c][l] += part[c][l];
            }
        }
    }
}

// Splits the target batches over threads in chunks of a few batches.
template <class F>
void for_batches(std::size_t npad, F&& f) {
    const std::size_t nb = npad / W;
    parallel_for_chunks(
        nb, std::max<std::size_t>(1, nb / (64 * static_cast<std::size_t>(num_threads()))),
        [&](std::size_t b0, std::size_t b1) {
            for (std::size_t b = b0; b < b1; ++b) {
                f(b * W);
            }
        });
}

template <int K>
void apply_k(const Data& d, const float* s, const float* sw, double* y) {
    const std::size_t ns = d.strips.size();
    for_batches(d.npad, [&](std::size_t i0) {
        const V t = targets(d, i0);
        double acc[K][W] = {};
        panel_sums<K>(
            d, s, acc,
            [&](std::size_t j, B& k) {
                const PanelRecord& p = d.panels[j];
                const V r = t - broadcast(p.c);
                const B r2 = pf::dot(r, r);
                if (pf::pf_any(r2 <= B(p.far2))) {
                    return true;
                }
                const B inv = pf::pf_rsqrt(r2);  // point dipole
                k = pf::dot(broadcast(p.area), r) * (inv * inv * inv);
                return false;
            },
            [&](std::size_t j) { return near_doublet(t, d.panels[j], i0, j); });
        B part[K];
        if (ns > 0) {
            const V e = broadcast(d.dir);
            for (int c = 0; c < K; ++c) {
                part[c] = B(0.0f);
            }
            for (std::size_t w = 0; w < ns; ++w) {
                const B om =
                    pf::solid_angle_strip(t, broadcast(d.strips[w].a), broadcast(d.strips[w].b), e);
                for (int c = 0; c < K; ++c) {
                    part[c] = part[c] + om * B(sw[static_cast<std::size_t>(c) * ns + w]);
                }
            }
            for (int c = 0; c < K; ++c) {
                for (int l = 0; l < W; ++l) {
                    acc[c][l] += part[c][l];
                }
            }
        }
        for (int c = 0; c < K; ++c) {
            for (int l = 0; l < W; ++l) {
                y[static_cast<std::size_t>(c) * d.npad + i0 + static_cast<std::size_t>(l)] =
                    acc[c][l];
            }
        }
    });
}

template <int K>
void source_k(const Data& d, const float* sigma, double* out) {
    for_batches(d.npad, [&](std::size_t i0) {
        const V t = targets(d, i0);
        double acc[K][W] = {};
        panel_sums<K>(
            d, sigma, acc,
            [&](std::size_t j, B& k) {
                const PanelRecord& p = d.panels[j];
                const V r = t - broadcast(p.c);
                const B r2 = pf::dot(r, r);
                if (pf::pf_any(r2 <= B(p.far2))) {
                    return true;
                }
                k = B(d.area[j]) * pf::pf_rsqrt(r2);  // point source
                return false;
            },
            [&](std::size_t j) { return near_source(t, d.panels[j], 1.0f / d.area[j]); });
        for (int c = 0; c < K; ++c) {
            for (int l = 0; l < W; ++l) {
                out[static_cast<std::size_t>(c) * d.npad + i0 + static_cast<std::size_t>(l)] =
                    acc[c][l];
            }
        }
    });
}

template <template <int> class Fn, class... Args>
void dispatch_k(int k, Args... args) {
    switch (k) {
    case 1:
        return Fn<1>::run(args...);
    case 2:
        return Fn<2>::run(args...);
    case 3:
        return Fn<3>::run(args...);
    case 4:
        return Fn<4>::run(args...);
    case 5:
        return Fn<5>::run(args...);
    case 6:
        return Fn<6>::run(args...);
    default:
        break;
    }
}

template <int K>
struct ApplyFn {
    static void run(const Data& d, const float* s, const float* sw, double* y) {
        apply_k<K>(d, s, sw, y);
    }
};
template <int K>
struct SourceFn {
    static void run(const Data& d, const float* sigma, double* b) { source_k<K>(d, sigma, b); }
};

void apply(const Data& d, const float* s, const float* sw, double* y, int k) {
    // Batches of up to six right-hand sides share every kernel evaluation.
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<ApplyFn>(kk, d, s + off * d.n, sw + off * d.strips.size(), y + off * d.npad);
    }
}

void source(const Data& d, const float* sigma, double* b, int k) {
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<SourceFn>(kk, d, sigma + off * d.n, b + off * d.npad);
    }
}

void velocity(const Data& d, const float* points, std::size_t m, const float* mu, const float* sw,
              const float* sigma, double* grad) {
    const std::size_t n = d.n, ns = d.strips.size();
    const std::size_t mpad = (m + W - 1) / W * W;
    std::vector<float> px(mpad), py(mpad), pz(mpad);
    for (std::size_t i = 0; i < mpad; ++i) {
        const std::size_t src = std::min(i, m - 1);
        px[i] = points[3 * src], py[i] = points[3 * src + 1], pz[i] = points[3 * src + 2];
    }
    for_batches(mpad, [&](std::size_t i0) {
        const V t = pf::make_v3(B::load(&px[i0]), B::load(&py[i0]), B::load(&pz[i0]));
        double acc[3][W] = {};
        for (std::size_t j0 = 0; j0 < n; j0 += kTile) {
            V part = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
            for (std::size_t j = j0, j1 = std::min(n, j0 + kTile); j < j1; ++j) {
                const PanelRecord& p = d.panels[j];
                const float a = std::sqrt(p.area[0] * p.area[0] + p.area[1] * p.area[1] +
                                          p.area[2] * p.area[2]);
                const V area = broadcast(p.area);
                const V r = t - broadcast(p.c);
                const B r2 = pf::dot(r, r);
                V g;
                if (pf::pf_any(r2 <= B(p.far2))) {
                    const float inv_a = 1.0f / a;
                    const V normal = pf::make_v3(B(p.area[0] * inv_a), B(p.area[1] * inv_a),
                                                 B(p.area[2] * inv_a));
                    const V v0 = broadcast(p.v0), v1 = broadcast(p.v1), v2 = broadcast(p.v2);
                    const auto k = pf::source_doublet(t, v0, v1, v2, normal, area);
                    g = pf::solid_angle_grad(t, v0, v1, v2) * B(mu[j]) -
                        k.source_grad * B(sigma[j]);
                } else {
                    g = pf::solid_angle_grad_far(t, broadcast(p.c), area) * B(mu[j]) -
                        pf::source_grad_far(t, broadcast(p.c), B(a)) * B(sigma[j]);
                }
                part = part + g;
            }
            for (int l = 0; l < W; ++l) {
                acc[0][l] += part.x[l], acc[1][l] += part.y[l], acc[2][l] += part.z[l];
            }
        }
        V part = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
        const V e = broadcast(d.dir);
        for (std::size_t w = 0; w < ns; ++w) {
            part = part + pf::solid_angle_strip_grad(t, broadcast(d.strips[w].a),
                                                     broadcast(d.strips[w].b), e) *
                              B(sw[w]);
        }
        for (int l = 0; l < W; ++l) {
            const std::size_t i = i0 + static_cast<std::size_t>(l);
            if (i < m) {
                grad[3 * i] = acc[0][l] + part.x[l];
                grad[3 * i + 1] = acc[1][l] + part.y[l];
                grad[3 * i + 2] = acc[2][l] + part.z[l];
            }
        }
    });
}

}  // namespace

#define POTFLOW_CAT2(a, b) a##b
#define POTFLOW_CAT(a, b) POTFLOW_CAT2(a, b)
#define POTFLOW_STR2(x) #x
#define POTFLOW_STR(x) POTFLOW_STR2(x)

const Kernels& POTFLOW_CAT(kernels_, POTFLOW_ISA)() {
#if defined(__aarch64__)
    static const Kernels k{"neon", W, apply, source, velocity};  // NEON is baseline on arm64
#else
    static const Kernels k{POTFLOW_STR(POTFLOW_ISA), W, apply, source, velocity};
#endif
    return k;
}

}  // namespace potflow::detail::cpu
