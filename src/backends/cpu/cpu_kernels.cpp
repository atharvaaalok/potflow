// CPU SIMD kernels. This file is compiled once per instruction set, with POTFLOW_ISA naming it
// (generic, avx2, avx512: the entry point is kernels_<isa>) and POTFLOW_WIDTH the float lanes.
//
// Each SIMD lane is a different target (collocation or field point); each source panel is broadcast
// to all lanes, so there are no gathers. A batch of targets takes the cheap far-field forms for a
// source panel when every lane is far from it, and the exact kernels otherwise. Thin sheets'
// targets (Neumann rows) take each kernel's derivative along their scaled normal q instead of its
// value; a batch holding both kinds (where sheets and bodies meet in the sort) evaluates both.
// Trailing edges' rows add potentials to those derivatives: rows of their own, past the targets'
// (PanelData::rows).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <vector>

#include "backends/cpu/cpu_common.hpp"

#ifndef POTFLOW_ISA
#error "POTFLOW_ISA must name this kernel set"
#endif

namespace potflow::detail::cpu {
namespace {

template <int K>
void apply_k(const Data& d, const float* s, const float* sw, double* y) {
    for_batches(d.rows, [&](std::size_t i0) {
        const Targets b = load_targets(d, i0);
        with_rows(b.rows, [&]<Rows R>() {
            Sums<K> sums;
            auto [far, near] = doublet_kernels<R>(d, b);
            add_panels(sums, s, d.n, 0, d.n, far, near);
            sums.flush(s, d.n, near);
            add_strips<K, R>(sums, d, b, sw);
            sums.store(y, d.rows, i0);
        });
    });
}

template <int K>
void source_k(const Data& d, const float* sigma, double* out) {
    for_batches(d.rows, [&](std::size_t i0) {
        const Targets b = load_targets(d, i0);
        with_rows(b.rows, [&]<Rows R>() {
            Sums<K> sums;
            auto [far, near] = source_kernels<R>(d, b);
            add_panels(sums, sigma, d.n, 0, d.n, far, near);
            sums.flush(sigma, d.n, near);
            sums.store(out, d.rows, i0);
        });
    });
}

// The treecode versions: a group's far clusters by expansion, its near leaves panel by panel.
template <int K>
void apply_tree_k(const Data& d, const TreeCode& tc, const float* mo, const float* smo,
                  const float* s, const float* sw, double* y) {
    for_batches(d.rows, [&](std::size_t i0) {
        const Targets b = load_targets(d, i0);
        const std::size_t g = b.first / kTreeGroup;
        with_rows(b.rows, [&]<Rows R>() {
            Sums<K> sums;
            add_clusters<K, R>(sums, tc, mo, tc.far_offset[g], tc.far_offset[g + 1], b);
            auto [far, near] = doublet_kernels<R>(d, b);
            for (std::uint32_t q = tc.near_offset[g]; q < tc.near_offset[g + 1]; q += 2) {
                add_panels(sums, s, d.n, tc.near[q], tc.near[q + 1], far, near);
            }
            sums.flush(s, d.n, near);
            add_strip_tree<K, R>(sums, d, tc, smo, g, b, sw);
            sums.store(y, d.rows, i0);
        });
    });
}

template <int K>
void source_tree_k(const Data& d, const TreeCode& tc, const float* mo, const float* sigma,
                   double* out) {
    for_batches(d.rows, [&](std::size_t i0) {
        const Targets b = load_targets(d, i0);
        const std::size_t g = b.first / kTreeGroup;
        with_rows(b.rows, [&]<Rows R>() {
            Sums<K> sums;
            add_clusters<K, R>(sums, tc, mo, tc.far_offset[g], tc.far_offset[g + 1], b);
            auto [far, near] = source_kernels<R>(d, b);
            for (std::uint32_t q = tc.near_offset[g]; q < tc.near_offset[g + 1]; q += 2) {
                add_panels(sums, sigma, d.n, tc.near[q], tc.near[q + 1], far, near);
            }
            sums.flush(sigma, d.n, near);
            sums.store(out, d.rows, i0);
        });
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
template <int K>
struct ApplyTreeFn {
    static void run(const Data& d, const TreeCode* tc, const float* mo, const float* smo,
                    const float* s, const float* sw, double* y) {
        apply_tree_k<K>(d, *tc, mo, smo, s, sw, y);
    }
};
template <int K>
struct SourceTreeFn {
    static void run(const Data& d, const TreeCode* tc, const float* mo, const float* sigma,
                    double* b) {
        source_tree_k<K>(d, *tc, mo, sigma, b);
    }
};

void apply(const Data& d, const float* s, const float* sw, double* y, int k) {
    // Batches of up to six right-hand sides share every kernel evaluation.
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<ApplyFn>(kk, d, s + off * d.n, sw + off * d.strips.size(), y + off * d.rows);
    }
}

void source(const Data& d, const float* sigma, double* b, int k) {
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<SourceFn>(kk, d, sigma + off * d.n, b + off * d.rows);
    }
}

void apply_tree(const Data& d, const TreeCode& tc, const float* mo, const float* smo,
                const float* s, const float* sw, double* y, int k) {
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<ApplyTreeFn>(kk, d, &tc, mo + off * tc.nodes * kTreeTerms,
                                smo + off * tc.strip_nodes * kTreeTerms, s + off * d.n,
                                sw + off * d.strips.size(), y + off * d.rows);
    }
}

void source_tree(const Data& d, const TreeCode& tc, const float* mo, const float* sigma,
                 double* b, int k) {
    for (int done = 0; done < k; done += 6) {
        const int kk = std::min(6, k - done);
        const auto off = static_cast<std::size_t>(done);
        dispatch_k<SourceTreeFn>(kk, d, &tc, mo + off * tc.nodes * kTreeTerms, sigma + off * d.n,
                                 b + off * d.rows);
    }
}

// Panel j's velocity at a batch of points t + tl, times its strengths.
V panel_velocity(const Data& d, std::size_t j, const V& t, const V& tl, const float* mu,
                 const float* sigma) {
    const VelocityKernels k = panel_velocity_kernels(d, j, t, tl);
    return k.doublet * B(mu[j]) - k.source * B(sigma[j]);
}

// The wake strips' velocity at a batch of points, with strengths sw.
V strips_velocity(const Data& d, const V& t, const V& tl, const float* sw) {
    V part = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
    const V e = broadcast(d.dir);
    for (std::size_t w = 0; w < d.strips.size(); ++w) {
        const StripRecord& st = d.strips[w];
        const V da = (broadcast(st.a) - t) + (broadcast(st.a_lo) - tl);
        part = part + pf::solid_angle_strip_grad_r(da, broadcast(st.l), e) * B(sw[w]);
    }
    return part;
}

// A batch's velocity in float partial sums, moved into double every kTile terms.
struct VelocitySums {
    double acc[3][W] = {};
    V part = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
    std::size_t count = 0;
    void add(const V& g) {
        part = part + g;
        if (++count >= kTile) {
            flush();
        }
    }
    void flush() {
        for (int l = 0; l < W; ++l) {
            acc[0][l] += part.x[l], acc[1][l] += part.y[l], acc[2][l] += part.z[l];
        }
        part = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
        count = 0;
    }
};

void velocity(const Data& d, const float* points, std::size_t m, const float* mu, const float* sw,
              const float* sigma, double* grad) {
    const std::size_t mpad = (m + W - 1) / W * W;
    std::vector<float> px(mpad), py(mpad), pz(mpad), lx(mpad), ly(mpad), lz(mpad);
    for (std::size_t i = 0; i < mpad; ++i) {
        const float* q = points + 6 * std::min(i, m - 1);
        px[i] = q[0], py[i] = q[1], pz[i] = q[2], lx[i] = q[3], ly[i] = q[4], lz[i] = q[5];
    }
    for_batches(mpad, [&](std::size_t i0) {
        const V t = pf::make_v3(B::load(&px[i0]), B::load(&py[i0]), B::load(&pz[i0]));
        const V tl = pf::make_v3(B::load(&lx[i0]), B::load(&ly[i0]), B::load(&lz[i0]));
        VelocitySums sums;
        for (std::size_t j = 0; j < d.n; ++j) {
            sums.add(panel_velocity(d, j, t, tl, mu, sigma));
        }
        sums.flush();
        sums.part = strips_velocity(d, t, tl, sw);
        sums.flush();
        for (int l = 0; l < W; ++l) {
            const std::size_t i = i0 + static_cast<std::size_t>(l);
            if (i < m) {
                for (int c = 0; c < 3; ++c) {
                    grad[3 * i + static_cast<std::size_t>(c)] = sums.acc[c][l];
                }
            }
        }
    });
}

// The treecode version, for groups [g0, g1) of sorted field points: each group's far clusters by
// the gradient of their expansions (moments mo: the doublet layer's less the source layer's), its
// near leaves panel by panel, and its strip clusters (moments smo) and near strips likewise.
void velocity_tree(const Data& d, const TreeCode& tc, const float* mo, const float* smo,
                   const FieldPoints& p, const FieldLists& l, std::size_t g0, std::size_t g1,
                   const float* mu, const float* sw, const float* sigma, double* grad) {
    const V fr[3] = {broadcast(&tc.frame[0]), broadcast(&tc.frame[3]), broadcast(&tc.frame[6])};
    const V e = broadcast(d.dir);
    parallel_for(g1 - g0, [&](std::size_t q) {
        const std::size_t base = (g0 + q) * kTreeGroup;
        for (std::size_t i0 = base; i0 < base + kTreeGroup; i0 += W) {
            const V t = pf::make_v3(B::load(p.x() + i0), B::load(p.y() + i0), B::load(p.z() + i0));
            const V tl =
                pf::make_v3(B::load(p.lx() + i0), B::load(p.ly() + i0), B::load(p.lz() + i0));
            VelocitySums sums;
            for (std::uint32_t f = l.far_offset[q]; f < l.far_offset[q + 1]; ++f) {
                const std::size_t a = l.far[f];
                const V r = t - broadcast(&tc.center[4 * a]);
                sums.add(pf::expansion_gradient(r, pf::pf_rsqrt(pf::dot(r, r)),
                                                mo + a * kTreeTerms));
            }
            for (std::uint32_t k = l.near_offset[q]; k < l.near_offset[q + 1]; k += 2) {
                for (std::size_t j = l.near[k]; j < l.near[k + 1]; ++j) {
                    sums.add(panel_velocity(d, j, t, tl, mu, sigma));
                }
            }
            for (std::uint32_t k = l.strip_far_offset[q]; k < l.strip_far_offset[q + 1]; ++k) {
                const std::size_t a = l.strip_far[k];
                const V r = to_frame(fr, t - broadcast(&tc.strip_center[4 * a]));
                const V gr = pf::strip_expansion_gradient(r, pf::pf_rsqrt(pf::dot(r, r)),
                                                          smo + a * kTreeTerms);
                sums.add(fr[0] * gr.x + fr[1] * gr.y + fr[2] * gr.z);
            }
            for (std::uint32_t k = l.strip_near_offset[q]; k < l.strip_near_offset[q + 1];
                 k += 2) {
                for (std::size_t w = l.strip_near[k]; w < l.strip_near[k + 1]; ++w) {
                    const StripRecord& st = d.strips[w];
                    const V da = (broadcast(st.a) - t) + (broadcast(st.a_lo) - tl);
                    sums.add(pf::solid_angle_strip_grad_r(da, broadcast(st.l), e) * B(sw[w]));
                }
            }
            sums.flush();
            for (int ln = 0; ln < W; ++ln) {
                const std::size_t s = i0 + static_cast<std::size_t>(ln) - g0 * kTreeGroup;
                for (int c = 0; c < 3; ++c) {
                    grad[3 * s + static_cast<std::size_t>(c)] = sums.acc[c][ln];
                }
            }
        }
    });
}

// ---- The block preconditioner (src/backends/blocks.hpp) ----------------------------------------

using Factors = BlockFactors;
constexpr std::size_t kRows = Factors::kRows;  // the LU's panel width too
static_assert(kRows % W == 0);

// The exact doublet kernels of a block's panels P[0, s) at the collocation points of the panels
// T[0, count) (a multiple of W), with the wake strips the panels feed, into A (column-major, ld
// rows): at Neumann rows' targets their derivatives, unless `potentials`. A batch of targets,
// gathered, at a time against every column.
void block_rows(const Data& d, const BlockLayout& L, const std::uint32_t* P, std::size_t s,
                const std::uint32_t* T, std::size_t count, bool potentials, float* A,
                std::size_t ld) {
    const bool sheets = !d.qx.empty() && !potentials;
    std::vector<float> g((sheets ? 10 : 6) * count);
    for (std::size_t r = 0; r < count; ++r) {
        const std::uint32_t i = T[r];
        const float* from[10] = {&d.tx[i], &d.ty[i], &d.tz[i], &d.lx[i], &d.ly[i], &d.lz[i],
                                 nullptr,  nullptr,  nullptr,  nullptr};
        if (sheets) {
            from[6] = &d.qx[i], from[7] = &d.qy[i], from[8] = &d.qz[i], from[9] = &d.reach[i];
        }
        for (std::size_t f = 0; f < (sheets ? 10u : 6u); ++f) {
            g[f * count + r] = *from[f];
        }
    }
    const V e = broadcast(d.dir);
    for (std::size_t r0 = 0; r0 < count; r0 += W) {
        Targets t;
        auto at = [&](std::size_t f) { return B::load(&g[f * count + r0]); };
        t.t = pf::make_v3(at(0), at(1), at(2));
        t.tl = pf::make_v3(at(3), at(4), at(5));
        t.q = pf::make_v3(B(0.0f), B(0.0f), B(0.0f));
        t.reach = B(1.0f);
        t.neumann = B(0.0f) > B(0.0f);
        if (sheets) {
            t.q = pf::make_v3(at(6), at(7), at(8));
            t.reach = at(9);
            t.neumann = pf::dot(t.q, t.q) > B(0.0f);
            t.rows = !pf::pf_any(t.neumann)    ? Rows::Dirichlet
                     : !pf::pf_any(!t.neumann) ? Rows::Neumann
                                               : Rows::Mixed;
        }
        IB self;
        for (int l = 0; l < W; ++l) {
            self.v[l] = static_cast<std::int32_t>(T[r0 + static_cast<std::size_t>(l)]);
        }
        with_rows(t.rows, [&]<Rows R>() {
            for (std::size_t c = 0; c < s; ++c) {
                const std::size_t j = P[c];
                B a = near_doublet<R>(t, d.panels[j], d.lo[j], self, j);
                for (std::uint32_t w = L.strip_offset[j]; w < L.strip_offset[j + 1]; ++w) {
                    const std::int32_t id = L.strip_of[w];
                    const auto strip = static_cast<std::size_t>(std::abs(id)) - 1;
                    const B om = strip_kernel<R>(t, d.strips[strip], e);
                    a = id > 0 ? a + om : a - om;
                }
                a.store(A + c * ld + r0);
            }
        });
    }
}

// Block b's matrix into A (column-major, ld rows), its panels' rows of the operator restricted to
// them; zero below its size.
void assemble_block(const Data& d, const BlockLayout& L, std::size_t b, float* A) {
    const std::uint32_t* P = L.panel.data() + L.offset[b];
    const std::size_t s = L.offset[b + 1] - L.offset[b], ld = Factors::rows(s);
    std::vector<std::uint32_t> T(P, P + s);
    T.resize(ld, P[s - 1]);
    block_rows(d, L, P, s, T.data(), ld, false, A, ld);
    // The potentials trailing edges' rows add, each evaluated once.
    T.clear();
    for (std::size_t r = 0; r < s; ++r) {
        d.each_potential(
            P[r], [&](std::size_t t, double) { T.push_back(static_cast<std::uint32_t>(t)); });
    }
    if (!T.empty()) {
        std::ranges::sort(T);
        T.erase(std::ranges::unique(T).begin(), T.end());
        const std::size_t count = T.size(), pad = Factors::rows(count);
        T.resize(pad, T.back());
        std::vector<float> potential(pad * s);
        block_rows(d, L, P, s, T.data(), pad, true, potential.data(), pad);
        for (std::size_t r = 0; r < s; ++r) {
            d.each_potential(P[r], [&](std::size_t t, double weight) {
                const auto at = static_cast<std::size_t>(
                    std::lower_bound(T.begin(), T.begin() + static_cast<std::ptrdiff_t>(count), t) -
                    T.begin());
                for (std::size_t c = 0; c < s; ++c) {
                    A[c * ld + r] += static_cast<float>(weight) * potential[c * pad + at];
                }
            });
        }
    }
    for (std::size_t c = 0; c < s; ++c) {
        std::fill(A + c * ld + s, A + (c + 1) * ld, 0.0f);
    }
}

// A[r, c) -= L U over rows [r0, ld) and columns [c0, c0 + C), for the panel's columns of L and
// rows of U [k0, k1): RB batches of rows by C columns in registers.
template <int RB, int C>
void update_tile(float* A, std::size_t ld, std::size_t k0, std::size_t k1, std::size_t r,
                 std::size_t c0) {
    B acc[RB][C];
    for (int i = 0; i < RB; ++i) {
        for (int j = 0; j < C; ++j) {
            acc[i][j] = B::load(A + (c0 + j) * ld + r + i * W);
        }
    }
    for (std::size_t k = k0; k < k1; ++k) {
        B l[RB];
        for (int i = 0; i < RB; ++i) {
            l[i] = B::load(A + k * ld + r + i * W);
        }
        for (int j = 0; j < C; ++j) {
            const B u(A[(c0 + j) * ld + k]);
            for (int i = 0; i < RB; ++i) {
                acc[i][j] = acc[i][j] - l[i] * u;
            }
        }
    }
    for (int i = 0; i < RB; ++i) {
        for (int j = 0; j < C; ++j) {
            acc[i][j].store(A + (c0 + j) * ld + r + i * W);
        }
    }
}

template <int C>
void update_columns(float* A, std::size_t ld, std::size_t k0, std::size_t k1, std::size_t c0) {
    std::size_t r = k1;
    for (; r + 2 * W <= ld; r += 2 * W) {
        update_tile<2, C>(A, ld, k0, k1, r, c0);
    }
    for (; r < ld; r += W) {
        update_tile<1, C>(A, ld, k0, k1, r, c0);
    }
}

// LU with partial pivoting of the s x s matrix A (column-major, ld rows, zeros below s), in place,
// right-looking by panels of kRows columns: each panel factored column by column (rows swapped
// whole), its rows of U solved, and the rest updated by the panel's product, a tile at a time.
// Row q of the factors is A's row perm[q].
void factor(float* A, std::size_t s, std::size_t ld, std::uint16_t* perm) {
    for (std::size_t q = 0; q < s; ++q) {
        perm[q] = static_cast<std::uint16_t>(q);
    }
    for (std::size_t k0 = 0; k0 < s; k0 += kRows) {
        const std::size_t k1 = std::min(s, k0 + kRows);
        for (std::size_t k = k0; k < k1; ++k) {
            float* ak = A + k * ld;
            std::size_t p = k;
            for (std::size_t r = k + 1; r < s; ++r) {
                if (std::abs(ak[r]) > std::abs(ak[p])) {
                    p = r;
                }
            }
            if (p != k) {
                for (std::size_t c = 0; c < s; ++c) {
                    std::swap(A[c * ld + k], A[c * ld + p]);
                }
                std::swap(perm[k], perm[p]);
            }
            const float inv = ak[k] != 0.0f ? 1.0f / ak[k] : 0.0f;
            for (std::size_t r = k + 1; r < ld; ++r) {
                ak[r] *= inv;
            }
            for (std::size_t c = k + 1; c < k1; ++c) {
                float* ac = A + c * ld;
                const float u = ac[k];
                for (std::size_t r = k + 1; r < ld; ++r) {
                    ac[r] -= ak[r] * u;
                }
            }
        }
        if (k1 == s) {
            break;
        }
        for (std::size_t c = k1; c < s; ++c) {  // U's rows [k0, k1): L11 is unit lower
            float* ac = A + c * ld;
            for (std::size_t k = k0; k < k1; ++k) {
                const float* ak = A + k * ld;
                for (std::size_t r = k + 1; r < k1; ++r) {
                    ac[r] -= ak[r] * ac[k];
                }
            }
        }
        std::size_t c = k1;
        for (; c + 4 <= s; c += 4) {
            update_columns<4>(A, ld, k0, k1, c);
        }
        for (; c < s; ++c) {
            update_columns<1>(A, ld, k0, k1, c);
        }
    }
}

// Every block assembled and factored where it lies, the largest first (dynamic scheduling then
// ends evenly).
void factor_blocks(const Data& d, Factors& f) {
    const BlockLayout& L = f.layout;
    std::vector<std::uint32_t> by_size(L.blocks());
    for (std::size_t b = 0; b < by_size.size(); ++b) {
        by_size[b] = static_cast<std::uint32_t>(b);
    }
    std::ranges::stable_sort(by_size, [&](std::uint32_t a, std::uint32_t b) {
        return L.offset[a + 1] - L.offset[a] > L.offset[b + 1] - L.offset[b];
    });
    parallel_for_chunks(by_size.size(), 1, [&](std::size_t q0, std::size_t q1) {
        for (std::size_t q = q0; q < q1; ++q) {
            const std::size_t b = by_size[q], s = L.offset[b + 1] - L.offset[b];
            float* A = f.values.get() + f.at[b];
            assemble_block(d, L, b, A);
            factor(A, s, Factors::rows(s), f.perm.data() + L.offset[b]);
        }
    });
}

// x -= A[rows [r0, ld), columns [c0, c1)) x[c0, c1), a batch of rows at a time.
void subtract_columns(const float* A, std::size_t ld, std::size_t c0, std::size_t c1,
                      std::size_t r0, std::size_t r1, float* x) {
    for (std::size_t r = r0; r < r1; r += W) {
        B acc = B::load(x + r);
        for (std::size_t c = c0; c < c1; ++c) {
            acc = acc - B::load(A + c * ld + r) * B(x[c]);
        }
        acc.store(x + r);
    }
}

// Each block's rows of r (its panels' unknowns', an image taking its original's), through its
// factors, kept on its core: in panels of kRows columns, each's triangle then the rows past it.
void solve_blocks(const Data& d, const Factors& f, const double* r, double* z, int k) {
    const BlockLayout& L = f.layout;
    const std::size_t m = d.m;
    parallel_for_chunks(L.blocks(), 1, [&](std::size_t b0, std::size_t b1) {
        std::vector<float> x;
        for (std::size_t b = b0; b < b1; ++b) {
            const std::uint32_t* P = L.panel.data() + L.offset[b];
            const std::uint16_t* pm = f.perm.data() + L.offset[b];
            const std::size_t s = L.offset[b + 1] - L.offset[b], ld = Factors::rows(s);
            const float* A = f.values.get() + f.at[b];
            x.assign(ld, 0.0f);
            for (int q = 0; q < k; ++q) {
                const double* rq = r + static_cast<std::size_t>(q) * m;
                for (std::size_t i = 0; i < s; ++i) {
                    x[i] = static_cast<float>(rq[d.order[P[pm[i]]] % m]);
                }
                // L, unit lower, from the top.
                for (std::size_t c0 = 0; c0 < s; c0 += kRows) {
                    const std::size_t c1 = std::min(s, c0 + kRows);
                    for (std::size_t c = c0; c < c1; ++c) {
                        for (std::size_t i = c + 1; i < c1; ++i) {
                            x[i] -= A[c * ld + i] * x[c];
                        }
                    }
                    subtract_columns(A, ld, c0, c1, c0 + kRows, ld, x.data());
                }
                // U, from the bottom.
                for (std::size_t c0 = (s - 1) / kRows * kRows;; c0 -= kRows) {
                    const std::size_t c1 = std::min(s, c0 + kRows);
                    for (std::size_t c = c1; c-- > c0;) {
                        x[c] /= A[c * ld + c];
                        for (std::size_t i = c0; i < c; ++i) {
                            x[i] -= A[c * ld + i] * x[c];
                        }
                    }
                    subtract_columns(A, ld, c0, c1, 0, c0, x.data());
                    if (c0 == 0) {
                        break;
                    }
                }
                double* zq = z + static_cast<std::size_t>(q) * m;
                for (std::size_t i = 0; i < L.core_size[b]; ++i) {
                    zq[d.order[P[i]]] = x[i];
                }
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
    // NEON is baseline on arm64
    static const Kernels k{"neon",
                           W,
                           apply,
                           source,
                           apply_tree,
                           source_tree,
                           velocity,
                           velocity_tree,
                           factor_blocks,
                           solve_blocks,
                           POTFLOW_CAT(adjoint_kernels_, POTFLOW_ISA),
                           POTFLOW_CAT(shape_kernels_, POTFLOW_ISA)};
#else
    static const Kernels k{POTFLOW_STR(POTFLOW_ISA),
                           W,
                           apply,
                           source,
                           apply_tree,
                           source_tree,
                           velocity,
                           velocity_tree,
                           factor_blocks,
                           solve_blocks,
                           POTFLOW_CAT(adjoint_kernels_, POTFLOW_ISA),
                           POTFLOW_CAT(shape_kernels_, POTFLOW_ISA)};
#endif
    return k;
}

}  // namespace potflow::detail::cpu
