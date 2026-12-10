// The transposes of the CPU SIMD kernels, for gradients' adjoint solves: z = A^T lambda, S^T
// lambda, and the flow field's transpose. Compiled once per instruction set, as cpu_kernels.cpp.
//
// Each source panel (strip, cluster) gathers over the target batches whose interaction lists hold
// it, evaluating for each batch the kernel the operator evaluates for it, with the same per-batch
// choices (point forms, exact kernels, precise paths): so the transposes are the operators' to
// rounding, and need no atomics. The lists are turned around once per geometry (InverseLists).
#include "backends/cpu/cpu_common.hpp"

namespace potflow::detail::cpu {
namespace {

// A batch's lanes summed in double.
double lanes(B x) {
    double s = 0;
    for (int l = 0; l < W; ++l) {
        s += x[l];
    }
    return s;
}

// The targets [i0, i0 + W)'s weights in k vectors of npad.
template <int K>
struct Weights {
    B w[K];
    Weights(const float* lambda, std::size_t npad, std::size_t i0) {
        for (int c = 0; c < K; ++c) {
            w[c] = B::load(lambda + static_cast<std::size_t>(c) * npad + i0);
        }
    }
};

// The batches (first targets) of the groups listed in [first, last), or every batch.
struct Batches {
    const std::uint32_t* first = nullptr;
    const std::uint32_t* last = nullptr;
    std::size_t base = 0;  // the first group's number (field points' chunks)
    std::size_t all = 0;   // without a list: batches [0, all)

    template <class F>
    void each_group(F&& f) const {
        if (first == nullptr) {
            f(std::size_t{0}, all * W);
            return;
        }
        for (const std::uint32_t* g = first; g != last; ++g) {
            const std::size_t b = (base + *g) * kTreeGroup;
            f(b, b + kTreeGroup);
        }
    }
};

// Panels [j0, j1) of one leaf (at most kLeafSize): z gains sum over the batches' targets of
// lambda K(target, j), K the doublet operator's kernel (else the source's) as the operator takes
// it for the batch.
template <int K, bool Doublet>
void panels_transposed(const Data& d, std::size_t j0, std::size_t j1, const Batches& batches,
                       const float* lambda, double* z) {
    double acc[K][kLeafSize] = {};
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        B part[K][kLeafSize];
        for (int c = 0; c < K; ++c) {
            for (std::size_t j = 0; j < kLeafSize; ++j) {
                part[c][j] = B(0.0f);
            }
        }
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const Targets b = load_targets(d, i0);
            const Weights<K> w(lambda, d.npad, i0);
            with_rows(b.rows, [&]<Rows R>() {
                auto [far, near] = [&] {
                    if constexpr (Doublet) {
                        return doublet_kernels<R>(d, b, i0);
                    } else {
                        return source_kernels<R>(d, b, i0);
                    }
                }();
                for (std::size_t j = j0; j < j1; ++j) {
                    B k;
                    if (far(j, k)) {
                        k = near(j);
                    }
                    for (int c = 0; c < K; ++c) {
                        part[c][j - j0] = part[c][j - j0] + w.w[c] * k;
                    }
                }
            });
        }
        for (int c = 0; c < K; ++c) {
            for (std::size_t j = j0; j < j1; ++j) {
                acc[c][j - j0] += lanes(part[c][j - j0]);
            }
        }
    });
    for (int c = 0; c < K; ++c) {
        for (std::size_t j = j0; j < j1; ++j) {
            z[static_cast<std::size_t>(c) * d.n + j] += acc[c][j - j0];
        }
    }
}

// Strip w: zw gains sum over the batches' targets of lambda times its kernel.
template <int K>
void strip_transposed(const Data& d, std::size_t w, const Batches& batches, const float* lambda,
                      double* zw) {
    const V e = broadcast(d.dir);
    double acc[K] = {};
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        B part[K];
        for (int c = 0; c < K; ++c) {
            part[c] = B(0.0f);
        }
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const Targets b = load_targets(d, i0);
            const Weights<K> wt(lambda, d.npad, i0);
            with_rows(b.rows, [&]<Rows R>() {
                const B om = strip_kernel<R>(b, d.strips[w], e);
                for (int c = 0; c < K; ++c) {
                    part[c] = part[c] + wt.w[c] * om;
                }
            });
        }
        for (int c = 0; c < K; ++c) {
            acc[c] += lanes(part[c]);
        }
    });
    for (int c = 0; c < K; ++c) {
        zw[static_cast<std::size_t>(c) * d.strips.size() + w] += acc[c];
    }
}

// Cluster a (a strip cluster's if Strip): its moments' cotangents L[a] = sum over the batches'
// targets of lambda times its expansion's terms.
template <int K, bool Strip>
void cluster_transposed(const Data& d, const TreeCode& tc, std::size_t a, const Batches& batches,
                        const float* lambda, double* L) {
    const std::size_t nodes = Strip ? tc.strip_nodes : tc.nodes;
    const V f[3] = {broadcast(&tc.frame[0]), broadcast(&tc.frame[3]), broadcast(&tc.frame[6])};
    double acc[K][kTreeTerms] = {};
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        B part[K][kTreeTerms];
        for (int c = 0; c < K; ++c) {
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                part[c][i] = B(0.0f);
            }
        }
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const Targets b = load_targets(d, i0);
            const Weights<K> w(lambda, d.npad, i0);
            with_rows(b.rows, [&]<Rows R>() {
                pf::Taylor<B> ak;
                if constexpr (Strip) {
                    ak = strip_cluster_terms<R>(
                        b, to_frame(f, b.t - broadcast(&tc.strip_center[4 * a])),
                        to_frame(f, b.q));
                } else {
                    ak = cluster_terms<R>(b, b.t - broadcast(&tc.center[4 * a]));
                }
                for (int c = 0; c < K; ++c) {
                    for (std::size_t i = Strip ? 1 : 0; i < kTreeTerms; ++i) {
                        part[c][i] = part[c][i] + w.w[c] * ak.a[i];
                    }
                }
            });
        }
        for (int c = 0; c < K; ++c) {
            for (std::size_t i = 0; i < kTreeTerms; ++i) {
                acc[c][i] += lanes(part[c][i]);
            }
        }
    });
    for (int c = 0; c < K; ++c) {
        double* la = L + (static_cast<std::size_t>(c) * nodes + a) * kTreeTerms;
        for (std::size_t i = 0; i < kTreeTerms; ++i) {
            la[i] += acc[c][i];
        }
    }
}

// Every panel against every batch, in chunks of kLeafSize panels.
template <int K, bool Doublet>
void dense_transposed(const Data& d, const float* lambda, double* z) {
    const Batches all{nullptr, nullptr, 0, d.npad / W};
    parallel_for((d.n + kLeafSize - 1) / kLeafSize, [&](std::size_t q) {
        const std::size_t j0 = q * kLeafSize, j1 = std::min(d.n, j0 + kLeafSize);
        panels_transposed<K, Doublet>(d, j0, j1, all, lambda, z);
    });
}

template <int K>
void apply_t_k(const Data& d, const float* lambda, double* z, double* zw) {
    dense_transposed<K, true>(d, lambda, z);
    const Batches all{nullptr, nullptr, 0, d.npad / W};
    parallel_for(d.strips.size(),
                 [&](std::size_t w) { strip_transposed<K>(d, w, all, lambda, zw); });
}

template <int K>
void source_t_k(const Data& d, const float* lambda, double* z) {
    dense_transposed<K, false>(d, lambda, z);
}

// The treecode's: leaves against the groups listing them as near, clusters against those listing
// them as far.
template <int K, bool Doublet>
void tree_transposed(const Data& d, const TreeCode& tc, const InverseLists& v,
                     const float* lambda, double* z, double* L) {
    parallel_for(v.leaf.size(), [&](std::size_t q) {
        const KdTree::Node& nd = d.tree[v.leaf[q]];
        const Batches b{v.near.data() + v.near_offset[q], v.near.data() + v.near_offset[q + 1]};
        panels_transposed<K, Doublet>(d, nd.begin, nd.end, b, lambda, z);
    });
    parallel_for(tc.nodes, [&](std::size_t a) {
        const Batches b{v.far.data() + v.far_offset[a], v.far.data() + v.far_offset[a + 1]};
        cluster_transposed<K, false>(d, tc, a, b, lambda, L);
    });
}

template <int K>
void apply_tree_t_k(const Data& d, const TreeCode& tc, const InverseLists& v, const float* lambda,
                    double* z, double* zw, double* L, double* SL) {
    tree_transposed<K, true>(d, tc, v, lambda, z, L);
    if (tc.strip_nodes == 0) {
        return;
    }
    parallel_for(d.strips.size(), [&](std::size_t w) {
        const Batches b{v.strip_near.data() + v.strip_near_offset[w],
                        v.strip_near.data() + v.strip_near_offset[w + 1]};
        strip_transposed<K>(d, w, b, lambda, zw);
    });
    parallel_for(tc.strip_nodes, [&](std::size_t a) {
        const Batches b{v.strip_far.data() + v.strip_far_offset[a],
                        v.strip_far.data() + v.strip_far_offset[a + 1]};
        cluster_transposed<K, true>(d, tc, a, b, lambda, SL);
    });
}

template <int K>
void source_tree_t_k(const Data& d, const TreeCode& tc, const InverseLists& v,
                     const float* lambda, double* z, double* L) {
    tree_transposed<K, false>(d, tc, v, lambda, z, L);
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
struct ApplyT {
    static void run(const Data& d, const float* l, double* z, double* zw) {
        apply_t_k<K>(d, l, z, zw);
    }
};
template <int K>
struct SourceT {
    static void run(const Data& d, const float* l, double* z) { source_t_k<K>(d, l, z); }
};
template <int K>
struct ApplyTreeT {
    static void run(const Data& d, const TreeCode* tc, const InverseLists* v, const float* l,
                    double* z, double* zw, double* L, double* SL) {
        apply_tree_t_k<K>(d, *tc, *v, l, z, zw, L, SL);
    }
};
template <int K>
struct SourceTreeT {
    static void run(const Data& d, const TreeCode* tc, const InverseLists* v, const float* l,
                    double* z, double* L) {
        source_tree_t_k<K>(d, *tc, *v, l, z, L);
    }
};

// Up to six vectors at a time, as the operators take them.
template <class F>
void by_six(int k, F&& f) {
    for (int done = 0; done < k; done += 6) {
        f(std::min(6, k - done), static_cast<std::size_t>(done));
    }
}

void apply_t(const Data& d, const float* lambda, double* z, double* zw, int k) {
    by_six(k, [&](int kk, std::size_t off) {
        dispatch_k<ApplyT>(kk, d, lambda + off * d.npad, z + off * d.n,
                           zw + off * d.strips.size());
    });
}

void source_t(const Data& d, const float* lambda, double* z, int k) {
    by_six(k, [&](int kk, std::size_t off) {
        dispatch_k<SourceT>(kk, d, lambda + off * d.npad, z + off * d.n);
    });
}

void apply_tree_t(const Data& d, const TreeCode& tc, const InverseLists& v, const float* lambda,
                  double* z, double* zw, double* L, double* SL, int k) {
    by_six(k, [&](int kk, std::size_t off) {
        dispatch_k<ApplyTreeT>(kk, d, &tc, &v, lambda + off * d.npad, z + off * d.n,
                               zw + off * d.strips.size(), L + off * tc.nodes * kTreeTerms,
                               SL + off * tc.strip_nodes * kTreeTerms);
    });
}

void source_tree_t(const Data& d, const TreeCode& tc, const InverseLists& v, const float* lambda,
                   double* z, double* L, int k) {
    by_six(k, [&](int kk, std::size_t off) {
        dispatch_k<SourceTreeT>(kk, d, &tc, &v, lambda + off * d.npad, z + off * d.n,
                                L + off * tc.nodes * kTreeTerms);
    });
}

// ---- The flow field's transposes -----------------------------------------------------------

// Field points as velocity's kernels take them: x, y, z, then their rounding errors, mpad each,
// and the weights w (3 per point) as floats, mpad each.
struct FieldBatch {
    const float* xyz;
    const float* w;
    std::size_t mpad;
    [[nodiscard]] V t(std::size_t i0) const {
        return pf::make_v3(B::load(xyz + i0), B::load(xyz + mpad + i0),
                           B::load(xyz + 2 * mpad + i0));
    }
    [[nodiscard]] V tl(std::size_t i0) const {
        return pf::make_v3(B::load(xyz + 3 * mpad + i0), B::load(xyz + 4 * mpad + i0),
                           B::load(xyz + 5 * mpad + i0));
    }
    [[nodiscard]] V weight(std::size_t i0) const {
        return pf::make_v3(B::load(w + i0), B::load(w + mpad + i0), B::load(w + 2 * mpad + i0));
    }
};

// Panels [j0, j1): z_mu and z_sigma gain the weighted gradients of their doublets and sources.
void panels_velocity_t(const Data& d, std::size_t j0, std::size_t j1, const Batches& batches,
                       const FieldBatch& p, double* z_mu, double* z_sigma) {
    double acc[2][kLeafSize] = {};
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        B part[2][kLeafSize];
        for (std::size_t j = 0; j < kLeafSize; ++j) {
            part[0][j] = part[1][j] = B(0.0f);
        }
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const V t = p.t(i0), tl = p.tl(i0), w = p.weight(i0);
            for (std::size_t j = j0; j < j1; ++j) {
                const VelocityKernels k = panel_velocity_kernels(d, j, t, tl);
                part[0][j - j0] = part[0][j - j0] + pf::dot(w, k.doublet);
                part[1][j - j0] = part[1][j - j0] + pf::dot(w, k.source);
            }
        }
        for (std::size_t j = j0; j < j1; ++j) {
            acc[0][j - j0] += lanes(part[0][j - j0]);
            acc[1][j - j0] += lanes(part[1][j - j0]);
        }
    });
    for (std::size_t j = j0; j < j1; ++j) {
        z_mu[j] += acc[0][j - j0];
        z_sigma[j] -= acc[1][j - j0];
    }
}

void strip_velocity_t(const Data& d, std::size_t w, const Batches& batches, const FieldBatch& p,
                      double* zw) {
    const StripRecord& st = d.strips[w];
    const V e = broadcast(d.dir);
    double acc = 0;
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        B part(0.0f);
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const V t = p.t(i0), tl = p.tl(i0);
            const V da = (broadcast(st.a) - t) + (broadcast(st.a_lo) - tl);
            const V g = pf::solid_angle_strip_grad_r(da, broadcast(st.l), e);
            part = part + pf::dot(p.weight(i0), g);
        }
        acc += lanes(part);
    });
    zw[w] += acc;
}

// Cluster a's (a strip cluster's if Strip) moments' cotangents: the weighted gradients of its
// expansion's terms.
template <bool Strip>
void cluster_velocity_t(const TreeCode& tc, std::size_t a, const Batches& batches,
                        const FieldBatch& p, double* L) {
    const V f[3] = {broadcast(&tc.frame[0]), broadcast(&tc.frame[3]), broadcast(&tc.frame[6])};
    double acc[kTreeTerms] = {};
    batches.each_group([&](std::size_t i_begin, std::size_t i_end) {
        B part[kTreeTerms];
        for (std::size_t i = 0; i < kTreeTerms; ++i) {
            part[i] = B(0.0f);
        }
        for (std::size_t i0 = i_begin; i0 < i_end; i0 += W) {
            const V t = p.t(i0), w = p.weight(i0);
            pf::Taylor<B> ak;
            if constexpr (Strip) {
                const V r = to_frame(f, t - broadcast(&tc.strip_center[4 * a]));
                ak = pf::strip_taylor_derivative(r, pf::pf_rsqrt(pf::dot(r, r)), to_frame(f, w));
            } else {
                const V r = t - broadcast(&tc.center[4 * a]);
                ak = pf::taylor_derivative(r, pf::pf_rsqrt(pf::dot(r, r)), w);
            }
            for (std::size_t i = Strip ? 1 : 0; i < kTreeTerms; ++i) {
                part[i] = part[i] + ak.a[i];
            }
        }
        for (std::size_t i = 0; i < kTreeTerms; ++i) {
            acc[i] += lanes(part[i]);
        }
    });
    double* la = L + a * kTreeTerms;
    for (std::size_t i = 0; i < kTreeTerms; ++i) {
        la[i] += acc[i];
    }
}

void velocity_t(const Data& d, const float* points, std::size_t m, const double* w, double* z_mu,
                double* z_sigma, double* zw) {
    const std::size_t mpad = (m + W - 1) / W * W;
    std::vector<float> xyz(6 * mpad), wf(3 * mpad, 0.0f);
    for (std::size_t i = 0; i < mpad; ++i) {
        const float* q = points + 6 * std::min(i, m - 1);
        for (std::size_t c = 0; c < 6; ++c) {
            xyz[c * mpad + i] = q[c];
        }
        for (std::size_t c = 0; c < 3 && i < m; ++c) {
            wf[c * mpad + i] = static_cast<float>(w[3 * i + c]);
        }
    }
    const FieldBatch p{xyz.data(), wf.data(), mpad};
    const Batches all{nullptr, nullptr, 0, mpad / W};
    parallel_for((d.n + kLeafSize - 1) / kLeafSize, [&](std::size_t q) {
        const std::size_t j0 = q * kLeafSize, j1 = std::min(d.n, j0 + kLeafSize);
        panels_velocity_t(d, j0, j1, all, p, z_mu, z_sigma);
    });
    parallel_for(d.strips.size(), [&](std::size_t s) { strip_velocity_t(d, s, all, p, zw); });
}

void velocity_tree_t(const Data& d, const TreeCode& tc, const FieldPoints& fp,
                     const InverseLists& v, std::size_t g0, std::size_t g1, const double* w,
                     double* z_mu, double* z_sigma, double* zw, double* L, double* SL) {
    // The chunk's weights, as floats beside its points.
    const std::size_t count = (g1 - g0) * kTreeGroup, first = g0 * kTreeGroup;
    std::vector<float> xyz(6 * count), wf(3 * count);
    for (std::size_t c = 0; c < 6; ++c) {
        std::copy_n(fp.xyz + c * fp.mpad + first, count, xyz.data() + c * count);
    }
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            wf[c * count + i] = static_cast<float>(w[3 * i + c]);
        }
    }
    const FieldBatch p{xyz.data(), wf.data(), count};
    // Groups' numbers are the chunk's, from 0.
    parallel_for(v.leaf.size(), [&](std::size_t q) {
        const KdTree::Node& nd = d.tree[v.leaf[q]];
        const Batches b{v.near.data() + v.near_offset[q], v.near.data() + v.near_offset[q + 1]};
        panels_velocity_t(d, nd.begin, nd.end, b, p, z_mu, z_sigma);
    });
    parallel_for(tc.nodes, [&](std::size_t a) {
        const Batches b{v.far.data() + v.far_offset[a], v.far.data() + v.far_offset[a + 1]};
        cluster_velocity_t<false>(tc, a, b, p, L);
    });
    if (tc.strip_nodes == 0) {
        return;
    }
    parallel_for(d.strips.size(), [&](std::size_t s) {
        const Batches b{v.strip_near.data() + v.strip_near_offset[s],
                        v.strip_near.data() + v.strip_near_offset[s + 1]};
        strip_velocity_t(d, s, b, p, zw);
    });
    parallel_for(tc.strip_nodes, [&](std::size_t a) {
        const Batches b{v.strip_far.data() + v.strip_far_offset[a],
                        v.strip_far.data() + v.strip_far_offset[a + 1]};
        cluster_velocity_t<true>(tc, a, b, p, SL);
    });
}

// ---- The block preconditioner's transpose ---------------------------------------------------

// sum of a[i] x[i] for i < len.
float column_dot(const float* a, const float* x, std::size_t len) {
    B acc(0.0f);
    std::size_t i = 0;
    for (; i + W <= len; i += W) {
        acc = acc + B::load(a + i) * B::load(x + i);
    }
    float sum = 0;
    for (int l = 0; l < W; ++l) {
        sum += acc[l];
    }
    for (; i < len; ++i) {
        sum += a[i] * x[i];
    }
    return sum;
}

// solve_blocks keeps R_b U_b^-1 L_b^-1 P_b of each block b's rows of r (R_b its core rows, P_b
// its pivots); the transpose takes each block's core rows of r through U_b^-T and L_b^-T, whose
// rows are the factors' columns, and back through the pivots.
void solve_blocks_t(const Data& d, const BlockFactors& f, const double* r, double* buf, int k) {
    const BlockLayout& L = f.layout;
    const std::size_t m = d.m, total = L.panel.size();
    parallel_for(L.blocks(), [&](std::size_t b) {
        const std::uint32_t* P = L.panel.data() + L.offset[b];
        const std::uint16_t* pm = f.perm.data() + L.offset[b];
        const std::size_t s = L.offset[b + 1] - L.offset[b], ld = BlockFactors::rows(s);
        const float* A = f.values.get() + f.at[b];
        std::vector<float> x(s);
        for (int q = 0; q < k; ++q) {
            const double* rq = r + static_cast<std::size_t>(q) * m;
            std::fill(x.begin(), x.end(), 0.0f);
            for (std::size_t i = 0; i < L.core_size[b]; ++i) {
                x[i] = static_cast<float>(rq[d.order[P[i]]]);
            }
            for (std::size_t c = 0; c < s; ++c) {  // U^T, from the top
                x[c] = (x[c] - column_dot(A + c * ld, x.data(), c)) / A[c * ld + c];
            }
            for (std::size_t c = s; c-- > 0;) {  // L^T, unit, from the bottom
                x[c] -= column_dot(A + c * ld + c + 1, x.data() + c + 1, s - c - 1);
            }
            double* out = buf + static_cast<std::size_t>(q) * total + L.offset[b];
            for (std::size_t i = 0; i < s; ++i) {
                out[pm[i]] = x[i];
            }
        }
    });
}

}  // namespace

#define POTFLOW_CAT2(a, b) a##b
#define POTFLOW_CAT(a, b) POTFLOW_CAT2(a, b)

const AdjointKernels& POTFLOW_CAT(adjoint_kernels_, POTFLOW_ISA)() {
    static const AdjointKernels k{apply_t,    source_t,        apply_tree_t, source_tree_t,
                                  velocity_t, velocity_tree_t, solve_blocks_t};
    return k;
}

}  // namespace potflow::detail::cpu
