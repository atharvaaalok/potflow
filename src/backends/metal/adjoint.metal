// Metal compute kernels for gradients: the operators' transposes and M^-T, compiled after
// kernels.metal (whose definitions they use) in the same source.

// ---- Gradients: the operators' transposes, z = A^T lambda and S^T lambda, and M^-T.
//
// Gathers over the interaction lists turned around (InverseLists): per cluster, leaf, strip and
// strip cluster, the groups of targets whose lists hold it, cut into chunks of a few groups so
// that the work evens out. One SIMD-group takes a chunk, its lanes the targets of each group in
// turn as in the operators' kernels, so that every pair takes the operator's own decisions (near
// or far, exact or point form) and the sums are its transpose to rounding. Each chunk writes its
// partial sums into its own slot, and the slots are added in a fixed order, without atomics.

// A chunk: entries [begin, end) of an item's inverse list, all of whose groups take the plain
// kernels, for their targets' own rows (kind 0) or for the potentials trailing edges' rows add (2:
// PanelData::rows), or all the Neumann rows' (1).
struct Chunk {
    uint item, begin, end, kind;
};

struct AdjointParams {
    uint count;  // chunks
    uint rows;   // lambda's stride
    uint dense;  // the dense operators' source kernel (its area from the area vector)
    uint potentials;  // from a target's row to its potential's
    float frame[9];  // the strips' frame, as Params's
    float dir[3];    // the wake direction
};

constant constexpr uint kLeafSlots = 8;  // kLeafSize: panels per leaf at most
constant constexpr uint kSimdGroups = kGroup / 32;

// The chunk SIMD-group sg of thread group tg takes, or none (the whole SIMD-group returns): past
// the dispatch's chunks, or of the other pipeline's kind.
inline bool chunk(device const Chunk* chunks, constant AdjointParams& prm, uint tg, uint sg,
                  thread Chunk& c, thread uint& slot) {
    slot = tg * kSimdGroups + sg;
    if (slot >= prm.count) {
        return false;
    }
    c = chunks[slot];
    return (c.kind == 1) == kSheets;
}

// Target i's row in lambda for the chunk's kind.
inline uint row(Chunk c, constant AdjointParams& prm, uint i) {
    return c.kind == 2 ? i + prm.potentials : i;
}

// Cluster (or strip cluster, Strips) c.item's adjoint expansion from the chunk's targets: the sum
// of lambda_i times the expansion's terms at target i (their derivatives along q at Neumann
// rows), the transposes of add_clusters and add_strip_tree's far part.
template <bool Strips>
inline void far_t(device const Chunk* chunks, device const uint* list, device const float4* centre,
                  device const float* lambda, device float* out, device const float* tx,
                  device const float* ty, device const float* tz, constant AdjointParams& prm,
                  device const float4* qn, device const float4* tlo, uint tg, uint sg, uint lane) {
    Chunk c;
    uint slot;
    if (!chunk(chunks, prm, tg, sg, c, slot)) {
        return;
    }
    const float3 cc = centre[c.item].xyz;
    const Frame f{float3(prm.frame[0], prm.frame[1], prm.frame[2]),
                  float3(prm.frame[3], prm.frame[4], prm.frame[5]),
                  float3(prm.frame[6], prm.frame[7], prm.frame[8])};
    float acc[kMaxK][pf::kExpansionTerms];
    for (uint v = 0; v < K; ++v) {
        for (uint k = 0; k < pf::kExpansionTerms; ++k) {
            acc[v][k] = 0.0f;
        }
    }
    for (uint e = c.begin; e < c.end; ++e) {
        const uint i = list[e] * 32 + lane;
        const Target t = target(tx, ty, tz, tlo, qn, i);
        const float3 rw = t.t - cc;
        const float inv_r = metal::precise::rsqrt(metal::dot(rw, rw));
        pf::Taylor<float> ak;
        if (Strips) {
            const V3<float> r = f.to(rw);
            ak = t.neumann ? pf::strip_taylor_derivative(r, inv_r, f.to(t.q))
                           : pf::strip_taylor(r, inv_r);
            ak.a[0] = 0.0f;  // no monopole moment
        } else {
            ak = t.neumann ? pf::taylor_derivative(v3(rw), inv_r, v3(t.q))
                           : pf::taylor(v3(rw), inv_r);
        }
        for (uint v = 0; v < K; ++v) {
            const float l = lambda[v * prm.rows + row(c, prm, i)];
            for (uint k = 0; k < pf::kExpansionTerms; ++k) {
                acc[v][k] = metal::fma(l, ak.a[k], acc[v][k]);
            }
        }
    }
    for (uint v = 0; v < K; ++v) {
        for (uint k = 0; k < pf::kExpansionTerms; ++k) {
            const float s = metal::simd_sum(acc[v][k]);
            if (lane == 0) {
                out[(slot * K + v) * pf::kExpansionTerms + k] = s;
            }
        }
    }
}

kernel void pf_far_t(device const Chunk* chunks [[buffer(0)]],
                     device const uint* list [[buffer(1)]],
                     device const float4* centre [[buffer(2)]],
                     device const float* lambda [[buffer(3)]], device float* out [[buffer(4)]],
                     device const float* tx [[buffer(5)]], device const float* ty [[buffer(6)]],
                     device const float* tz [[buffer(7)]],
                     constant AdjointParams& prm [[buffer(8)]],
                     device const float4* qn [[buffer(15)]],
                     device const float4* tlo [[buffer(16)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    far_t<false>(chunks, list, centre, lambda, out, tx, ty, tz, prm, qn, tlo, tg, sg, lane);
}

kernel void pf_strip_far_t(device const Chunk* chunks [[buffer(0)]],
                           device const uint* list [[buffer(1)]],
                           device const float4* centre [[buffer(2)]],
                           device const float* lambda [[buffer(3)]],
                           device float* out [[buffer(4)]], device const float* tx [[buffer(5)]],
                           device const float* ty [[buffer(6)]],
                           device const float* tz [[buffer(7)]],
                           constant AdjointParams& prm [[buffer(8)]],
                           device const float4* qn [[buffer(15)]],
                           device const float4* tlo [[buffer(16)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    far_t<true>(chunks, list, centre, lambda, out, tx, ty, tz, prm, qn, tlo, tg, sg, lane);
}

// far_t's for gradients' shape pass (one vector, K 1): the terms to order p + 1, kExpansionExt a
// slot, those of order p + 1 for the clusters' centres (tree_centres_shape).
template <bool Strips>
inline void far_ext_t(device const Chunk* chunks, device const uint* list,
                      device const float4* centre, device const float* lambda,
                      device float* out, device const float* tx, device const float* ty,
                      device const float* tz, constant AdjointParams& prm,
                      device const float4* qn, device const float4* tlo, uint tg, uint sg,
                      uint lane) {
    Chunk c;
    uint slot;
    if (!chunk(chunks, prm, tg, sg, c, slot)) {
        return;
    }
    const float3 cc = centre[c.item].xyz;
    const Frame f{float3(prm.frame[0], prm.frame[1], prm.frame[2]),
                  float3(prm.frame[3], prm.frame[4], prm.frame[5]),
                  float3(prm.frame[6], prm.frame[7], prm.frame[8])};
    float acc[pf::kExpansionExt];
    for (uint k = 0; k < pf::kExpansionExt; ++k) {
        acc[k] = 0.0f;
    }
    for (uint e = c.begin; e < c.end; ++e) {
        const uint i = list[e] * 32 + lane;
        const Target t = target(tx, ty, tz, tlo, qn, i);
        const float3 rw = t.t - cc;
        const float inv_r = metal::precise::rsqrt(metal::dot(rw, rw));
        pf::TaylorExt<float> ak;
        if (Strips) {
            const V3<float> r = f.to(rw);
            ak = kSheets && t.neumann ? pf::strip_taylor_derivative_ext(r, inv_r, f.to(t.q))
                                      : pf::strip_taylor_ext(r, inv_r);
            ak.a[0] = 0.0f;  // no monopole moment
        } else {
            ak = kSheets && t.neumann ? pf::taylor_derivative_ext(v3(rw), inv_r, v3(t.q))
                                      : pf::taylor_ext(v3(rw), inv_r);
        }
        const float l = lambda[row(c, prm, i)];
        for (uint k = 0; k < pf::kExpansionExt; ++k) {
            acc[k] = metal::fma(l, ak.a[k], acc[k]);
        }
    }
    for (uint k = 0; k < pf::kExpansionExt; ++k) {
        const float s = metal::simd_sum(acc[k]);
        if (lane == 0) {
            out[slot * pf::kExpansionExt + k] = s;
        }
    }
}

kernel void pf_far_ext_t(device const Chunk* chunks [[buffer(0)]],
                         device const uint* list [[buffer(1)]],
                         device const float4* centre [[buffer(2)]],
                         device const float* lambda [[buffer(3)]],
                         device float* out [[buffer(4)]], device const float* tx [[buffer(5)]],
                         device const float* ty [[buffer(6)]],
                         device const float* tz [[buffer(7)]],
                         constant AdjointParams& prm [[buffer(8)]],
                         device const float4* qn [[buffer(15)]],
                         device const float4* tlo [[buffer(16)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    far_ext_t<false>(chunks, list, centre, lambda, out, tx, ty, tz, prm, qn, tlo, tg, sg, lane);
}

kernel void pf_strip_far_ext_t(device const Chunk* chunks [[buffer(0)]],
                               device const uint* list [[buffer(1)]],
                               device const float4* centre [[buffer(2)]],
                               device const float* lambda [[buffer(3)]],
                               device float* out [[buffer(4)]],
                               device const float* tx [[buffer(5)]],
                               device const float* ty [[buffer(6)]],
                               device const float* tz [[buffer(7)]],
                               constant AdjointParams& prm [[buffer(8)]],
                               device const float4* qn [[buffer(15)]],
                               device const float4* tlo [[buffer(16)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    far_ext_t<true>(chunks, list, centre, lambda, out, tx, ty, tz, prm, qn, tlo, tg, sg, lane);
}

// The panels of leaf c.item (range[c.item], at most kLeafSlots): each one's sum over the chunk's
// targets of lambda_i times its kernel there, doublet (Doublet) or source, the transpose of
// add_near (and of the dense operators, whose leaves are runs of panels every group lists).
template <bool Doublet>
inline void near_t(device const Chunk* chunks, device const uint* list, device const uint2* range,
                   device const float* lambda, device float* out, device const float* tx,
                   device const float* ty, device const float* tz, constant AdjointParams& prm,
                   device const PanelRecord* panels, device const PanelLo* lo,
                   device const float* area, device const float4* qn, device const float4* tlo,
                   uint tg, uint sg, uint lane) {
    Chunk c;
    uint slot;
    if (!chunk(chunks, prm, tg, sg, c, slot)) {
        return;
    }
    const uint2 r = range[c.item];
    for (uint j = r.x; j < r.y; ++j) {
        device const PanelRecord& p = panels[j];
        float aj = 0.0f;
        if (!Doublet) {
            const float3 a = float3(p.area[0], p.area[1], p.area[2]);
            aj = prm.dense != 0 ? metal::precise::sqrt(metal::dot(a, a)) : area[j];
        }
        float acc[kMaxK];
        for (uint v = 0; v < K; ++v) {
            acc[v] = 0.0f;
        }
        for (uint e = c.begin; e < c.end; ++e) {
            const uint i = list[e] * 32 + lane;
            const Target t = target(tx, ty, tz, tlo, qn, i);
            const float k = Doublet ? doublet_at(p, lo[j], j, i, t) : source_at(p, aj, j, i, t);
            for (uint v = 0; v < K; ++v) {
                acc[v] = metal::fma(k, lambda[v * prm.rows + row(c, prm, i)], acc[v]);
            }
        }
        for (uint v = 0; v < K; ++v) {
            const float s = metal::simd_sum(acc[v]);
            if (lane == 0) {
                out[(slot * K + v) * kLeafSlots + j - r.x] = s;
            }
        }
    }
}

kernel void pf_near_t(device const Chunk* chunks [[buffer(0)]],
                      device const uint* list [[buffer(1)]],
                      device const uint2* range [[buffer(2)]],
                      device const float* lambda [[buffer(3)]], device float* out [[buffer(4)]],
                      device const float* tx [[buffer(5)]], device const float* ty [[buffer(6)]],
                      device const float* tz [[buffer(7)]],
                      constant AdjointParams& prm [[buffer(8)]],
                      device const PanelRecord* panels [[buffer(9)]],
                      device const PanelLo* lo [[buffer(10)]],
                      device const float* area [[buffer(11)]],
                      device const float4* qn [[buffer(15)]],
                      device const float4* tlo [[buffer(16)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    near_t<true>(chunks, list, range, lambda, out, tx, ty, tz, prm, panels, lo, area, qn, tlo, tg,
                 sg, lane);
}

kernel void pf_near_source_t(device const Chunk* chunks [[buffer(0)]],
                             device const uint* list [[buffer(1)]],
                             device const uint2* range [[buffer(2)]],
                             device const float* lambda [[buffer(3)]],
                             device float* out [[buffer(4)]], device const float* tx [[buffer(5)]],
                             device const float* ty [[buffer(6)]],
                             device const float* tz [[buffer(7)]],
                             constant AdjointParams& prm [[buffer(8)]],
                             device const PanelRecord* panels [[buffer(9)]],
                             device const PanelLo* lo [[buffer(10)]],
                             device const float* area [[buffer(11)]],
                             device const float4* qn [[buffer(15)]],
                             device const float4* tlo [[buffer(16)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    near_t<false>(chunks, list, range, lambda, out, tx, ty, tz, prm, panels, lo, area, qn, tlo, tg,
                  sg, lane);
}

// Strip c.item's sum over the chunk's targets of lambda_i times its kernel there.
kernel void pf_strip_near_t(device const Chunk* chunks [[buffer(0)]],
                            device const uint* list [[buffer(1)]],
                            device const StripRecord* strips [[buffer(2)]],
                            device const float* lambda [[buffer(3)]],
                            device float* out [[buffer(4)]], device const float* tx [[buffer(5)]],
                            device const float* ty [[buffer(6)]],
                            device const float* tz [[buffer(7)]],
                            constant AdjointParams& prm [[buffer(8)]],
                            device const float4* qn [[buffer(15)]],
                            device const float4* tlo [[buffer(16)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    Chunk c;
    uint slot;
    if (!chunk(chunks, prm, tg, sg, c, slot)) {
        return;
    }
    const V3<float> e = v3(prm.dir);
    float acc[kMaxK];
    for (uint v = 0; v < K; ++v) {
        acc[v] = 0.0f;
    }
    for (uint q = c.begin; q < c.end; ++q) {
        const uint i = list[q] * 32 + lane;
        const float om = strip_at(target(tx, ty, tz, tlo, qn, i), strips[c.item], e);
        for (uint v = 0; v < K; ++v) {
            acc[v] = metal::fma(om, lambda[v * prm.rows + row(c, prm, i)], acc[v]);
        }
    }
    for (uint v = 0; v < K; ++v) {
        const float s = metal::simd_sum(acc[v]);
        if (lane == 0) {
            out[slot * K + v] = s;
        }
    }
}

// The clusters' adjoint expansions L (vector, node, term), each the sum of its chunks' slots
// (first[a] to first[a + 1]) in order: one thread per node, vector and term.
kernel void pf_far_sum_t(device const uint* first [[buffer(0)]],
                         device const float* partial [[buffer(1)]], device float* L [[buffer(2)]],
                         constant MomentParams& mp [[buffer(3)]],
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= mp.nodes * mp.k * pf::kExpansionTerms) {
        return;
    }
    const uint k = idx % pf::kExpansionTerms, c = idx / pf::kExpansionTerms % mp.k,
               a = idx / pf::kExpansionTerms / mp.k;
    float s = 0.0f;
    for (uint slot = first[a]; slot < first[a + 1]; ++slot) {
        s += partial[(slot * mp.k + c) * pf::kExpansionTerms + k];
    }
    L[(c * mp.nodes + a) * pf::kExpansionTerms + k] = s;
}

// One level of the downward pass, the transpose of pf_shift_moments: each node's L pushed into
// its children's, moved to their centres. One thread per node and vector.
kernel void pf_push_t(device const uint* level [[buffer(0)]], device const int* left [[buffer(1)]],
                      device const int* right [[buffer(2)]],
                      device const float4* centre [[buffer(3)]], device float* L [[buffer(4)]],
                      constant MomentParams& mp [[buffer(5)]],
                      uint idx [[thread_position_in_grid]]) {
    if (idx >= mp.count * mp.k) {
        return;
    }
    const uint q = idx / mp.k, c = idx % mp.k, a = level[q];
    const float4 ca = centre[a];
    const pf::Moments<float> la = load_moments(L + (c * mp.nodes + a) * pf::kExpansionTerms);
    const int children[2] = {left[a], right[a]};
    for (uint h = 0; h < 2; ++h) {
        const int b = children[h];
        const float4 cb = centre[b];
        device float* lb = L + (c * mp.nodes + uint(b)) * pf::kExpansionTerms;
        const pf::Moments<float> r =
            pf::shift_moments_transposed(make_v3(cb.x - ca.x, cb.y - ca.y, cb.z - ca.z), la);
        for (uint i = 0; i < pf::kExpansionTerms; ++i) {
            lb[i] += r.m[i];
        }
    }
}

// The leaves' panels' shares of their leaf's L, the transpose of pf_leaf_moments: z (vector,
// panel) = L_leaf . the panel's doublet layer's moments (doublet 1) or its source layer's (0).
kernel void pf_leaf_t(device const uint* leaves [[buffer(0)]],
                      device const uint2* range [[buffer(1)]],
                      device const float4* centre [[buffer(2)]],
                      device const PanelRecord* panels [[buffer(3)]],
                      device const float* area [[buffer(4)]], device const float* L [[buffer(5)]],
                      device float* z [[buffer(6)]], constant MomentParams& mp [[buffer(7)]],
                      uint idx [[thread_position_in_grid]]) {
    if (idx >= mp.count * mp.k) {
        return;
    }
    const uint q = idx / mp.k, c = idx % mp.k, a = leaves[q];
    const uint2 r = range[q];
    const float4 cc = centre[a];
    const pf::Moments<float> la = load_moments(L + (c * mp.nodes + a) * pf::kExpansionTerms);
    for (uint j = r.x; j < r.y; ++j) {
        device const PanelRecord& p = panels[j];
        const float aj = area[j];
        pf::Moments<float> layer = pf::panel_integrals(
            make_v3(p.c[0] - cc.x, p.c[1] - cc.y, p.c[2] - cc.z), v3(p.o0), v3(p.o1), v3(p.o2), aj);
        if (mp.doublet != 0) {
            const float inv = 1.0f / aj;
            layer = pf::doublet_moments(make_v3(p.area[0] * inv, p.area[1] * inv, p.area[2] * inv),
                                        layer);
        }
        float s = 0.0f;
        for (uint i = 0; i < pf::kExpansionTerms; ++i) {
            s = metal::fma(la.m[i], layer.m[i], s);
        }
        z[c * mp.n + j] = s;
    }
}

// M^-T of the block preconditioner, the transpose of pf_block_solve: each block's core rows of v
// through U^-T (from the top) and L^-T (unit, from the bottom), whose rows are the factors'
// columns, then back through the pivots into z, a value per block entry (k x the entries), which
// the host adds into each entry's unknown. The diagonal 32 x 32 blocks are solved by the first
// SIMD-group as pf_block_solve's are; the updates below and above them go a column at a time to
// a SIMD-group, whose lanes read the column's rows in the block, contiguous in memory.
kernel void pf_block_solve_t(device const float* v [[buffer(4)]], device float* z [[buffer(7)]],
                             constant Params& prm [[buffer(8)]], constant uint& k [[buffer(9)]],
                             device const uint* order [[buffer(13)]],
                             device const uint* offset [[buffer(18)]],
                             device const uint* panel [[buffer(19)]],
                             device const ulong* matrix [[buffer(20)]],
                             device const float* factors [[buffer(21)]],
                             device const uint* perm [[buffer(22)]],
                             device const uint* core_size [[buffer(25)]],
                             threadgroup float* x [[threadgroup(0)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint blk [[threadgroup_position_in_grid]]) {
    const uint first = offset[blk], s = offset[blk + 1] - first, lane = tid % 32, sg = tid / 32;
    const uint cs = core_size[blk];
    device const float* A = factors + matrix[blk];
    device const uint* P = panel + first;
    device const uint* pm = perm + first;
    for (uint q = tid; q < k * s; q += kGroup) {
        const uint i = q % s;
        x[q] = i < cs ? v[(q / s) * prm.m + order[P[i]]] : 0.0f;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    // U^T, lower triangular: its row c is U's column c, rows 0 to c.
    for (uint c0 = 0; c0 < s; c0 += 32) {
        const uint w = metal::min(32u, s - c0);
        if (tid < 32) {
            const uint r = c0 + metal::min(lane, w - 1);
            float col[32];
            for (uint c = 0; c < 32; ++c) {
                col[c] = c < lane && lane < w ? A[c0 + c + r * s] : 0.0f;
            }
            const float inv = lane < w ? 1.0f / A[r + r * s] : 0.0f;
            for (uint q = 0; q < k; ++q) {
                float xr = x[q * s + r];
                for (ushort c = 0; c < 32; ++c) {
                    if (lane == c) {
                        xr *= inv;
                    }
                    const float xc = metal::simd_shuffle(xr, c);
                    if (lane > c) {
                        xr = metal::fma(-col[c], xc, xr);
                    }
                }
                if (lane < w) {
                    x[q * s + r] = xr;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint c = c0 + w + sg; c < s; c += kSimdGroups) {
            const float u = lane < w ? A[c0 + lane + c * s] : 0.0f;
            for (uint q = 0; q < k; ++q) {
                const float d = metal::simd_sum(u * x[q * s + c0 + metal::min(lane, w - 1)]);
                if (lane == 0) {
                    x[q * s + c] -= d;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    // L^T, unit upper triangular: its row c is L's column c, rows c + 1 on.
    for (uint c0 = (s - 1) / 32 * 32;; c0 -= 32) {
        const uint w = metal::min(32u, s - c0);
        if (tid < 32) {
            const uint r = c0 + metal::min(lane, w - 1);
            float col[32];
            for (uint c = 0; c < 32; ++c) {
                col[c] = c > lane && c < w ? A[c0 + c + r * s] : 0.0f;
            }
            for (uint q = 0; q < k; ++q) {
                float xr = x[q * s + r];
                for (int c = 31; c >= 0; --c) {
                    const float xc = metal::simd_shuffle(xr, ushort(c));
                    if (lane < uint(c)) {
                        xr = metal::fma(-col[c], xc, xr);
                    }
                }
                if (lane < w) {
                    x[q * s + r] = xr;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint c = sg; c < c0; c += kSimdGroups) {
            const float l = lane < w ? A[c0 + lane + c * s] : 0.0f;
            for (uint q = 0; q < k; ++q) {
                const float d = metal::simd_sum(l * x[q * s + c0 + metal::min(lane, w - 1)]);
                if (lane == 0) {
                    x[q * s + c] -= d;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (c0 == 0) {
            break;
        }
    }
    for (uint q = tid; q < k * s; q += kGroup) {
        z[(q / s) * prm.stride + first + pm[q % s]] = x[q];
    }
}
