// Metal compute kernels. At build time this file is appended to the shared kernel headers
// (src/kernels/*.hpp, local includes stripped) and the result is compiled at run time.
//
// One thread per target point and split of the source panels; every thread of a SIMD-group reads
// the same source panel at the same time, so the reads broadcast. Partial sums over tiles of panels
// are float and are added into a float-float accumulator, since Apple GPUs have no double
// precision.

using pf::V3;
using pf::make_v3;

struct PanelRecord {
    float v0[3], v1[3], v2[3];
    float area[3];
    float c[3];
    float far2;
};

struct StripRecord {
    float a[3], b[3];
};

struct Params {
    uint n;        // source panels
    uint npad;     // targets (padded)
    uint strips;   // wake strips
    uint m;        // field points (velocity)
    float dir[3];  // wake direction
    uint nodes;    // treecode clusters
};

constant uint K [[function_constant(0)]];  // right-hand sides per pass
constant constexpr uint kMaxK = 6;
constant constexpr uint kTile = 256;
constant constexpr float kTwoPi = 6.283185307179586f;

inline V3<float> v3(const device float* p) { return make_v3(p[0], p[1], p[2]); }
inline V3<float> v3(constant float* p) { return make_v3(p[0], p[1], p[2]); }

// Adds b to the float-float number a (hi, lo) with Knuth's TwoSum.
inline float2 add_ff(float2 a, float b) {
    const float s = a.x + b;
    const float bb = s - a.x;
    const float err = (a.x - (s - bb)) + (b - bb);
    return float2(s, a.y + err);
}

// The source panels' far-field data, tiled through threadgroup memory: each thread group loads
// kGroup panels once and all its threads read them from there. Vertices, needed only for near
// pairs, are read from device memory.
constant constexpr uint kGroup = 256;

// Panels [jb, je) of split p of P (grid y), with je - jb a multiple of kGroup except at the end.
inline uint2 split_range(uint n, uint p, uint P) {
    const uint chunk = (n + P - 1) / P;
    const uint jb = metal::min(n, p * chunk);
    return uint2(jb, metal::min(n, jb + chunk));
}

// Tiles of source panels in threadgroup memory: (centroid, far2), (per-panel vector, strength 0)
// and the other strengths four to a float4.
constant constexpr uint kQuads = 2;  // strengths 1..kMaxK-1

struct Tile {
    float4 c[kGroup];
    float4 w[kGroup];
    float4 s[kQuads][kGroup];
};

// Stages panels [j0, j0 + cnt) with per-panel vector w and strengths s (K x n).
inline void stage(threadgroup Tile& tile, uint lid, uint j0, uint cnt, uint n,
                  device const PanelRecord* panels, device const float* s, float3 w) {
    if (lid < cnt) {
        const device PanelRecord& q = panels[j0 + lid];
        tile.c[lid] = float4(q.c[0], q.c[1], q.c[2], q.far2);
        tile.w[lid] = float4(w, s[j0 + lid]);
        for (uint g = 0; g < kQuads && 4 * g + 1 < K; ++g) {
            float4 v = float4(0.0f);
            for (uint u = 0; u < 4; ++u) {
                if (4 * g + 1 + u < K) {
                    v[u] = s[(4 * g + 1 + u) * n + j0 + lid];
                }
            }
            tile.s[g][lid] = v;
        }
    }
}

// part[c] += k * strength c of tile panel q.
inline void accumulate(thread float* part, float k, threadgroup const Tile& tile, uint q) {
    part[0] = metal::fma(k, tile.w[q].w, part[0]);
    for (uint g = 0; g < kQuads && 4 * g + 1 < K; ++g) {
        const float4 v = tile.s[g][q];
        for (uint u = 0; u < 4; ++u) {
            if (4 * g + 1 + u < K) {
                part[4 * g + 1 + u] = metal::fma(k, v[u], part[4 * g + 1 + u]);
            }
        }
    }
}

// The doublet kernel of tile panel q at target t: the point dipole beyond the near field, where
// the hardware rsqrt's few ulp do not matter next to the O((size / distance)^2) approximation.
// The SIMD-group vote keeps the common, all-far case free of divergent branches.
inline float doublet(threadgroup const Tile& tile, uint q, uint j, uint i, float3 t,
                     device const PanelRecord* panels) {
    const float4 cf = tile.c[q];
    const float3 a = tile.w[q].xyz;
    const float3 r = t - cf.xyz;
    const float r2 = metal::dot(r, r);
    const float inv = metal::fast::rsqrt(r2);
    float om = metal::dot(a, r) * (inv * inv * inv);
    const bool near = r2 <= cf.w;
    if (metal::simd_any(near)) {
        if (near) {
            const device PanelRecord& p = panels[j];
            om = j == i ? -kTwoPi
                        : pf::solid_angle(make_v3(t.x, t.y, t.z), v3(p.v0), v3(p.v1), v3(p.v2),
                                          make_v3(a.x, a.y, a.z));
        }
    }
    return om;
}

// The source kernel likewise; the tile's per-panel vector holds the area in x.
inline float source(threadgroup const Tile& tile, uint q, uint j, float3 t,
                    device const PanelRecord* panels) {
    const float4 cf = tile.c[q];
    const float area = tile.w[q].x;
    const float3 r = t - cf.xyz;
    const float r2 = metal::dot(r, r);
    float h = area * metal::fast::rsqrt(r2);
    const bool near = r2 <= cf.w;
    if (metal::simd_any(near)) {
        if (near) {
            const device PanelRecord& p = panels[j];
            const V3<float> av = v3(p.area);
            const V3<float> normal = av * (1.0f / area);
            h = pf::source_doublet(make_v3(t.x, t.y, t.z), v3(p.v0), v3(p.v1), v3(p.v2), normal,
                                   av)
                    .source;
        }
    }
    return h;
}

kernel void pf_apply(device const PanelRecord* panels [[buffer(0)]],
                     device const float* tx [[buffer(1)]], device const float* ty [[buffer(2)]],
                     device const float* tz [[buffer(3)]], device const float* s [[buffer(4)]],
                     device const StripRecord* strips [[buffer(5)]],
                     device const float* sw [[buffer(6)]], device float2* y [[buffer(7)]],
                     constant Params& prm [[buffer(8)]], uint2 gid [[thread_position_in_grid]],
                     uint lid [[thread_index_in_threadgroup]],
                     uint2 groups [[threadgroups_per_grid]]) {
    threadgroup Tile tile;
    const uint i = gid.x, p = gid.y, P = groups.y;
    const float3 t = float3(tx[i], ty[i], tz[i]);
    const uint2 range = split_range(prm.n, p, P);
    float2 acc[kMaxK];
    float part[kMaxK];
    for (uint c = 0; c < K; ++c) {
        acc[c] = float2(0.0f);
    }
    for (uint j0 = range.x; j0 < range.y; j0 += kGroup) {
        const uint cnt = metal::min(kGroup, range.y - j0);
        const device PanelRecord& q = panels[metal::min(j0 + lid, prm.n - 1)];
        stage(tile, lid, j0, cnt, prm.n, panels, s, float3(q.area[0], q.area[1], q.area[2]));
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        if (cnt == kGroup) {
#pragma unroll(4)
            for (uint q = 0; q < kGroup; ++q) {
                accumulate(part, doublet(tile, q, j0 + q, i, t, panels), tile, q);
            }
        } else {
            for (uint q = 0; q < cnt; ++q) {
                accumulate(part, doublet(tile, q, j0 + q, i, t, panels), tile, q);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (p == 0 && prm.strips > 0) {
        const V3<float> tv = make_v3(t.x, t.y, t.z), e = v3(prm.dir);
        for (uint c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        for (uint w = 0; w < prm.strips; ++w) {
            const float om = pf::solid_angle_strip(tv, v3(strips[w].a), v3(strips[w].b), e);
            for (uint c = 0; c < K; ++c) {
                part[c] = metal::fma(om, sw[c * prm.strips + w], part[c]);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
    }
    for (uint c = 0; c < K; ++c) {
        y[(p * K + c) * prm.npad + i] = acc[c];
    }
}

kernel void pf_source(device const PanelRecord* panels [[buffer(0)]],
                      device const float* tx [[buffer(1)]], device const float* ty [[buffer(2)]],
                      device const float* tz [[buffer(3)]], device const float* sigma [[buffer(4)]],
                      device float2* b [[buffer(7)]], constant Params& prm [[buffer(8)]],
                      uint2 gid [[thread_position_in_grid]],
                      uint lid [[thread_index_in_threadgroup]],
                      uint2 groups [[threadgroups_per_grid]]) {
    threadgroup Tile tile;
    const uint i = gid.x, p = gid.y, P = groups.y;
    const float3 t = float3(tx[i], ty[i], tz[i]);
    const uint2 range = split_range(prm.n, p, P);
    float2 acc[kMaxK];
    float part[kMaxK];
    for (uint c = 0; c < K; ++c) {
        acc[c] = float2(0.0f);
    }
    for (uint j0 = range.x; j0 < range.y; j0 += kGroup) {
        const uint cnt = metal::min(kGroup, range.y - j0);
        const device PanelRecord& q = panels[metal::min(j0 + lid, prm.n - 1)];
        const float3 a = float3(q.area[0], q.area[1], q.area[2]);
        stage(tile, lid, j0, cnt, prm.n, panels, sigma,
              float3(metal::precise::sqrt(metal::dot(a, a)), 0.0f, 0.0f));
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        if (cnt == kGroup) {
#pragma unroll(4)
            for (uint q = 0; q < kGroup; ++q) {
                accumulate(part, source(tile, q, j0 + q, t, panels), tile, q);
            }
        } else {
            for (uint q = 0; q < cnt; ++q) {
                accumulate(part, source(tile, q, j0 + q, t, panels), tile, q);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    for (uint c = 0; c < K; ++c) {
        b[(p * K + c) * prm.npad + i] = acc[c];
    }
}

// ---- Treecode (see src/backends/treecode.hpp).
//
// One thread per target; the 32 targets of a SIMD-group form one group of the treecode and share
// its interaction lists, so every lane walks the same clusters and panels in step: the reads
// broadcast and the loops do not diverge.
constant constexpr uint kTreeGroup = 32;

struct TreeLists {
    device const float4* centre;  // per cluster: centre, radius
    device const uint* far_offset;
    device const uint* far;
    device const uint* near_offset;
    device const uint* near;      // panel ranges (begin, end)
    device const float* moments;  // (vector, cluster, term)
};

// Adds the expansions of split p of P of group g's far clusters at t into acc, through part every
// kTile clusters. Splits keep the GPU full when there are few groups.
inline void add_clusters(thread float2* acc, thread float* part, TreeLists tl, uint g, uint p,
                         uint P, float3 t, uint nodes) {
    uint count = 0;
    const uint2 fr = split_range(tl.far_offset[g + 1] - tl.far_offset[g], p, P);
    for (uint f = tl.far_offset[g] + fr.x; f < tl.far_offset[g] + fr.y; ++f) {
        const uint a = tl.far[f];
        const float3 r = t - tl.centre[a].xyz;
        const pf::Taylor<float> ak =
            pf::taylor(make_v3(r.x, r.y, r.z), metal::precise::rsqrt(metal::dot(r, r)));
        for (uint c = 0; c < K; ++c) {
            device const float* m = tl.moments + (c * nodes + a) * pf::kExpansionTerms;
            float v = 0.0f;
            for (uint i = 0; i < pf::kExpansionTerms; ++i) {
                v = metal::fma(ak.a[i], m[i], v);
            }
            part[c] += v;
        }
        if (++count == kTile) {
            for (uint c = 0; c < K; ++c) {
                acc[c] = add_ff(acc[c], part[c]);
                part[c] = 0.0f;
            }
            count = 0;
        }
    }
    for (uint c = 0; c < K; ++c) {
        acc[c] = add_ff(acc[c], part[c]);
        part[c] = 0.0f;
    }
}

// The doublet and source kernels of panel j read from device memory, with the same SIMD-group
// vote as the dense kernels.
inline float doublet_at(device const PanelRecord& p, uint j, uint i, float3 t) {
    const float3 a = float3(p.area[0], p.area[1], p.area[2]);
    const float3 r = t - float3(p.c[0], p.c[1], p.c[2]);
    const float r2 = metal::dot(r, r);
    const float inv = metal::fast::rsqrt(r2);
    float om = metal::dot(a, r) * (inv * inv * inv);
    const bool near = r2 <= p.far2;
    if (metal::simd_any(near)) {
        if (near) {
            om = j == i ? -kTwoPi
                        : pf::solid_angle(make_v3(t.x, t.y, t.z), v3(p.v0), v3(p.v1), v3(p.v2),
                                          make_v3(a.x, a.y, a.z));
        }
    }
    return om;
}

inline float source_at(device const PanelRecord& p, float area, float3 t) {
    const float3 r = t - float3(p.c[0], p.c[1], p.c[2]);
    const float r2 = metal::dot(r, r);
    float h = area * metal::fast::rsqrt(r2);
    const bool near = r2 <= p.far2;
    if (metal::simd_any(near)) {
        if (near) {
            const V3<float> av = v3(p.area);
            h = pf::source_doublet(make_v3(t.x, t.y, t.z), v3(p.v0), v3(p.v1), v3(p.v2),
                                   av * (1.0f / area), av)
                    .source;
        }
    }
    return h;
}

// Adds split p of P of group g's near panels into acc: the kernel at(j) of each times strengths
// s (K x n).
template <class At>
inline void add_near(thread float2* acc, thread float* part, TreeLists tl, uint g, uint p, uint P,
                     uint n, device const float* s, At at) {
    uint total = 0;
    for (uint q = tl.near_offset[g]; q < tl.near_offset[g + 1]; q += 2) {
        total += tl.near[q + 1] - tl.near[q];
    }
    const uint2 w = split_range(total, p, P);
    uint seen = 0;
    for (uint q = tl.near_offset[g]; q < tl.near_offset[g + 1] && seen < w.y; q += 2) {
        const uint len = tl.near[q + 1] - tl.near[q];
        const uint jb = tl.near[q] + (w.x > seen ? metal::min(len, w.x - seen) : 0u);
        const uint je = tl.near[q] + metal::min(len, w.y - seen);
        seen += len;
        for (uint j0 = jb; j0 < je; j0 += kTile) {
            const uint j1 = metal::min(je, j0 + kTile);
            for (uint j = j0; j < j1; ++j) {
                const float k = at(j);
                for (uint c = 0; c < K; ++c) {
                    part[c] = metal::fma(k, s[c * n + j], part[c]);
                }
            }
            for (uint c = 0; c < K; ++c) {
                acc[c] = add_ff(acc[c], part[c]);
                part[c] = 0.0f;
            }
        }
    }
}

struct DoubletAt {
    device const PanelRecord* panels;
    uint i;
    float3 t;
    float operator()(uint j) const { return doublet_at(panels[j], j, i, t); }
};

struct SourceAt {
    device const PanelRecord* panels;
    device const float* area;
    float3 t;
    float operator()(uint j) const { return source_at(panels[j], area[j], t); }
};

kernel void pf_apply_tree(device const PanelRecord* panels [[buffer(0)]],
                          device const float* tx [[buffer(1)]],
                          device const float* ty [[buffer(2)]],
                          device const float* tz [[buffer(3)]], device const float* s [[buffer(4)]],
                          device const StripRecord* strips [[buffer(5)]],
                          device const float* sw [[buffer(6)]], device float2* y [[buffer(7)]],
                          constant Params& prm [[buffer(8)]],
                          device const float4* centre [[buffer(9)]],
                          device const uint* far_offset [[buffer(10)]],
                          device const uint* far [[buffer(11)]],
                          device const uint* near_offset [[buffer(12)]],
                          device const uint* near [[buffer(13)]],
                          device const float* moments [[buffer(14)]],
                          uint2 gid [[thread_position_in_grid]],
                          uint2 groups [[threadgroups_per_grid]]) {
    const TreeLists tl{centre, far_offset, far, near_offset, near, moments};
    const uint i = gid.x, p = gid.y, P = groups.y, g = i / kTreeGroup;
    const float3 t = float3(tx[i], ty[i], tz[i]);
    float2 acc[kMaxK];
    float part[kMaxK];
    for (uint c = 0; c < K; ++c) {
        acc[c] = float2(0.0f);
        part[c] = 0.0f;
    }
    add_clusters(acc, part, tl, g, p, P, t, prm.nodes);
    add_near(acc, part, tl, g, p, P, prm.n, s, DoubletAt{panels, i, t});
    if (p == 0 && prm.strips > 0) {
        const V3<float> tv = make_v3(t.x, t.y, t.z), e = v3(prm.dir);
        for (uint w = 0; w < prm.strips; ++w) {
            const float om = pf::solid_angle_strip(tv, v3(strips[w].a), v3(strips[w].b), e);
            for (uint c = 0; c < K; ++c) {
                part[c] = metal::fma(om, sw[c * prm.strips + w], part[c]);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
    }
    for (uint c = 0; c < K; ++c) {
        y[(p * K + c) * prm.npad + i] = acc[c];
    }
}

kernel void pf_source_tree(device const PanelRecord* panels [[buffer(0)]],
                           device const float* tx [[buffer(1)]],
                           device const float* ty [[buffer(2)]],
                           device const float* tz [[buffer(3)]],
                           device const float* sigma [[buffer(4)]],
                           device const float* area [[buffer(5)]], device float2* b [[buffer(7)]],
                           constant Params& prm [[buffer(8)]],
                           device const float4* centre [[buffer(9)]],
                           device const uint* far_offset [[buffer(10)]],
                           device const uint* far [[buffer(11)]],
                           device const uint* near_offset [[buffer(12)]],
                           device const uint* near [[buffer(13)]],
                           device const float* moments [[buffer(14)]],
                           uint2 gid [[thread_position_in_grid]],
                           uint2 groups [[threadgroups_per_grid]]) {
    const TreeLists tl{centre, far_offset, far, near_offset, near, moments};
    const uint i = gid.x, p = gid.y, P = groups.y, g = i / kTreeGroup;
    const float3 t = float3(tx[i], ty[i], tz[i]);
    float2 acc[kMaxK];
    float part[kMaxK];
    for (uint c = 0; c < K; ++c) {
        acc[c] = float2(0.0f);
        part[c] = 0.0f;
    }
    add_clusters(acc, part, tl, g, p, P, t, prm.nodes);
    add_near(acc, part, tl, g, p, P, prm.n, sigma, SourceAt{panels, area, t});
    for (uint c = 0; c < K; ++c) {
        b[(p * K + c) * prm.npad + i] = acc[c];
    }
}

// ---- The treecode's upward pass: moments (vector, cluster, term) of k strength vectors s (k x n).

struct MomentParams {
    uint count;  // leaves, or nodes in the level
    uint n;
    uint nodes;
    uint k;
    uint doublet;
};

inline pf::Moments<float> load_moments(device const float* p) {
    pf::Moments<float> m;
    for (uint i = 0; i < pf::kExpansionTerms; ++i) {
        m.m[i] = p[i];
    }
    return m;
}

inline void store_moments(device float* p, pf::Moments<float> m) {
    for (uint i = 0; i < pf::kExpansionTerms; ++i) {
        p[i] = m.m[i];
    }
}

// The leaves' moments from their panels' integrals of h^k (basis, n x terms): one thread per leaf
// and vector.
kernel void pf_leaf_moments(device const uint* leaves [[buffer(0)]],
                            device const uint2* range [[buffer(1)]],
                            device const float* basis [[buffer(2)]],
                            device const PanelRecord* panels [[buffer(3)]],
                            device const float* area [[buffer(4)]],
                            device const float* s [[buffer(5)]],
                            device float* moments [[buffer(6)]],
                            constant MomentParams& mp [[buffer(7)]],
                            uint idx [[thread_position_in_grid]]) {
    if (idx >= mp.count * mp.k) {
        return;
    }
    const uint q = idx / mp.k, c = idx % mp.k, a = leaves[q];
    const uint2 r = range[q];
    pf::Moments<float> acc;
    for (uint i = 0; i < pf::kExpansionTerms; ++i) {
        acc.m[i] = 0.0f;
    }
    for (uint j = r.x; j < r.y; ++j) {
        pf::Moments<float> layer = load_moments(basis + j * pf::kExpansionTerms);
        if (mp.doublet != 0) {
            const float inv = 1.0f / area[j];
            device const PanelRecord& p = panels[j];
            layer = pf::doublet_moments(make_v3(p.area[0] * inv, p.area[1] * inv, p.area[2] * inv),
                                        layer);
        }
        const float sj = s[c * mp.n + j];
        for (uint i = 0; i < pf::kExpansionTerms; ++i) {
            acc.m[i] = metal::fma(sj, layer.m[i], acc.m[i]);
        }
    }
    store_moments(moments + (c * mp.nodes + a) * pf::kExpansionTerms, acc);
}

// Adds child b's moments (vector c), moved to centre ca, into sum.
inline void add_shifted(thread pf::Moments<float>& sum, device const float* moments,
                        device const float4* centre, float4 ca, int b, uint c, uint nodes) {
    const float4 cb = centre[b];
    device const float* mb = moments + (c * nodes + uint(b)) * pf::kExpansionTerms;
    const pf::Moments<float> r =
        pf::shift_moments(make_v3(cb.x - ca.x, cb.y - ca.y, cb.z - ca.z), load_moments(mb));
    for (uint i = 0; i < pf::kExpansionTerms; ++i) {
        sum.m[i] += r.m[i];
    }
}

// One level of internal nodes from their children's moments: one thread per node and vector.
kernel void pf_shift_moments(device const uint* level [[buffer(0)]],
                             device const int* left [[buffer(1)]],
                             device const int* right [[buffer(2)]],
                             device const float4* centre [[buffer(3)]],
                             device float* moments [[buffer(4)]],
                             constant MomentParams& mp [[buffer(5)]],
                             uint idx [[thread_position_in_grid]]) {
    if (idx >= mp.count * mp.k) {
        return;
    }
    const uint q = idx / mp.k, c = idx % mp.k, a = level[q];
    const float4 ca = centre[a];
    pf::Moments<float> sum;
    for (uint i = 0; i < pf::kExpansionTerms; ++i) {
        sum.m[i] = 0.0f;
    }
    add_shifted(sum, moments, centre, ca, left[a], c, mp.nodes);
    add_shifted(sum, moments, centre, ca, right[a], c, mp.nodes);
    store_moments(moments + (c * mp.nodes + a) * pf::kExpansionTerms, sum);
}

// Gradient of the perturbation potential (times 4 pi) at field points, for one solution.
kernel void pf_velocity(device const PanelRecord* panels [[buffer(0)]],
                        device const float* points [[buffer(1)]],
                        device const float* mu [[buffer(2)]], device const float* sigma [[buffer(3)]],
                        device const float* sw [[buffer(4)]],
                        device const StripRecord* strips [[buffer(5)]],
                        device float2* g [[buffer(7)]], constant Params& prm [[buffer(8)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= prm.m) {
        return;
    }
    const V3<float> t = v3(points + 3 * i);
    float2 acc[3] = {float2(0.0f), float2(0.0f), float2(0.0f)};
    for (uint j0 = 0; j0 < prm.n; j0 += kTile) {
        V3<float> part = make_v3(0.0f, 0.0f, 0.0f);
        const uint j1 = metal::min(prm.n, j0 + kTile);
        for (uint j = j0; j < j1; ++j) {
            const device PanelRecord& p = panels[j];
            const V3<float> area = v3(p.area);
            const float a = metal::precise::sqrt(pf::dot(area, area));
            const V3<float> c = v3(p.c);
            const V3<float> r = t - c;
            V3<float> gr;
            if (pf::dot(r, r) <= p.far2) {
                const V3<float> v0 = v3(p.v0), v1 = v3(p.v1), v2 = v3(p.v2);
                const V3<float> normal = area * (1.0f / a);
                const pf::SourceDoublet<float> k = pf::source_doublet(t, v0, v1, v2, normal, area);
                gr = pf::solid_angle_grad(t, v0, v1, v2) * mu[j] - k.source_grad * sigma[j];
            } else {
                gr = pf::solid_angle_grad_far(t, c, area) * mu[j] -
                     pf::source_grad_far(t, c, a) * sigma[j];
            }
            part = part + gr;
        }
        acc[0] = add_ff(acc[0], part.x);
        acc[1] = add_ff(acc[1], part.y);
        acc[2] = add_ff(acc[2], part.z);
    }
    const V3<float> e = v3(prm.dir);
    V3<float> part = make_v3(0.0f, 0.0f, 0.0f);
    for (uint w = 0; w < prm.strips; ++w) {
        part = part + pf::solid_angle_strip_grad(t, v3(strips[w].a), v3(strips[w].b), e) * sw[w];
    }
    acc[0] = add_ff(acc[0], part.x);
    acc[1] = add_ff(acc[1], part.y);
    acc[2] = add_ff(acc[2], part.z);
    g[3 * i] = acc[0];
    g[3 * i + 1] = acc[1];
    g[3 * i + 2] = acc[2];
}
