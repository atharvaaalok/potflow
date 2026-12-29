// Metal compute kernels. At build time this file is appended to the shared kernel headers
// (src/kernels/*.hpp, local includes stripped) and the result is compiled at run time.
//
// One thread per target point and split of the source panels; every thread of a SIMD-group reads
// the same source panel at the same time, so the reads broadcast. Partial sums over tiles of panels
// are float and are added into a float-float accumulator, since Apple GPUs have no double
// precision.
//
// Neumann rows' targets (thin sheets, and closed bodies near trailing edges) take each kernel's
// derivative along their scaled normal q (buffer 15) instead of its value. That code is compiled in
// only for pipelines with function constant 1 set, which the host dispatches over those targets
// alone (they come last), so the others run exactly as before.

using pf::V3;
using pf::make_v3;

struct PanelRecord {
    float c[3];
    float far2;
    float o0[3], o1[3], o2[3];  // vertices relative to c
    float area[3];
};

struct PanelLo {
    float o0[3], o1[3], o2[3];
};

struct StripRecord {
    float a[3], a_lo[3], l[3], l_lo[3], inv_l2;
};

struct Params {
    uint n;        // source panels
    uint npad;     // targets (padded)
    uint strips;   // wake strips
    uint m;        // field points (velocity); unknowns (block solve)
    float dir[3];  // wake direction
    uint nodes;    // treecode clusters
    uint first;    // the dispatch's first target (operators)
    uint out;      // its outputs' offset in buffer 7, splits x K x stride (operators)
    uint stride;   // its targets (operators); field points' arrays (velocity)
    float theta;   // the treecode's opening angle (velocity)
    float frame[9];     // rows u1, u2, e of the strips' frame, where the wake streams along z
    uint strip_nodes;   // strip clusters
    float strip_theta;  // their opening angle (velocity)
    uint row;           // from the dispatch's targets to their rows (gradients' lambda)
    uint trailing_begin, trailing_end;  // trailing edges' rows (sorted panels; block assembly)
};

constant uint K [[function_constant(0)]];  // right-hand sides per pass
constant bool kSheetsSet [[function_constant(1)]];
constant bool kSheets = is_function_constant_defined(kSheetsSet) && kSheetsSet;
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

// A target: its point (t + tl, two floats), and for a thin sheet's (a Neumann row) its scaled
// normal q and the factor on panels' far2 within which it takes their exact kernels
// (src/backends/panel_data.hpp).
struct Target {
    float3 t;
    float3 tl;
    float3 q;
    bool neumann;
    float far_scale;
};

inline Target target(device const float* tx, device const float* ty, device const float* tz,
                     device const float4* tlo, device const float4* q, uint i) {
    Target b;
    b.t = float3(tx[i], ty[i], tz[i]);
    b.tl = tlo[i].xyz;
    b.q = kSheets ? q[i].xyz : float3(0.0f);
    b.neumann = kSheets && metal::any(b.q != 0.0f);
    b.far_scale = b.neumann ? q[i].w : 1.0f;  // kSheetFar2 at thin sheets' targets
    return b;
}

inline V3<float> v3(float3 a) { return make_v3(a.x, a.y, a.z); }
inline float3 f3(const device float* p) { return float3(p[0], p[1], p[2]); }

// A point t + tl relative to panel p's reference point: float keeps its relative precision at the
// panel's scale wherever the panel is.
inline float3 offset(float3 t, float3 tl, device const PanelRecord& p) {
    return (t - f3(p.c)) + tl;
}

// Panel p's vertices relative to points at offset dd from its reference point.
struct Corners {
    V3<float> d0, d1, d2;
};

inline Corners corners(device const PanelRecord& p, float3 dd) {
    Corners k;
    k.d0 = v3(f3(p.o0) - dd);
    k.d1 = v3(f3(p.o1) - dd);
    k.d2 = v3(f3(p.o2) - dd);
    return k;
}

// pf::solid_angle_r's precise path, in float-float: the target's offset from the reference point
// and the vertices' offsets to about 48 bits.
struct Precise {
    float3 t, tl;
    device const PanelRecord* p;
    device const PanelLo* lo;
    float operator()(float omega, bool lane) const {
        if (!lane) {
            return omega;
        }
        const pf::V3F<float> dd = pf::make_v3f(pf::ff_diff(t.x, tl.x, p->c[0], 0.0f),
                                               pf::ff_diff(t.y, tl.y, p->c[1], 0.0f),
                                               pf::ff_diff(t.z, tl.z, p->c[2], 0.0f));
        return pf::solid_angle_ff(dd, pf::make_v3f(v3(f3(p->o0)), v3(f3(lo->o0))),
                                  pf::make_v3f(v3(f3(p->o1)), v3(f3(lo->o1))),
                                  pf::make_v3f(v3(f3(p->o2)), v3(f3(lo->o2))), v3(f3(p->area)));
    }
};

// The point dipole's potential at r from a panel with area vector a, or its derivative along q.
inline float dipole(Target b, float3 a, float3 r, float inv) {
    const float inv3 = inv * inv * inv;
    const float ar = metal::dot(a, r);
    if (b.neumann) {
        return (metal::dot(b.q, a) - 3.0f * ar * metal::dot(b.q, r) * (inv * inv)) * inv3;
    }
    return ar * inv3;
}

// The exact doublet kernel of panel p (j) at a target (i): the solid angle, -2 pi for the panel
// itself seen from inside; at a Neumann target the normal velocity of its vortex ring, finite at
// its own centroid.
inline float near_doublet(Target b, device const PanelRecord& p, device const PanelLo& lo, uint j,
                          uint i) {
    const Corners k = corners(p, offset(b.t, b.tl, p));
    if (b.neumann) {
        return pf::dot(v3(b.q), pf::solid_angle_grad_d(k.d0, k.d1, k.d2));
    }
    if (j == i) {
        return -kTwoPi;
    }
    const Precise precise{b.t, b.tl, &p, &lo};
    return pf::solid_angle_r(k.d0, k.d1, k.d2, metal::precise::sqrt(pf::dot(k.d0, k.d0)),
                             metal::precise::sqrt(pf::dot(k.d1, k.d1)),
                             metal::precise::sqrt(pf::dot(k.d2, k.d2)), v3(f3(p.area)), precise);
}

// A Neumann row's own source takes its limit from inside, 2 pi q.n: in float its centroid lies on
// either side of the panel.
inline float near_source(Target b, device const PanelRecord& p, float area, uint j, uint i) {
    const V3<float> av = v3(f3(p.area));
    const V3<float> normal = av * (1.0f / area);
    const Corners c = corners(p, offset(b.t, b.tl, p));
    const pf::SourceDoublet<float> k = pf::source_doublet_d(c.d0, c.d1, c.d2, normal, av);
    if (b.neumann) {
        return pf::dot(v3(b.q), j == i ? normal * (2.0f * M_PI_F) : k.source_grad);
    }
    return k.source;
}

// A wake strip's kernel at a target: its edge's start relative to the target, and the edge.
inline float strip_at(Target b, device const StripRecord& s, V3<float> e) {
    const V3<float> da = v3((f3(s.a) - b.t) + (f3(s.a_lo) - b.tl));
    const V3<float> l = v3(f3(s.l));
    if (b.neumann) {
        return pf::dot(v3(b.q), pf::solid_angle_strip_grad_r(da, l, e));
    }
    return pf::solid_angle_strip_r(v3(f3(s.a)), v3(f3(s.a_lo)), l, v3(f3(s.l_lo)), s.inv_l2,
                                   v3(b.t), v3(b.tl), e);
}

// The doublet kernel of tile panel q at a target: the point dipole beyond the near field, where
// the hardware rsqrt's few ulp do not matter next to the O((size / distance)^2) approximation.
// The SIMD-group vote keeps the common, all-far case free of divergent branches.
inline float doublet(threadgroup const Tile& tile, uint q, uint j, uint i, Target b,
                     device const PanelRecord* panels, device const PanelLo* lo) {
    const float4 cf = tile.c[q];
    const float3 r = b.t - cf.xyz;
    const float r2 = metal::dot(r, r);
    float om = dipole(b, tile.w[q].xyz, r, metal::fast::rsqrt(r2));
    const bool near = r2 <= cf.w * b.far_scale;
    if (metal::simd_any(near)) {
        if (near) {
            om = near_doublet(b, panels[j], lo[j], j, i);
        }
    }
    return om;
}

// The point source's potential, or its derivative along q.
inline float point_source(Target b, float area, float3 r, float inv) {
    return b.neumann ? -area * metal::dot(b.q, r) * (inv * inv * inv) : area * inv;
}

// The source kernel likewise; the tile's per-panel vector holds the area in x.
inline float source(threadgroup const Tile& tile, uint q, uint j, uint i, Target b,
                    device const PanelRecord* panels) {
    const float4 cf = tile.c[q];
    const float area = tile.w[q].x;
    const float3 r = b.t - cf.xyz;
    const float r2 = metal::dot(r, r);
    float h = point_source(b, area, r, metal::fast::rsqrt(r2));
    const bool near = r2 <= cf.w * b.far_scale;
    if (metal::simd_any(near)) {
        if (near) {
            h = near_source(b, panels[j], area, j, i);
        }
    }
    return h;
}

kernel void pf_apply(device const PanelRecord* panels [[buffer(0)]],
                     device const float* tx [[buffer(1)]], device const float* ty [[buffer(2)]],
                     device const float* tz [[buffer(3)]], device const float* s [[buffer(4)]],
                     device const StripRecord* strips [[buffer(5)]],
                     device const float* sw [[buffer(6)]], device float2* y [[buffer(7)]],
                     constant Params& prm [[buffer(8)]], device const float4* qn [[buffer(15)]],
                     device const float4* tlo [[buffer(16)]],
                     device const PanelLo* lo [[buffer(17)]],
                     uint2 gid [[thread_position_in_grid]],
                     uint lid [[thread_index_in_threadgroup]],
                     uint2 groups [[threadgroups_per_grid]]) {
    threadgroup Tile tile;
    const uint i = gid.x + prm.first, p = gid.y, P = groups.y;
    const Target t = target(tx, ty, tz, tlo, qn, i);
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
                accumulate(part, doublet(tile, q, j0 + q, i, t, panels, lo), tile, q);
            }
        } else {
            for (uint q = 0; q < cnt; ++q) {
                accumulate(part, doublet(tile, q, j0 + q, i, t, panels, lo), tile, q);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (p == 0 && prm.strips > 0) {
        const V3<float> e = v3(prm.dir);
        for (uint c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        for (uint w = 0; w < prm.strips; ++w) {
            const float om = strip_at(t, strips[w], e);
            for (uint c = 0; c < K; ++c) {
                part[c] = metal::fma(om, sw[c * prm.strips + w], part[c]);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
    }
    for (uint c = 0; c < K; ++c) {
        y[prm.out + (p * K + c) * prm.stride + i - prm.first] = acc[c];
    }
}

kernel void pf_source(device const PanelRecord* panels [[buffer(0)]],
                      device const float* tx [[buffer(1)]], device const float* ty [[buffer(2)]],
                      device const float* tz [[buffer(3)]], device const float* sigma [[buffer(4)]],
                      device float2* b [[buffer(7)]], constant Params& prm [[buffer(8)]],
                      device const float4* qn [[buffer(15)]],
                      device const float4* tlo [[buffer(16)]],
                      uint2 gid [[thread_position_in_grid]],
                      uint lid [[thread_index_in_threadgroup]],
                      uint2 groups [[threadgroups_per_grid]]) {
    threadgroup Tile tile;
    const uint i = gid.x + prm.first, p = gid.y, P = groups.y;
    const Target t = target(tx, ty, tz, tlo, qn, i);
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
                accumulate(part, source(tile, q, j0 + q, i, t, panels), tile, q);
            }
        } else {
            for (uint q = 0; q < cnt; ++q) {
                accumulate(part, source(tile, q, j0 + q, i, t, panels), tile, q);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    for (uint c = 0; c < K; ++c) {
        b[prm.out + (p * K + c) * prm.stride + i - prm.first] = acc[c];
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
                         uint P, Target t, uint nodes) {
    uint count = 0;
    const uint2 fr = split_range(tl.far_offset[g + 1] - tl.far_offset[g], p, P);
    for (uint f = tl.far_offset[g] + fr.x; f < tl.far_offset[g] + fr.y; ++f) {
        const uint a = tl.far[f];
        const float3 r = t.t - tl.centre[a].xyz;
        const float inv_r = metal::precise::rsqrt(metal::dot(r, r));
        const pf::Taylor<float> ak = t.neumann ? pf::taylor_derivative(v3(r), inv_r, v3(t.q))
                                               : pf::taylor(v3(r), inv_r);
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
inline float doublet_at(device const PanelRecord& p, device const PanelLo& lo, uint j, uint i,
                       Target t) {
    const float3 r = t.t - float3(p.c[0], p.c[1], p.c[2]);
    const float r2 = metal::dot(r, r);
    float om = dipole(t, float3(p.area[0], p.area[1], p.area[2]), r, metal::fast::rsqrt(r2));
    const bool near = r2 <= p.far2 * t.far_scale;
    if (metal::simd_any(near)) {
        if (near) {
            om = near_doublet(t, p, lo, j, i);
        }
    }
    return om;
}

inline float source_at(device const PanelRecord& p, float area, uint j, uint i, Target t) {
    const float3 r = t.t - float3(p.c[0], p.c[1], p.c[2]);
    const float r2 = metal::dot(r, r);
    float h = point_source(t, area, r, metal::fast::rsqrt(r2));
    const bool near = r2 <= p.far2 * t.far_scale;
    if (metal::simd_any(near)) {
        if (near) {
            h = near_source(t, p, area, j, i);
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
    device const PanelLo* lo;
    uint i;
    Target t;
    float operator()(uint j) const { return doublet_at(panels[j], lo[j], j, i, t); }
};

struct SourceAt {
    device const PanelRecord* panels;
    device const float* area;
    uint i;
    Target t;
    float operator()(uint j) const { return source_at(panels[j], area[j], j, i, t); }
};

// The strips' frame: its rows, and v in it.
struct Frame {
    float3 u1, u2, e;
    V3<float> to(float3 v) const {
        return make_v3(metal::dot(u1, v), metal::dot(u2, v), metal::dot(e, v));
    }
    float3 from(V3<float> v) const { return u1 * v.x + u2 * v.y + e * v.z; }
};

inline Frame frame(constant Params& prm) {
    return Frame{float3(prm.frame[0], prm.frame[1], prm.frame[2]),
                 float3(prm.frame[3], prm.frame[4], prm.frame[5]),
                 float3(prm.frame[6], prm.frame[7], prm.frame[8])};
}

// Adds group g's wake strips at t into acc: its strip clusters' expansions (moments sm, (vector,
// node, term)), values or at Neumann rows derivatives along q, and its near strips directly. sl
// holds, for G groups: far offsets (G + 1), near offsets (G + 1), then the lists, the offsets
// counting from sl.
inline void add_strip_tree(thread float2* acc, thread float* part, device const float4* sc,
                           device const uint* sl, device const float* sm,
                           device const StripRecord* strips, device const float* sw,
                           constant Params& prm, uint g, Target t) {
    const uint groups = prm.npad / kTreeGroup;
    const Frame f = frame(prm);
    const V3<float> q = f.to(t.q);
    for (uint k = sl[g]; k < sl[g + 1]; ++k) {
        const uint a = sl[k];
        const float3 rw = t.t - sc[a].xyz;
        const V3<float> r = f.to(rw);
        const float inv_r = metal::precise::rsqrt(metal::dot(rw, rw));
        const pf::Taylor<float> ak = t.neumann ? pf::strip_taylor_derivative(r, inv_r, q)
                                               : pf::strip_taylor(r, inv_r);
        for (uint c = 0; c < K; ++c) {
            device const float* m = sm + (c * prm.strip_nodes + a) * pf::kExpansionTerms;
            float v = 0.0f;
            for (uint i = 1; i < pf::kExpansionTerms; ++i) {  // no monopole moment
                v = metal::fma(ak.a[i], m[i], v);
            }
            part[c] += v;
        }
    }
    const V3<float> e = v3(prm.dir);
    for (uint k = sl[groups + 1 + g]; k < sl[groups + 2 + g]; k += 2) {
        for (uint w = sl[k]; w < sl[k + 1]; ++w) {
            const float om = strip_at(t, strips[w], e);
            for (uint c = 0; c < K; ++c) {
                part[c] = metal::fma(om, sw[c * prm.strips + w], part[c]);
            }
        }
    }
    for (uint c = 0; c < K; ++c) {
        acc[c] = add_ff(acc[c], part[c]);
        part[c] = 0.0f;
    }
}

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
                          device const float4* qn [[buffer(15)]],
                          device const float4* tlo [[buffer(16)]],
                          device const PanelLo* lo [[buffer(17)]],
                          device const float4* strip_centre [[buffer(18)]],
                          device const uint* strip_lists [[buffer(19)]],
                          device const float* strip_moments [[buffer(20)]],
                          uint2 gid [[thread_position_in_grid]],
                          uint2 groups [[threadgroups_per_grid]]) {
    const TreeLists tl{centre, far_offset, far, near_offset, near, moments};
    const uint i = gid.x + prm.first, p = gid.y, P = groups.y, g = i / kTreeGroup;
    const Target t = target(tx, ty, tz, tlo, qn, i);
    float2 acc[kMaxK];
    float part[kMaxK];
    for (uint c = 0; c < K; ++c) {
        acc[c] = float2(0.0f);
        part[c] = 0.0f;
    }
    add_clusters(acc, part, tl, g, p, P, t, prm.nodes);
    add_near(acc, part, tl, g, p, P, prm.n, s, DoubletAt{panels, lo, i, t});
    if (p == 0 && prm.strips > 0) {
        add_strip_tree(acc, part, strip_centre, strip_lists, strip_moments, strips, sw, prm, g, t);
    }
    for (uint c = 0; c < K; ++c) {
        y[prm.out + (p * K + c) * prm.stride + i - prm.first] = acc[c];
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
                           device const float4* qn [[buffer(15)]],
                           device const float4* tlo [[buffer(16)]],
                           uint2 gid [[thread_position_in_grid]],
                           uint2 groups [[threadgroups_per_grid]]) {
    const TreeLists tl{centre, far_offset, far, near_offset, near, moments};
    const uint i = gid.x + prm.first, p = gid.y, P = groups.y, g = i / kTreeGroup;
    const Target t = target(tx, ty, tz, tlo, qn, i);
    float2 acc[kMaxK];
    float part[kMaxK];
    for (uint c = 0; c < K; ++c) {
        acc[c] = float2(0.0f);
        part[c] = 0.0f;
    }
    add_clusters(acc, part, tl, g, p, P, t, prm.nodes);
    add_near(acc, part, tl, g, p, P, prm.n, sigma, SourceAt{panels, area, i, t});
    for (uint c = 0; c < K; ++c) {
        b[prm.out + (p * K + c) * prm.stride + i - prm.first] = acc[c];
    }
}

// ---- The treecode's upward pass: moments (vector, cluster, term) of k strength vectors s (k x n).

struct MomentParams {
    uint count;  // leaves, or nodes in the level
    uint n;
    uint nodes;
    uint k;
    uint doublet;  // 0: sources, 1: doublets, 2 (k = 1): doublets of s less sources of sigma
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

// The leaves' moments from their panels' integrals of h^k about the leaf's centre
// (pf::panel_integrals): one thread per leaf and vector.
kernel void pf_leaf_moments(device const uint* leaves [[buffer(0)]],
                            device const uint2* range [[buffer(1)]],
                            device const float4* centre [[buffer(2)]],
                            device const PanelRecord* panels [[buffer(3)]],
                            device const float* area [[buffer(4)]],
                            device const float* s [[buffer(5)]],
                            device float* moments [[buffer(6)]],
                            constant MomentParams& mp [[buffer(7)]],
                            device const float* sigma [[buffer(8)]],
                            uint idx [[thread_position_in_grid]]) {
    if (idx >= mp.count * mp.k) {
        return;
    }
    const uint q = idx / mp.k, c = idx % mp.k, a = leaves[q];
    const uint2 r = range[q];
    const float4 cc = centre[a];
    pf::Moments<float> acc;
    for (uint i = 0; i < pf::kExpansionTerms; ++i) {
        acc.m[i] = 0.0f;
    }
    for (uint j = r.x; j < r.y; ++j) {
        device const PanelRecord& p = panels[j];
        const float aj = area[j];
        const pf::Moments<float> b = pf::panel_integrals(
            make_v3(p.c[0] - cc.x, p.c[1] - cc.y, p.c[2] - cc.z), v3(p.o0), v3(p.o1), v3(p.o2), aj);
        const float sj = s[c * mp.n + j];
        if (mp.doublet == 0) {
            for (uint i = 0; i < pf::kExpansionTerms; ++i) {
                acc.m[i] = metal::fma(sj, b.m[i], acc.m[i]);
            }
        } else {
            const float inv = 1.0f / aj;
            const pf::Moments<float> layer =
                pf::doublet_moments(make_v3(p.area[0] * inv, p.area[1] * inv, p.area[2] * inv), b);
            const float sg = mp.doublet == 2 ? sigma[j] : 0.0f;
            for (uint i = 0; i < pf::kExpansionTerms; ++i) {
                acc.m[i] = metal::fma(sj, layer.m[i], metal::fma(-sg, b.m[i], acc.m[i]));
            }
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

// Gradient of the perturbation potential (times 4 pi) at field points (two floats each: hi xyz,
// lo xyz), for one solution.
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
    const float3 th = f3(points + 6 * i), tl = f3(points + 6 * i + 3);
    const V3<float> t = v3(th);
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
                const Corners cn = corners(p, offset(th, tl, p));
                const V3<float> normal = area * (1.0f / a);
                const pf::SourceDoublet<float> k =
                    pf::source_doublet_d(cn.d0, cn.d1, cn.d2, normal, area);
                gr = pf::solid_angle_grad_d(cn.d0, cn.d1, cn.d2) * mu[j] - k.source_grad * sigma[j];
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
        const V3<float> da = v3((f3(strips[w].a) - th) + (f3(strips[w].a_lo) - tl));
        part = part + pf::solid_angle_strip_grad_r(da, v3(f3(strips[w].l)), e) * sw[w];
    }
    acc[0] = add_ff(acc[0], part.x);
    acc[1] = add_ff(acc[1], part.y);
    acc[2] = add_ff(acc[2], part.z);
    g[3 * i] = acc[0];
    g[3 * i + 1] = acc[1];
    g[3 * i + 2] = acc[2];
}

// The velocity at field points by the treecode: one thread per point, the points sorted in Morton
// order so that the 32 of a SIMD-group lie close together. The SIMD-group walks the tree itself,
// with no interaction lists, and takes the same path in every lane: a cluster acts through the
// gradient of its expansion (moments: the doublet layer's less the source layer's) when it is far
// from the ball about the group's points, or from each of the balls about its parts' (as
// group_lists decides); a leaf that is not, panel by panel with the operators' SIMD-group vote;
// and the strips' tree likewise (strip clusters by their expansions' gradients, leaves strip by
// strip). Results go to the points' own order.
// Panel p's velocity at a field point (th + tl) by the exact kernels.
inline V3<float> exact_velocity(device const PanelRecord& p, float a, float mu, float sigma,
                                float3 th, float3 tl) {
    const V3<float> area = v3(p.area);
    const Corners cn = corners(p, offset(th, tl, p));
    const pf::SourceDoublet<float> k =
        pf::source_doublet_d(cn.d0, cn.d1, cn.d2, area * (1.0f / a), area);
    return pf::solid_angle_grad_d(cn.d0, cn.d1, cn.d2) * mu - k.source_grad * sigma;
}

// The same far from it (beyond p.far2), as a point source and doublet.
inline V3<float> far_velocity(device const PanelRecord& p, float a, float mu, float sigma,
                              float3 th) {
    const V3<float> c = v3(p.c), t = v3(th);
    return pf::solid_angle_grad_far(t, c, v3(p.area)) * mu - pf::source_grad_far(t, c, a) * sigma;
}

// Adds part into the float-float sums every kTile terms.
inline void add_part(thread float2* acc, thread V3<float>& part, thread uint& count, bool now) {
    if (now || ++count == kTile) {
        acc[0] = add_ff(acc[0], part.x);
        acc[1] = add_ff(acc[1], part.y);
        acc[2] = add_ff(acc[2], part.z);
        part = make_v3(0.0f, 0.0f, 0.0f);
        count = 0;
    }
}

// The exact kernels of the first n (at most 32) (panel, lane) pairs queued, one pair to a lane;
// each lane then adds its own, in the queue's order. (A function: Metal 3 has no lambdas.)
inline void flush_queue(uint n, threadgroup const uint* queue, threadgroup float3* result,
                        uint lane, device const PanelRecord* panels, device const float* area,
                        device const float* mu, device const float* sigma, float3 th, float3 tl,
                        thread float2* acc, thread V3<float>& part, thread uint& count) {
    const uint e = queue[metal::min(lane, n - 1)], owner = e & 31u, j = e >> 5;
    const float3 oh = metal::simd_shuffle(th, owner), ol = metal::simd_shuffle(tl, owner);
    if (lane < n) {
        const V3<float> v = exact_velocity(panels[j], area[j], mu[j], sigma[j], oh, ol);
        result[lane] = float3(v.x, v.y, v.z);
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint q = 0; q < n; ++q) {
        if ((queue[q] & 31u) == lane) {
            const float3 v = result[q];
            part = part + make_v3(v.x, v.y, v.z);
        }
    }
    add_part(acc, part, count, false);
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
}

kernel void pf_velocity_tree(device const PanelRecord* panels [[buffer(0)]],
                             device const float* points [[buffer(1)]],
                             device const float* mu [[buffer(2)]],
                             device const float* sigma [[buffer(3)]],
                             device const float* sw [[buffer(4)]],
                             device const StripRecord* strips [[buffer(5)]],
                             device const float* area [[buffer(6)]],
                             device float2* g [[buffer(7)]], constant Params& prm [[buffer(8)]],
                             device const float4* centre [[buffer(9)]],
                             device const int* left [[buffer(10)]],
                             device const int* right [[buffer(11)]],
                             device const uint2* range [[buffer(12)]],
                             device const uint* order [[buffer(13)]],
                             device const float* moments [[buffer(14)]],
                             device const uchar* parts_of [[buffer(18)]],
                             device const float4* strip_centre [[buffer(19)]],
                             device const int2* strip_child [[buffer(20)]],
                             device const uint2* strip_range [[buffer(21)]],
                             device const float* strip_moments [[buffer(22)]],
                             uint lid [[thread_index_in_threadgroup]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint tgs [[threadgroups_per_grid]]) {
    // SIMD-group w of thread group b takes group w * groups + b: neighbouring groups, often alike
    // in their work (points about the body, near many panels, take a hundred times the mean), go
    // to different thread groups. (The grid: whole thread groups.)
    const uint wq = lid / 32, lane = lid % 32;
    const uint i = (wq * tgs + tg) * 32 + lane, S = prm.stride;
    if (i >= S) {
        return;  // S is a multiple of kTreeGroup: whole SIMD-groups return
    }
    const float3 th = float3(points[i], points[S + i], points[2 * S + i]);
    const float3 tl = float3(points[3 * S + i], points[4 * S + i], points[5 * S + i]);
    // The balls about the SIMD-group's points, b, and about the part of them this lane's is in, p.
    float4 b, p;
    const uint mine = parts_of[i], parts = metal::simd_max(mine) + 1;
    for (uint q = 0; q <= parts; ++q) {
        const bool in = q == parts || q == mine;
        const float3 lo = metal::simd_min(in ? th : float3(INFINITY));
        const float3 hi = metal::simd_max(in ? th : float3(-INFINITY));
        const float3 c = 0.5f * (lo + hi);
        const float r = metal::sqrt(metal::simd_max(in ? metal::distance_squared(th, c) : 0.0f));
        if (q == parts) {
            b = float4(c, r);
        } else if (q == mine) {
            p = float4(c, r);
        }
    }
    float2 acc[3] = {float2(0.0f), float2(0.0f), float2(0.0f)};
    V3<float> part = make_v3(0.0f, 0.0f, 0.0f);
    uint count = 0;
    // The exact kernels a SIMD-group at a time: the (panel, lane) pairs that need them queue here,
    // and each 32 of them go one to a lane, so that the few lanes near a panel do not hold their
    // SIMD-group panel by panel; each lane then adds its own, in the queue's order. A panel that
    // many lanes are near takes them at once (M4 Max, a million points about the aircraft and
    // the 81,920-panel sphere: 12.2 -> 10.8 ms and 10.7 -> 8.0 with the interleaving above).
    constexpr uint kQueueBelow = 8;  // lanes near a panel
    threadgroup uint queue[kGroup / 32][64];
    threadgroup float3 result[kGroup / 32][32];
    uint queued = 0;
    int stack[64];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = centre[a];
        const float3 r = th - cr.xyz;
        const float r2 = metal::dot(r, r);
        if (cr.w <= prm.theta * (metal::distance(cr.xyz, b.xyz) - b.w) ||
            metal::simd_all(cr.w <= prm.theta * (metal::distance(cr.xyz, p.xyz) - p.w))) {
            part = part + pf::expansion_gradient(v3(r), metal::precise::rsqrt(r2),
                                                 moments + uint(a) * pf::kExpansionTerms);
            add_part(acc, part, count, false);
        } else if (left[a] < 0) {
            const uint2 rg = range[a];
            for (uint j = rg.x; j < rg.y; ++j) {
                const float3 r = th - f3(panels[j].c);
                const bool is_near = metal::dot(r, r) <= panels[j].far2;
                uint near = uint(metal::simd_vote::vote_t(metal::simd_ballot(is_near)));
                device const PanelRecord& pj = panels[j];
                if (metal::popcount(near) >= kQueueBelow) {  // enough lanes near: all of them now
                    part = part + (is_near ? exact_velocity(pj, area[j], mu[j], sigma[j], th, tl)
                                           : far_velocity(pj, area[j], mu[j], sigma[j], th));
                    near = 0;
                } else if (is_near) {
                    queue[wq][queued + metal::popcount(near & ((1u << lane) - 1u))] = j << 5 | lane;
                } else {
                    part = part + far_velocity(panels[j], area[j], mu[j], sigma[j], th);
                }
                add_part(acc, part, count, false);
                if (near != 0) {
                    queued += metal::popcount(near);
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    if (queued >= 32) {
                        flush_queue(32, queue[wq], result[wq], lane, panels, area, mu, sigma, th,
                                    tl, acc, part, count);
                        queued -= 32;
                        if (lane < queued) {
                            queue[wq][lane] = queue[wq][32 + lane];
                        }
                        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                }
            }
        } else {
            stack[top++] = right[a];
            stack[top++] = left[a];
        }
    }
    if (queued > 0) {
        flush_queue(queued, queue[wq], result[wq], lane, panels, area, mu, sigma, th, tl, acc,
                    part, count);
    }
    // The strips' tree likewise, far from the ray from a cluster's centre along the wake.
    const Frame f = frame(prm);
    const V3<float> e = v3(prm.dir);
    top = prm.strip_nodes > 0 ? 1 : 0;
    stack[0] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = strip_centre[a];
        const float3 vb = b.xyz - cr.xyz, vp = p.xyz - cr.xyz;
        const float ub = metal::dot(vb, f.e), up = metal::dot(vp, f.e);
        const float db = metal::length(ub > 0.0f ? vb - f.e * ub : vb);
        const float dp = metal::length(up > 0.0f ? vp - f.e * up : vp);
        if (cr.w <= prm.strip_theta * (db - b.w) ||
            metal::simd_all(cr.w <= prm.strip_theta * (dp - p.w))) {
            const float3 rw = th - cr.xyz;
            const V3<float> gr = pf::strip_expansion_gradient(
                f.to(rw), metal::precise::rsqrt(metal::dot(rw, rw)),
                strip_moments + uint(a) * pf::kExpansionTerms);
            const float3 gw = f.from(gr);
            part = part + make_v3(gw.x, gw.y, gw.z);
            add_part(acc, part, count, false);
        } else if (strip_child[a].x < 0) {
            const uint2 rg = strip_range[a];
            for (uint w = rg.x; w < rg.y; ++w) {
                const V3<float> da = v3((f3(strips[w].a) - th) + (f3(strips[w].a_lo) - tl));
                part = part + pf::solid_angle_strip_grad_r(da, v3(f3(strips[w].l)), e) * sw[w];
                add_part(acc, part, count, false);
            }
        } else {
            stack[top++] = strip_child[a].y;
            stack[top++] = strip_child[a].x;
        }
    }
    add_part(acc, part, count, true);
    if (i < prm.m) {
        const uint o = order[i];
        g[3 * o] = acc[0];
        g[3 * o + 1] = acc[1];
        g[3 * o + 2] = acc[2];
    }
}

// ---- The block preconditioner (src/backends/blocks.hpp): restricted additive Schwarz, as the CUDA
// backend's. Block b's panels are panel[offset[b] .. offset[b + 1]) (sorted positions, its core
// first); its matrix, then its LU factors, column-major from factors[matrix[b]]; row r of its
// factors is its row perm[offset[b] + r].

constant constexpr uint kPanelWidth = 16;  // columns the LU factors at a time
constant constexpr uint kMaxBlock = 384;   // panels in a block, at most (kBlockCap)
constant constexpr float kEdgePotential = 0.5f;  // as geometry.hpp's

// Panel j's doublet at a target (panel i's), with the wake strips its strength feeds (strip_of, as
// BlockLayout's).
inline float block_entry(Target t, uint i, uint j, device const PanelRecord* panels,
                         device const PanelLo* lo, device const StripRecord* strips,
                         device const uint* strip_offset, device const int* strip_of, V3<float> e) {
    float a = near_doublet(t, panels[j], lo[j], j, i);
    for (uint w = strip_offset[j]; w < strip_offset[j + 1]; ++w) {
        const int id = strip_of[w];
        const float om = strip_at(t, strips[uint(metal::abs(id)) - 1], e);
        a += id > 0 ? om : -om;
    }
    return a;
}

// Each block's dense matrix: the operator restricted to the block's panels. Trailing edges' rows
// add their own potential and those of the panels beside them (PanelData::beside, per row three
// sorted panels or kNoPanel and the edges counted) to their derivatives. Grid: (tiles of entries,
// blocks) thread groups.
kernel void pf_block_assemble(device const PanelRecord* panels [[buffer(0)]],
                              device const float* tx [[buffer(1)]],
                              device const float* ty [[buffer(2)]],
                              device const float* tz [[buffer(3)]],
                              device const StripRecord* strips [[buffer(5)]],
                              constant Params& prm [[buffer(8)]],
                              device const float4* qn [[buffer(15)]],
                              device const float4* tlo [[buffer(16)]],
                              device const PanelLo* lo [[buffer(17)]],
                              device const uint* offset [[buffer(18)]],
                              device const uint* panel [[buffer(19)]],
                              device const ulong* matrix [[buffer(20)]],
                              device float* factors [[buffer(21)]],
                              device const uint* strip_offset [[buffer(23)]],
                              device const int* strip_of [[buffer(24)]],
                              device const uint* beside [[buffer(26)]],
                              uint lid [[thread_index_in_threadgroup]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint2 tgs [[threadgroups_per_grid]]) {
    const uint first = offset[tg.y], s = offset[tg.y + 1] - first;
    device const uint* P = panel + first;
    device float* A = factors + matrix[tg.y];
    const V3<float> e = v3(prm.dir);
    for (uint q = tg.x * kGroup + lid; q < s * s; q += tgs.x * kGroup) {
        const uint i = P[q % s], j = P[q / s];
        float a = block_entry(target(tx, ty, tz, tlo, qn, i), i, j, panels, lo, strips,
                              strip_offset, strip_of, e);
        if (i >= prm.trailing_begin && i < prm.trailing_end) {
            device const uint* row = beside + 4 * (i - prm.trailing_begin);
            for (uint n = 0; n < 4; ++n) {
                const uint k = n == 0 ? i : row[n - 1];
                if (k == 0xffffffffu) {
                    continue;
                }
                Target t = target(tx, ty, tz, tlo, qn, k);
                t.q = float3(0.0f), t.neumann = false, t.far_scale = 1.0f;
                a += kEdgePotential * (n == 0 ? float(row[3]) : 1.0f) *
                     block_entry(t, k, j, panels, lo, strips, strip_offset, strip_of, e);
            }
        }
        A[q] = a;
    }
}

// Each block's LU factorization with partial pivoting, in place: one thread group per block,
// right-looking, kPanelWidth columns at a time. The panel being factored is staged in threadgroup
// memory (s kPanelWidth floats), from where the trailing update reads it with U's new rows.
kernel void pf_block_lu(device const uint* offset [[buffer(18)]],
                        device const ulong* matrix [[buffer(20)]],
                        device float* factors [[buffer(21)]], device uint* perm [[buffer(22)]],
                        threadgroup float* L [[threadgroup(0)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint blk [[threadgroup_position_in_grid]]) {
    threadgroup float best_v[kGroup / 32];
    threadgroup uint best_i[kGroup / 32];
    threadgroup uint piv[kPanelWidth];
    threadgroup ushort pm[kMaxBlock];
    const uint first = offset[blk], s = offset[blk + 1] - first;
    device float* A = factors + matrix[blk];
    const uint lane = tid % 32, warp = tid / 32;
    for (uint r = tid; r < s; r += kGroup) {
        pm[r] = ushort(r);
    }
    for (uint c0 = 0; c0 < s; c0 += kPanelWidth) {
        const uint w = metal::min(kPanelWidth, s - c0), rows = s - c0, rest = rows - w;
        const uint ld = (rows + 3) & ~3u;  // the stage's: float4 reads of 4 rows align
        // The previous step is done with the stage and with A.
        threadgroup_barrier(metal::mem_flags::mem_threadgroup | metal::mem_flags::mem_device);
        for (uint q = tid; q < rows * w; q += kGroup) {
            L[q % rows + q / rows * ld] = A[c0 + q % rows + (c0 + q / rows) * s];
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint c = 0; c < w; ++c) {
            // The pivot: the largest entry of column c on or below the diagonal, the first if tied.
            float bv = -1.0f;
            uint bi = c;
            for (uint r = c + tid; r < rows; r += kGroup) {
                const float v = metal::fabs(L[r + c * ld]);
                if (v > bv) {
                    bv = v;
                    bi = r;
                }
            }
            const float mv = metal::simd_max(bv);
            const uint mi = metal::simd_min(bv == mv ? bi : 0xffffffffu);
            if (lane == 0) {
                best_v[warp] = mv;
                best_i[warp] = mi;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid == 0) {
                bv = best_v[0];
                bi = best_i[0];
                for (uint q = 1; q < kGroup / 32; ++q) {
                    if (best_v[q] > bv || (best_v[q] == bv && best_i[q] < bi)) {
                        bv = best_v[q];
                        bi = best_i[q];
                    }
                }
                piv[c] = bi;
                if (bi != c) {
                    for (uint k = 0; k < w; ++k) {
                        const float t = L[c + k * ld];
                        L[c + k * ld] = L[bi + k * ld];
                        L[bi + k * ld] = t;
                    }
                    const ushort t = pm[c0 + c];
                    pm[c0 + c] = pm[c0 + bi];
                    pm[c0 + bi] = t;
                }
                if (L[c + c * ld] == 0.0f) {
                    L[c + c * ld] = -kTwoPi;  // keep the factors invertible
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const float inv = 1.0f / L[c + c * ld];
            for (uint r = c + 1 + tid; r < rows; r += kGroup) {
                const float l = L[r + c * ld] * inv;
                L[r + c * ld] = l;
                for (uint k = c + 1; k < w; ++k) {
                    L[r + k * ld] = metal::fma(-l, L[c + k * ld], L[r + k * ld]);
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        // The panel back into A, and its row swaps applied to A's other columns.
        for (uint q = tid; q < rows * w; q += kGroup) {
            A[c0 + q % rows + (c0 + q / rows) * s] = L[q % rows + q / rows * ld];
        }
        for (uint col = tid; col < s; col += kGroup) {
            if (col >= c0 && col < c0 + w) {
                continue;
            }
            device float* a = A + col * s + c0;
            for (uint c = 0; c < w; ++c) {
                const uint p = piv[c];
                if (p != c) {
                    const float t = a[c];
                    a[c] = a[p];
                    a[p] = t;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_device);
        // U's rows c0 .. c0 + w: the panel's unit lower triangle solved for each later column.
        for (uint q = tid; q < rest; q += kGroup) {
            device float* a = A + (c0 + w + q) * s + c0;
            float u[kPanelWidth];
            for (uint k = 0; k < kPanelWidth; ++k) {
                if (k < w) {
                    float t = a[k];
                    for (uint l = 0; l < k; ++l) {
                        t = metal::fma(-L[k + l * ld], u[l], t);
                    }
                    u[k] = t;
                    a[k] = t;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_device);
        // The trailing matrix minus the panel's L times U's new rows (rest > 0 means w is
        // kPanelWidth), each thread 4 x 4 of it at a time: its rows' L, 4 at a time from the stage,
        // and its columns' U rows from A.
        const uint tr = (rest + 3) / 4;
        for (uint q = tid; q < tr * tr; q += kGroup) {
            const uint r = w + 4 * (q % tr), c = c0 + w + 4 * (q / tr);
            float4 acc[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            device float* u[4];
            for (uint j = 0; j < 4; ++j) {
                u[j] = A + metal::min(c + j, s - 1) * s + c0;
            }
            threadgroup const float4* l4 = reinterpret_cast<threadgroup const float4*>(L + r);
            for (uint k = 0; k < kPanelWidth; ++k) {
                const float4 l = l4[k * ld / 4];
                for (uint j = 0; j < 4; ++j) {
                    acc[j] = metal::fma(l, float4(u[j][k]), acc[j]);
                }
            }
            for (uint j = 0; j < 4 && c + j < s; ++j) {
                device float* a = A + (c + j) * s + c0;
                for (uint e = 0; e < 4 && r + e < rows; ++e) {
                    a[r + e] -= acc[j][e];
                }
            }
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint r = tid; r < s; r += kGroup) {
        perm[first + r] = pm[r];
    }
}

// z = M^-1 v for k vectors (k x m each, the unknowns' original order: sorted panel p's value is
// that of unknown order[p] % m, images' their unknowns'): each block solves its factors for v
// restricted to its panels and keeps the solution on its core. One thread group per block, the
// unknowns in threadgroup memory (k s floats). The triangular solves go 32 columns at a time:
// SIMD-group 0 solves the diagonal triangle, holding a row of it per lane, then all threads update
// the rows beyond it.
kernel void pf_block_solve(device const float* v [[buffer(4)]], device float* z [[buffer(7)]],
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
    const uint first = offset[blk], s = offset[blk + 1] - first, lane = tid % 32;
    device const float* A = factors + matrix[blk];
    device const uint* P = panel + first;
    device const uint* pm = perm + first;
    for (uint q = tid; q < k * s; q += kGroup) {
        x[q] = v[(q / s) * prm.m + order[P[pm[q % s]]] % prm.m];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    // L, unit lower triangular, from the top.
    for (uint c0 = 0; c0 < s; c0 += 32) {
        const uint w = metal::min(32u, s - c0);
        if (tid < 32) {
            const uint r = c0 + metal::min(lane, w - 1);
            float row[32];
            for (uint c = 0; c < 32; ++c) {
                row[c] = c < lane && lane < w ? A[r + (c0 + c) * s] : 0.0f;
            }
            for (uint q = 0; q < k; ++q) {
                float xr = x[q * s + r];
                for (ushort c = 0; c < 32; ++c) {
                    xr = metal::fma(-row[c], metal::simd_shuffle(xr, c), xr);
                }
                if (lane < w) {
                    x[q * s + r] = xr;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint r = c0 + w + tid; r < s; r += kGroup) {
            float l[32];
            for (uint c = 0; c < 32; ++c) {
                l[c] = c < w ? A[r + (c0 + c) * s] : 0.0f;
            }
            for (uint q = 0; q < k; ++q) {
                float acc = x[q * s + r];
                for (uint c = 0; c < 32; ++c) {
                    acc = metal::fma(-l[c], x[q * s + c0 + metal::min(c, w - 1)], acc);
                }
                x[q * s + r] = acc;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    // U, from the bottom.
    for (uint c0 = (s - 1) / 32 * 32;; c0 -= 32) {
        const uint w = metal::min(32u, s - c0);
        if (tid < 32) {
            const uint r = c0 + metal::min(lane, w - 1);
            float row[32];
            for (uint c = 0; c < 32; ++c) {
                row[c] = c > lane && c < w ? A[r + (c0 + c) * s] : 0.0f;
            }
            // Lanes past the panel's last row hold zeros throughout.
            const float inv = lane < w ? 1.0f / A[r + r * s] : 0.0f;
            for (uint q = 0; q < k; ++q) {
                float xr = x[q * s + r];
                for (int c = 31; c >= 0; --c) {
                    if (lane == uint(c)) {
                        xr *= inv;
                    }
                    const float xc = metal::simd_shuffle(xr, ushort(c));
                    if (lane < uint(c)) {
                        xr = metal::fma(-row[c], xc, xr);
                    }
                }
                if (lane < w) {
                    x[q * s + r] = xr;
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint r = tid; r < c0; r += kGroup) {
            float u[32];
            for (uint c = 0; c < 32; ++c) {
                u[c] = c < w ? A[r + (c0 + c) * s] : 0.0f;
            }
            for (uint q = 0; q < k; ++q) {
                float acc = x[q * s + r];
                for (uint c = 0; c < 32; ++c) {
                    acc = metal::fma(-u[c], x[q * s + c0 + metal::min(c, w - 1)], acc);
                }
                x[q * s + r] = acc;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (c0 == 0) {
            break;
        }
    }
    const uint cs = core_size[blk];  // the core: the block's first panels
    for (uint q = tid; q < k * cs; q += kGroup) {
        z[(q / cs) * prm.m + order[P[q % cs]]] = x[(q / cs) * s + q % cs];
    }
}
