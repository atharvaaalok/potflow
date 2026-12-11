// CUDA kernels for gradients' flow-field terms: Backend::velocity_transposed, and Backend::shape's
// for the velocity at thin sheets' centroids (AdjointSeeds::g) and at field points. Included at
// the end of kernels.cu, after shape.cu.
//
// The velocity w . grad (mu Omega - sigma S) at a point with weight w is an operators' Neumann
// row's term with q = w and lambda = -1 (theirs being sigma S - mu Omega), so the transposes'
// and shape.cu's gathers serve, the points their targets. The flow field has no interaction lists
// of its own: its walk (field_walk, a warp per group of 32 sorted points, with pf_velocity_tree's
// decisions) writes each group's, which the host turns around and cuts into chunks, as the
// operators'. The gathers then take each item's terms in a fixed order, without atomics, so that
// the sums are the same on every run. A point's own terms (d/dx: pf_field_targets) the walk
// takes, a thread per point.

// What the walk writes, as cuda_backend.cpp passes it.
struct FieldAdjoint {
    const float4* w;  // per sorted point: its weight (zero for padding)
    const int* self;  // pf_field_targets: per sorted point, the sorted panel whose centroid it is
                      // (its own terms the host's), or -1
    unsigned* counts;  // per group, its lists' lengths (4 g + kind): clusters, panel ranges
                       // (begin and end), strip clusters, strip ranges (likewise)
    const unsigned* offsets;  // where they start in lists (the lists modes)
    unsigned* lists;
    double* gt;  // pf_field_targets: at self's targets (rows of npad, as shape_targets'): d/dx,
                 // and the strips' terms' moments in rows 6 to 8
    double* gx;  //   per sorted point without self: d/dx, then the strips' moments (6)
    unsigned npad;
};

namespace {

// The walk's modes: count the lists, write them, or write them and the points' own terms.
constexpr unsigned kFieldCount = 0, kFieldLists = 1, kFieldTargets = 2;

template <unsigned Mode>
__device__ __forceinline__ void field_walk(const PanelRecord* __restrict__ panels,
                                           const float* __restrict__ mu,
                                           const float* __restrict__ sigma,
                                           const float* __restrict__ sw,
                                           const StripRecord* __restrict__ strips,
                                           const Params& prm, const FieldArgs& fa,
                                           const FieldAdjoint& fx) {
    const unsigned group = threadIdx.x / 32 * gridDim.x + blockIdx.x;  // as pf_velocity_tree
    const unsigned lane = threadIdx.x % 32, i = group * 32 + lane, S = fa.stride;
    if (i >= S) {
        return;  // S is a multiple of 32: whole warps return
    }
    const float4 w4 = fx.w[i];
    const bool live = w4.x != 0.0f || w4.y != 0.0f || w4.z != 0.0f;
    if (!__any_sync(0xffffffffu, live)) {
        return;
    }
    Target tg{};
    tg.x = fa.points[i], tg.y = fa.points[S + i], tg.z = fa.points[2 * S + i];
    tg.xl = fa.points[3 * S + i], tg.yl = fa.points[4 * S + i], tg.zl = fa.points[5 * S + i];
    tg.q = make_v3(w4.x, w4.y, w4.z);
    tg.neumann = true;
    tg.far_scale = 1.0f;
    const V3<float> t = make_v3(tg.x, tg.y, tg.z);
    // The balls about the warp's points, b, and about the part of them this lane's is in, p.
    float4 b{}, p{};
    const unsigned mine = fa.part[i];
    const unsigned parts = static_cast<unsigned>(warp_max(static_cast<float>(mine))) + 1;
    for (unsigned q = 0; q <= parts; ++q) {
        const bool in = q == parts || q == mine;
        const float cx = 0.5f * (warp_min(in ? tg.x : INFINITY) + warp_max(in ? tg.x : -INFINITY));
        const float cy = 0.5f * (warp_min(in ? tg.y : INFINITY) + warp_max(in ? tg.y : -INFINITY));
        const float cz = 0.5f * (warp_min(in ? tg.z : INFINITY) + warp_max(in ? tg.z : -INFINITY));
        const float dx = tg.x - cx, dy = tg.y - cy, dz = tg.z - cz;
        const float r = sqrtf(warp_max(in ? fmaf(dx, dx, fmaf(dy, dy, dz * dz)) : 0.0f));
        if (q == parts) {
            b = make_float4(cx, cy, cz, r);
        } else if (q == mine) {
            p = make_float4(cx, cy, cz, r);
        }
    }
    constexpr bool Shape = Mode == kFieldTargets;
    const int self = Shape && fx.self != nullptr ? fx.self[i] : -1;
    Sums9 s;
#pragma unroll
    for (unsigned c = 0; c < 9; ++c) {
        s.acc[c] = 0.0;
    }
    s.st = s.sq = s.sm = make_v3(0.0f, 0.0f, 0.0f);
    s.count = 0;
    // Entry v of the group's list of kind k, its n[k]-th.
    unsigned n[4] = {0, 0, 0, 0};
    const auto put = [&](unsigned k, unsigned v) {
        if (Mode != kFieldCount && lane == 0) {
            fx.lists[fx.offsets[4 * group + k] + n[k]] = v;
        }
        ++n[k];
    };
    int stack[64];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = __ldg(&fa.centre[a]);
        const float bx = cr.x - b.x, by = cr.y - b.y, bz = cr.z - b.z;
        const float px = cr.x - p.x, py = cr.y - p.y, pz = cr.z - p.z;
        const bool far_all =
            cr.w <= fa.theta * (sqrtf(fmaf(bx, bx, fmaf(by, by, bz * bz))) - b.w);
        const bool far_part =
            cr.w <= fa.theta * (sqrtf(fmaf(px, px, fmaf(py, py, pz * pz))) - p.w);
        if (far_all || __all_sync(0xffffffffu, far_part)) {
            put(0, static_cast<unsigned>(a));
            if constexpr (Shape) {
                if (live) {
                    target_cluster<true>(
                        s, tg, cr, fa.moments + static_cast<size_t>(a) * pf::kExpansionTerms,
                        -1.0f);
                    s.counted();
                }
            }
        } else if (__ldg(&fa.left[a]) < 0) {
            const uint2 rg = __ldg(&fa.range[a]);
            put(1, rg.x);
            put(1, rg.y);
            if constexpr (Shape) {
                for (unsigned j = rg.x; j < rg.y; ++j) {
                    const PanelRecord& pj = panels[j];
                    const float mj = __ldg(&mu[j]), sj = __ldg(&sigma[j]);
                    if (live && static_cast<int>(j) != self && (mj != 0.0f || sj != 0.0f)) {
                        const float4 c4 = make_float4(pj.c[0], pj.c[1], pj.c[2], pj.far2);
                        const float4 a4 =
                            make_float4(pj.area[0], pj.area[1], pj.area[2], __ldg(&fa.area[j]));
                        panel_terms<true>(s, tg, j, panels, c4, a4, mj, sj, -1.0f);
                        s.counted();
                    }
                }
            }
        } else {
            stack[top++] = __ldg(&fa.right[a]);
            stack[top++] = __ldg(&fa.left[a]);
        }
    }
    // The strips' tree likewise, far from the ray from a cluster's centre along the wake.
    const V3<float> e = v3(prm.dir);
    const float* f = fa.frame;
    const auto ray = [&](float vx, float vy, float vz) {
        const float u = fmaf(f[6], vx, fmaf(f[7], vy, f[8] * vz));
        if (u > 0.0f) {
            vx -= u * f[6], vy -= u * f[7], vz -= u * f[8];
        }
        return sqrtf(fmaf(vx, vx, fmaf(vy, vy, vz * vz)));
    };
    top = fa.strip_nodes > 0 ? 1 : 0;
    stack[0] = 0;
    while (top > 0) {
        const int a = stack[--top];
        const float4 cr = __ldg(&fa.strip_centre[a]);
        const bool far_all =
            cr.w <= fa.strip_theta * (ray(b.x - cr.x, b.y - cr.y, b.z - cr.z) - b.w);
        const bool far_part =
            cr.w <= fa.strip_theta * (ray(p.x - cr.x, p.y - cr.y, p.z - cr.z) - p.w);
        if (far_all || __all_sync(0xffffffffu, far_part)) {
            put(2, static_cast<unsigned>(a));
            if constexpr (Shape) {
                if (live) {
                    target_strip_cluster<true>(
                        s, tg, frame(f), cr,
                        fa.strip_moments + static_cast<size_t>(a) * pf::kExpansionTerms, -1.0f);
                    s.counted();
                }
            }
        } else if (__ldg(&fa.strip_child[a]).x < 0) {
            const uint2 rg = __ldg(&fa.strip_range[a]);
            put(3, rg.x);
            put(3, rg.y);
            if constexpr (Shape) {
                for (unsigned w = rg.x; w < rg.y; ++w) {
                    const float sv = __ldg(&sw[w]);
                    if (live && sv != 0.0f) {
                        target_strip<true>(s, tg, strips[w], e, sv);
                        s.counted();
                    }
                }
            }
        } else {
            const int2 ch = __ldg(&fa.strip_child[a]);
            stack[top++] = ch.y;
            stack[top++] = ch.x;
        }
    }
    if (lane == 0) {  // every mode, for the host to check that the lists' walk took the same
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            fx.counts[4 * group + k] = n[k];
        }
    }
    if constexpr (Shape) {
        s.flush();
        if (self >= 0) {
            if (live) {  // each panel the centroid of one point at most
                const auto o = static_cast<unsigned>(self);
#pragma unroll
                for (unsigned c = 0; c < 3; ++c) {
                    fx.gt[c * fx.npad + o] += s.acc[c];
                    fx.gt[(6 + c) * fx.npad + o] += s.acc[6 + c];
                }
            }
        } else if (fx.gx != nullptr) {  // not the sheets' padding
#pragma unroll
            for (unsigned c = 0; c < 3; ++c) {
                fx.gx[6 * static_cast<size_t>(i) + c] = s.acc[c];
                fx.gx[6 * static_cast<size_t>(i) + 3 + c] = s.acc[6 + c];
            }
        }
    }
}

}  // namespace

#define PF_FIELD_WALK(NAME, MODE)                                                                 \
    extern "C" __global__ void __launch_bounds__(kGroup)                                          \
        NAME(const PanelRecord* panels, const float* mu, const float* sigma, const float* sw,     \
             const StripRecord* strips, Params prm, FieldArgs fa, FieldAdjoint fx) {              \
        field_walk<MODE>(panels, mu, sigma, sw, strips, prm, fa, fx);                             \
    }
PF_FIELD_WALK(pf_field_count, kFieldCount)
PF_FIELD_WALK(pf_field_lists, kFieldLists)
PF_FIELD_WALK(pf_field_targets, kFieldTargets)

// The sorted points' rounding errors (their last three arrays, stride S) as the gathers' targets'
// (Params::tlo).
extern "C" __global__ void __launch_bounds__(kGroup)
    pf_field_lows(const float* __restrict__ points, unsigned S, float4* __restrict__ lo) {
    const unsigned i = blockIdx.x * kGroup + threadIdx.x;
    if (i < S) {
        lo[i] = make_float4(points[3 * S + i], points[4 * S + i], points[5 * S + i], 0.0f);
    }
}

// The flow field's panels' terms transposed: per panel j of leaf c.item, the sums over the
// chunk's points (lambda nonzero: live) of w . grad Omega_j and w . grad S_j, as
// pf_velocity_tree evaluates them (the exact kernels in the near field, else the point forms),
// two a panel into the chunk's slots.
extern "C" __global__ void __launch_bounds__(kGroup) pf_field_near_t(AdjointArgs a, Params prm) {
    Chunk c;
    unsigned w;
    if (!warp_chunk(a, c, w)) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const uint2 r = a.range[c.item];
    float* slot = a.slots + static_cast<size_t>(w) * 2 * kLeafSlots;
    for (unsigned j = r.x; j < r.y; ++j) {
        const PanelRecord& pj = a.panels[j];
        const V3<float> cj = v3(pj.c);
        float sd = 0.0f, ss = 0.0f;
        for (unsigned e = c.begin; e < c.end; ++e) {
            const unsigned i = a.list[e] * kTreeGroup + lane;
            const bool live = a.lambda[i] != 0.0f;
            const Target tg = target<true>(a.tx, a.ty, a.tz, prm, a.qn, i);
            const V3<float> t = make_v3(tg.x, tg.y, tg.z), rt = t - cj;
            float kd = 0.0f, ks = 0.0f;
            if (live) {
                kd = pf::dot(tg.q, pf::solid_angle_grad_far(t, cj, v3(pj.area)));
                ks = pf::dot(tg.q, pf::source_grad_far(t, cj, __ldg(&a.area[j])));
            }
            const bool is_near = live && pf::dot(rt, rt) <= pj.far2;
            if (__any_sync(0xffffffffu, is_near)) {
                if (is_near) {
                    kd = near_doublet_qv(a.panels, j, tg.x, tg.y, tg.z, tg.xl, tg.yl, tg.zl,
                                         tg.q.x, tg.q.y, tg.q.z);
                    ks = near_source_qv(a.panels, j, ~0u, tg.x, tg.y, tg.z, tg.xl, tg.yl, tg.zl,
                                        tg.q.x, tg.q.y, tg.q.z);
                }
            }
            sd += kd;
            ss += ks;
        }
        const float vd = warp_sum(sd), vs = warp_sum(ss);
        if (lane == 0) {
            slot[2 * (j - r.x)] = vd;
            slot[2 * (j - r.x) + 1] = vs;
        }
    }
}
