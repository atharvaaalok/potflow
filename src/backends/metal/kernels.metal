// Metal compute kernels. At build time this file is appended to the shared kernel headers
// (src/kernels/*.hpp, local includes stripped) and the result is compiled at run time.
//
// One thread per target point; every thread of a SIMD-group reads the same source panel at the same
// time, so the reads broadcast. Partial sums over tiles of panels are float and are added into a
// float-float accumulator, since Apple GPUs have no double precision.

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

kernel void pf_apply(device const PanelRecord* panels [[buffer(0)]],
                     device const float* tx [[buffer(1)]], device const float* ty [[buffer(2)]],
                     device const float* tz [[buffer(3)]], device const float* s [[buffer(4)]],
                     device const StripRecord* strips [[buffer(5)]],
                     device const float* sw [[buffer(6)]], device float2* y [[buffer(7)]],
                     constant Params& prm [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i >= prm.npad) {
        return;
    }
    const V3<float> t = make_v3(tx[i], ty[i], tz[i]);
    float2 acc[kMaxK];
    float part[kMaxK];
    for (uint c = 0; c < K; ++c) {
        acc[c] = float2(0.0f);
    }
    for (uint j0 = 0; j0 < prm.n; j0 += kTile) {
        for (uint c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        const uint j1 = metal::min(prm.n, j0 + kTile);
        for (uint j = j0; j < j1; ++j) {
            const device PanelRecord& p = panels[j];
            const V3<float> area = v3(p.area);
            const V3<float> r = t - v3(p.c);
            const float r2 = pf::dot(r, r);
            float om;
            if (r2 <= p.far2) {
                om = j == i ? -kTwoPi : pf::solid_angle(t, v3(p.v0), v3(p.v1), v3(p.v2), area);
            } else {
                const float inv = metal::precise::rsqrt(r2);
                om = pf::dot(area, r) * (inv * inv * inv);
            }
            for (uint c = 0; c < K; ++c) {
                part[c] = metal::fma(om, s[c * prm.n + j], part[c]);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
    }
    if (prm.strips > 0) {
        const V3<float> e = v3(prm.dir);
        for (uint c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        for (uint w = 0; w < prm.strips; ++w) {
            const float om = pf::solid_angle_strip(t, v3(strips[w].a), v3(strips[w].b), e);
            for (uint c = 0; c < K; ++c) {
                part[c] = metal::fma(om, sw[c * prm.strips + w], part[c]);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
    }
    for (uint c = 0; c < K; ++c) {
        y[c * prm.npad + i] = acc[c];
    }
}

kernel void pf_source(device const PanelRecord* panels [[buffer(0)]],
                      device const float* tx [[buffer(1)]], device const float* ty [[buffer(2)]],
                      device const float* tz [[buffer(3)]], device const float* sigma [[buffer(4)]],
                      device float2* b [[buffer(7)]], constant Params& prm [[buffer(8)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= prm.npad) {
        return;
    }
    const V3<float> t = make_v3(tx[i], ty[i], tz[i]);
    float2 acc[kMaxK];
    float part[kMaxK];
    for (uint c = 0; c < K; ++c) {
        acc[c] = float2(0.0f);
    }
    for (uint j0 = 0; j0 < prm.n; j0 += kTile) {
        for (uint c = 0; c < K; ++c) {
            part[c] = 0.0f;
        }
        const uint j1 = metal::min(prm.n, j0 + kTile);
        for (uint j = j0; j < j1; ++j) {
            const device PanelRecord& p = panels[j];
            const V3<float> area = v3(p.area);
            const float a = metal::precise::sqrt(pf::dot(area, area));
            const V3<float> r = t - v3(p.c);
            const float r2 = pf::dot(r, r);
            float h;
            if (r2 <= p.far2) {
                const V3<float> normal = area * (1.0f / a);
                h = pf::source_doublet(t, v3(p.v0), v3(p.v1), v3(p.v2), normal, area).source;
            } else {
                h = a * metal::precise::rsqrt(r2);
            }
            for (uint c = 0; c < K; ++c) {
                part[c] = metal::fma(h, sigma[c * prm.n + j], part[c]);
            }
        }
        for (uint c = 0; c < K; ++c) {
            acc[c] = add_ff(acc[c], part[c]);
        }
    }
    for (uint c = 0; c < K; ++c) {
        b[c * prm.npad + i] = acc[c];
    }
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
