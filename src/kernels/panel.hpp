// Influence of constant-strength source and doublet distributions on flat triangles.
//
// Conventions. A panel has vertices v0, v1, v2, counter-clockwise seen from the fluid, so its unit
// normal n points into the fluid. For a field point P, h = n.(P - v0) is the height above the panel
// plane. All quantities are the integrals themselves, without the 1/(4 pi) factor:
//
//   solid angle   Omega(P) = int_T  h / R^3 dS     (doublet potential, in [-2 pi, 2 pi], > 0 above)
//   source        S(P)     = int_T  1 / R   dS     (source potential, > 0)
//
// The perturbation potential of doublets mu and sources sigma on the surface is then
//   phi(P) = (1/4pi) sum_j mu_j Omega_j(P) - (1/4pi) sum_j sigma_j S_j(P).
//
// Formulas and their floating-point rewrites are in docs/kernels.md. In short: the solid angle is
// van Oosterom & Strackee's single-atan2 form with the numerator taken from the precomputed area
// vector; the source uses PAN AIR's cancellation-free edge logarithms (Johnson 1980, Eq. D.60); the
// doublet velocity is the vortex ring around the panel (Maskew 1987, Eq. 36).
#pragma once

#include "fastmath.hpp"
#include "vec.hpp"

namespace pf {

// Signed solid angle of triangle (p's foot on the plane, a, b) seen from p, from a and b relative
// to p, their lengths, the panel's unit normal and |h|; s is the sign of h. Never cancels: with the
// foot as a vertex the denominator is a sum of non-negative terms.
template <class T>
PF_FN T fan_angle(V3<T> a, V3<T> b, T ra, T rb, V3<T> normal, T abs_h, T s) {
    const V3<T> axb = cross(a, b);
    const T ab = ra * rb;
    const T adb = dot(a, b);
    // ab + a.b cancels when p lies near the edge between its ends; use |a x b|^2 / (ab - a.b).
    const T c = pf_select(adb < T(0.0f), pf_div(dot(axb, axb), ab - adb), ab + adb);
    return pf_atan2(s * dot(normal, axb), c + abs_h * (ra + rb));
}

// Solid angle of a triangle from its vertices relative to p (d_k = v_k - p) and their lengths r_k.
// Van Oosterom & Strackee's single atan2 is cheap but loses accuracy when p is close to an edge
// compared with the edge's length (near slivers): its numerator and denominator are then both small
// differences of terms of size r0 r1 r2, and the result is wrong by about 8 eps r0 r1 r2 / |num,
// den|. Where that would exceed about 80 eps the fan about p's foot on the plane is used instead,
// which costs three atan2 but never cancels.
template <class T>
PF_FN T solid_angle_r(V3<T> d0, V3<T> d1, V3<T> d2, T r0, T r1, T r2, V3<T> area) {
    const T scale = r0 * r1 * r2;
    const T den = scale + dot(d0, d1) * r2 + dot(d0, d2) * r1 + dot(d1, d2) * r0;
    // d0.(d1 x d2) = d0.((v1 - v0) x (v2 - v0)) = -2 A h: no triple product of long vectors.
    const T num = T(-2.0f) * dot(area, d0);
    T omega = T(2.0f) * pf_atan2(num, den);
    const auto ill = num * num + den * den < T(1e-2f) * scale * scale;
    if (pf_any(ill)) {
        const V3<T> normal = area * pf_rsqrt(dot(area, area));
        const T h = T(0.0f) - dot(normal, d0);
        const T s = pf_select(h < T(0.0f), T(-1.0f), T(1.0f));
        const T abs_h = pf_abs(h);
        const T fan = fan_angle(d0, d1, r0, r1, normal, abs_h, s) +
                      fan_angle(d1, d2, r1, r2, normal, abs_h, s) +
                      fan_angle(d2, d0, r2, r0, normal, abs_h, s);
        omega = pf_select(ill, T(2.0f) * fan, omega);
    }
    return omega;
}

// Solid angle of triangle (v0, v1, v2) seen from p. `area` is the area vector A n.
template <class T>
PF_FN T solid_angle(V3<T> p, V3<T> v0, V3<T> v1, V3<T> v2, V3<T> area) {
    const V3<T> d0 = v0 - p, d1 = v1 - p, d2 = v2 - p;
    return solid_angle_r(d0, d1, d2, pf_sqrt(dot(d0, d0)), pf_sqrt(dot(d1, d1)),
                         pf_sqrt(dot(d2, d2)), area);
}

// Integral of 1/R along edge a -> b, given distances ra = |a - p|, rb = |b - p|, the projections
// la = t.(a - p), lb = t.(b - p) on the unit edge direction t, and g2, the squared distance from p
// to the edge line. One logarithm, with no cancellation near the edge line (PAN AIR's branches).
template <class T>
PF_FN T edge_log(T ra, T rb, T la, T lb, T g2, T len) {
    const auto spans = (la < T(0.0f)) & (lb > T(0.0f));  // foot of the perpendicular on the edge
    const T tiny = T(1e-20f) * len * len;
    const T num = pf_select(spans, (ra - la) * (rb + lb), rb + pf_abs(lb));
    const T den = pf_select(spans, pf_max(g2, tiny), pf_max(ra + pf_abs(la), tiny));
    const T sgn = pf_select(spans | (lb > T(0.0f)), T(1.0f), T(-1.0f));
    return sgn * pf_log(pf_div(num, den));
}

template <class T>
struct SourceDoublet {
    T omega;            // solid angle (doublet potential)
    T source;           // source potential
    V3<T> source_grad;  // gradient of the source potential at p
};

// Source potential and its gradient, and the solid angle, of one triangle at p. `normal` is the
// unit normal n and `area` the area vector A n. The gradient is singular on the panel's edges.
template <class T>
PF_FN SourceDoublet<T> source_doublet(V3<T> p, V3<T> v0, V3<T> v1, V3<T> v2, V3<T> normal,
                                      V3<T> area) {
    const V3<T> d[3] = {v0 - p, v1 - p, v2 - p};
    const T r[3] = {pf_sqrt(dot(d[0], d[0])), pf_sqrt(dot(d[1], d[1])), pf_sqrt(dot(d[2], d[2]))};
    const T h = T(0.0f) - dot(normal, d[0]);
    const T omega = solid_angle_r(d[0], d[1], d[2], r[0], r[1], r[2], area);

    T sum_aF = T(0.0f);
    V3<T> sum_nuF = make_v3(T(0.0f), T(0.0f), T(0.0f));
    for (int k = 0; k < 3; ++k) {
        const int k1 = k == 2 ? 0 : k + 1;
        const V3<T> e = d[k1] - d[k];
        const T len2 = dot(e, e);
        const T inv_len = pf_rsqrt(len2);
        const V3<T> t = e * inv_len;
        const V3<T> nu = cross(t, normal);  // in-plane, pointing out of the triangle
        const T a = dot(nu, d[k]);          // > 0 when p projects inside this edge
        const T la = dot(t, d[k]);
        const T lb = dot(t, d[k1]);
        const T F = edge_log(r[k], r[k1], la, lb, a * a + h * h, len2 * inv_len);
        sum_aF = sum_aF + a * F;
        sum_nuF = sum_nuF + nu * F;
    }
    SourceDoublet<T> out;
    out.omega = omega;
    out.source = sum_aF - h * omega;
    out.source_grad =
        make_v3(T(0.0f) - sum_nuF.x - omega * normal.x, T(0.0f) - sum_nuF.y - omega * normal.y,
                T(0.0f) - sum_nuF.z - omega * normal.z);
    return out;
}

// Biot-Savart velocity of a unit-strength straight vortex segment, without 1/(4 pi), with a and b
// the segment's ends relative to p and ra, rb their lengths. Singular only on the segment itself.
template <class T>
PF_FN V3<T> ring_segment(V3<T> a, V3<T> b, T ra, T rb) {
    const V3<T> axb = cross(a, b);
    const T ab = ra * rb;
    const T adb = dot(a, b);
    // ab + a.b cancels when p lies near the segment between its ends; use |a x b|^2/(ab - a.b).
    const T denom = pf_select(adb < T(0.0f), pf_div(dot(axb, axb), ab - adb), ab + adb);
    const T scale = pf_div(ra + rb, pf_max(ab * denom, T(1e-37f)));
    return axb * scale;
}

// Gradient of the solid angle of triangle (v0, v1, v2) at p: the velocity per unit doublet strength
// is this divided by 4 pi.
template <class T>
PF_FN V3<T> solid_angle_grad(V3<T> p, V3<T> v0, V3<T> v1, V3<T> v2) {
    const V3<T> d0 = v0 - p, d1 = v1 - p, d2 = v2 - p;
    const T r0 = pf_sqrt(dot(d0, d0)), r1 = pf_sqrt(dot(d1, d1)), r2 = pf_sqrt(dot(d2, d2));
    const V3<T> s =
        ring_segment(d0, d1, r0, r1) + ring_segment(d1, d2, r1, r2) + ring_segment(d2, d0, r2, r0);
    return make_v3(T(0.0f) - s.x, T(0.0f) - s.y, T(0.0f) - s.z);
}

// Solid angle of the semi-infinite strip with edge a -> b streaming to infinity along the unit
// vector e (a, b, infinity counter-clockwise about its normal). The two far vertices project to e
// on the unit sphere, so the strip subtends the spherical triangle (a^, b^, e).
template <class T>
PF_FN T solid_angle_strip(V3<T> p, V3<T> a, V3<T> b, V3<T> e) {
    const V3<T> da = a - p, db = b - p;
    const V3<T> ua = da * pf_rsqrt(dot(da, da)), ub = db * pf_rsqrt(dot(db, db));
    const T num = T(0.0f) - dot(ua, cross(ub, e));
    const T den = T(1.0f) + dot(ua, ub) + dot(ua, e) + dot(ub, e);
    return T(2.0f) * pf_atan2(num, den);
}

// Biot-Savart velocity (without 1/(4 pi)) of a unit vortex from x0 to infinity along e, with
// d = x0 - p: (e x r) / (|r| (|r| - e.r)), r = -d.
template <class T>
PF_FN V3<T> semi_infinite_line(V3<T> d, T rd, V3<T> e) {
    const V3<T> exr = cross(d, e);  // e x r with r = -d
    const T er = T(0.0f) - dot(e, d);
    // |r| - e.r cancels downstream of x0; there use |e x r|^2 / (|r| + e.r).
    const T gap = pf_select(er > T(0.0f), pf_div(dot(exr, exr), rd + er), rd - er);
    return exr * pf_div(T(1.0f), pf_max(rd * gap, T(1e-37f)));
}

// Gradient of solid_angle_strip at p.
template <class T>
PF_FN V3<T> solid_angle_strip_grad(V3<T> p, V3<T> a, V3<T> b, V3<T> e) {
    const V3<T> da = a - p, db = b - p;
    const T ra = pf_sqrt(dot(da, da)), rb = pf_sqrt(dot(db, db));
    const V3<T> s = ring_segment(da, db, ra, rb) + semi_infinite_line(db, rb, e) -
                    semi_infinite_line(da, ra, e);
    return make_v3(T(0.0f) - s.x, T(0.0f) - s.y, T(0.0f) - s.z);
}

// Far-field forms: the panel as a point doublet and a point source at its centroid c, accurate to
// O((size/distance)^2) relative.
template <class T>
PF_FN T solid_angle_far(V3<T> p, V3<T> c, V3<T> area) {
    const V3<T> r = p - c;
    const T inv_r = pf_rsqrt(dot(r, r));
    return dot(area, r) * inv_r * inv_r * inv_r;
}

template <class T>
PF_FN T source_far(V3<T> p, V3<T> c, T area) {
    const V3<T> r = p - c;
    return area * pf_rsqrt(dot(r, r));
}

template <class T>
PF_FN V3<T> solid_angle_grad_far(V3<T> p, V3<T> c, V3<T> area) {
    const V3<T> r = p - c;
    const T inv_r = pf_rsqrt(dot(r, r));
    const T inv_r3 = inv_r * inv_r * inv_r;
    const T k = T(3.0f) * dot(area, r) * inv_r3 * inv_r * inv_r;
    return area * inv_r3 - r * k;
}

template <class T>
PF_FN V3<T> source_grad_far(V3<T> p, V3<T> c, T area) {
    const V3<T> r = p - c;
    const T inv_r = pf_rsqrt(dot(r, r));
    return r * (T(0.0f) - area * inv_r * inv_r * inv_r);
}

}  // namespace pf
