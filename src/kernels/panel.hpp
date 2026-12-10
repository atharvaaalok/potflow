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
//
// The _r and _d forms take positions relative to the target (d = v - p): the fast backends form
// those from points relative to each source panel's reference point, so that float keeps its
// precision at the panel's own scale (src/backends/panel_data.hpp).
#pragma once

#include "fastmath.hpp"
#include "ff.hpp"
#include "vec.hpp"

namespace pf {

// Signed solid angle of triangle (p's foot on the plane, a, b) seen from p, from a and b relative
// to p, their cross product and dot product, their lengths, the panel's unit normal and |h|; s is
// the sign of h. Never cancels: with the foot as a vertex the denominator is a sum of non-negative
// terms.
template <class T>
PF_FN T fan_angle_x(V3<T> axb, T adb, T ra, T rb, V3<T> normal, T abs_h, T s) {
    const T ab = ra * rb;
    // ab + a.b cancels when p lies near the edge between its ends; use |a x b|^2 / (ab - a.b).
    const T c = pf_select(adb < T(0.0f), pf_div(dot(axb, axb), ab - adb), ab + adb);
    return pf_atan2(s * dot(normal, axb), c + abs_h * (ra + rb));
}

template <class T>
PF_FN T fan_angle(V3<T> a, V3<T> b, T ra, T rb, V3<T> normal, T abs_h, T s) {
    return fan_angle_x(cross(a, b), dot(a, b), ra, rb, normal, abs_h, s);
}

// The precise-path policy of solid_angle_r for targets already exact enough: none.
struct NoPrecise {
    template <class T, class M>
    PF_FN T operator()(T omega, M) const {
        return omega;
    }
};

// Solid angle of a triangle from its vertices relative to p (d_k = v_k - p) and their lengths r_k.
// Van Oosterom & Strackee's single atan2 is cheap but loses accuracy when p is close to an edge
// compared with the edge's length (near slivers): its numerator and denominator are then both small
// differences of terms of size r0 r1 r2, and the result is wrong by about 8 eps r0 r1 r2 / |num,
// den|. Where that would exceed about 80 eps the fan about p's foot on the plane is used instead,
// which costs three atan2 but never cancels. Within 1e-4 of the scale of a singular configuration
// (p next to an edge's line, or next to the plane just outside the triangle) float positions no
// longer determine the result, wherever they are measured from: those lanes take
// precise(omega, lanes), which recomputes them from positions to about 48 bits (a thin wing's
// swept trailing edge: 0.2% of its circulation, from 0.2 such pairs per target).
template <class T, class Precise>
PF_FN T solid_angle_r(V3<T> d0, V3<T> d1, V3<T> d2, T r0, T r1, T r2, V3<T> area,
                      Precise precise) {
    const T scale = r0 * r1 * r2;
    const T den = scale + dot(d0, d1) * r2 + dot(d0, d2) * r1 + dot(d1, d2) * r0;
    // d0.(d1 x d2) = d0.((v1 - v0) x (v2 - v0)) = -2 A h: no triple product of long vectors.
    const T num = T(-2.0f) * dot(area, d0);
    T omega = T(2.0f) * pf_atan2(num, den);
    const T q = num * num + den * den;
    const auto ill = q < T(1e-2f) * scale * scale;
    if (pf_any(ill)) {
        const V3<T> normal = area * pf_rsqrt(dot(area, area));
        const T h = T(0.0f) - dot(normal, d0);
        const T s = pf_select(h < T(0.0f), T(-1.0f), T(1.0f));
        const T abs_h = pf_abs(h);
        const T fan = fan_angle(d0, d1, r0, r1, normal, abs_h, s) +
                      fan_angle(d1, d2, r1, r2, normal, abs_h, s) +
                      fan_angle(d2, d0, r2, r0, normal, abs_h, s);
        omega = pf_select(ill, T(2.0f) * fan, omega);
        const auto very = q < T(1e-8f) * scale * scale;
        if (pf_any(very)) {
            omega = precise(omega, very);
        }
    }
    return omega;
}

template <class T>
PF_FN T solid_angle_r(V3<T> d0, V3<T> d1, V3<T> d2, T r0, T r1, T r2, V3<T> area) {
    return solid_angle_r(d0, d1, d2, r0, r1, r2, area, NoPrecise());
}

// Solid angle of triangle (v0, v1, v2) seen from p. `area` is the area vector A n.
template <class T>
PF_FN T solid_angle(V3<T> p, V3<T> v0, V3<T> v1, V3<T> v2, V3<T> area) {
    const V3<T> d0 = v0 - p, d1 = v1 - p, d2 = v2 - p;
    return solid_angle_r(d0, d1, d2, pf_sqrt(dot(d0, d0)), pf_sqrt(dot(d1, d1)),
                         pf_sqrt(dot(d2, d2)), area);
}

// The solid angle of a triangle at p from positions to about 48 bits, for solid_angle_r's precise
// path on GPUs without double precision: p's offset dd from the panel's reference point and the
// vertices' offsets o_k from it as float pairs, and the area vector. The fan's cross products and
// p's height (from the triple product) are formed in float-float, where they do not cancel, and
// rounded.
template <class T>
PF_FN T solid_angle_ff(V3F<T> dd, V3F<T> o0, V3F<T> o1, V3F<T> o2, V3<T> area) {
    const V3F<T> d0 = o0 - dd, d1 = o1 - dd, d2 = o2 - dd;
    const V3F<T> x12 = cross(d1, d2);
    const T triple = rounded(dot(d0, x12));  // -2 A h
    const V3<T> f0 = rounded(d0), f1 = rounded(d1), f2 = rounded(d2);
    const T r0 = pf_sqrt(dot(f0, f0)), r1 = pf_sqrt(dot(f1, f1)), r2 = pf_sqrt(dot(f2, f2));
    const T a2 = dot(area, area);
    const V3<T> normal = area * pf_rsqrt(a2);
    const T h = T(0.0f) - pf_div(triple, T(2.0f) * pf_sqrt(a2));
    const T s = pf_select(h < T(0.0f), T(-1.0f), T(1.0f));
    const T abs_h = pf_abs(h);
    const T fan = fan_angle_x(rounded(cross(d0, d1)), dot(f0, f1), r0, r1, normal, abs_h, s) +
                  fan_angle_x(rounded(x12), dot(f1, f2), r1, r2, normal, abs_h, s) +
                  fan_angle_x(rounded(cross(d2, d0)), dot(f2, f0), r2, r0, normal, abs_h, s);
    return T(2.0f) * fan;
}

// solid_angle_r's precise path in double (D), for backends that have it: p's offset dd from the
// panel's reference point and the vertices' offsets o_k from it, each to about 48 bits (two floats
// summed exactly in double).
template <class D>
PF_FN D solid_angle_precise(V3<D> dd, V3<D> o0, V3<D> o1, V3<D> o2) {
    const V3<D> d0 = o0 - dd, d1 = o1 - dd, d2 = o2 - dd;
    const V3<D> area = cross(o1 - o0, o2 - o0) * D(0.5);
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
    const T sgn = pf_select(spans | (lb > T(0.0f)), T(1.0f), T(-1.0f));
    // Off the edge la and lb have sgn's sign, so sgn l is |l|, exactly; at l = 0 it is the side the
    // branch's own formula holds on, which derivatives (dual.hpp) need: the foot on an edge's end
    // is common (a tip's cap, a box's faces).
    const T num = pf_select(spans, (ra - la) * (rb + lb), rb + sgn * lb);
    const T den = pf_select(spans, pf_max(g2, tiny), pf_max(ra + sgn * la, tiny));
    return sgn * pf_log(pf_div(num, den));
}

template <class T>
struct SourceDoublet {
    T omega;            // solid angle (doublet potential)
    T source;           // source potential
    V3<T> source_grad;  // gradient of the source potential at p
};

// Source potential and its gradient, and the solid angle, of one triangle, from its vertices
// relative to p (d_k = v_k - p). `normal` is the unit normal n and `area` the area vector A n. The
// gradient is singular on the panel's edges.
template <class T>
PF_FN SourceDoublet<T> source_doublet_d(V3<T> d0, V3<T> d1, V3<T> d2, V3<T> normal, V3<T> area) {
    const V3<T> d[3] = {d0, d1, d2};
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

// The same at p from the vertices.
template <class T>
PF_FN SourceDoublet<T> source_doublet(V3<T> p, V3<T> v0, V3<T> v1, V3<T> v2, V3<T> normal,
                                      V3<T> area) {
    return source_doublet_d(v0 - p, v1 - p, v2 - p, normal, area);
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

// Gradient of the solid angle of a triangle at p from its vertices relative to p: the velocity
// per unit doublet strength is this divided by 4 pi.
template <class T>
PF_FN V3<T> solid_angle_grad_d(V3<T> d0, V3<T> d1, V3<T> d2) {
    const T r0 = pf_sqrt(dot(d0, d0)), r1 = pf_sqrt(dot(d1, d1)), r2 = pf_sqrt(dot(d2, d2));
    const V3<T> s =
        ring_segment(d0, d1, r0, r1) + ring_segment(d1, d2, r1, r2) + ring_segment(d2, d0, r2, r0);
    return make_v3(T(0.0f) - s.x, T(0.0f) - s.y, T(0.0f) - s.z);
}

template <class T>
PF_FN V3<T> solid_angle_grad(V3<T> p, V3<T> v0, V3<T> v1, V3<T> v2) {
    return solid_angle_grad_d(v0 - p, v1 - p, v2 - p);
}

// Solid angle of the semi-infinite strip with edge a -> b streaming to infinity along the unit
// vector e (a, b, infinity counter-clockwise about its normal), seen from p; a, the edge l = b - a
// and p as two floats each (a + a_lo, ...), and 1 / |l|^2. The strip subtends the spherical
// triangle (a^, b^, e), with da = a - p and db = da + l: van Oosterom & Strackee's formula on it is
//   tan(Omega / 2) = -a^.(b^ x e) / (1 + a^.b^ + (a^ + b^).e),
// which cancels where p is near the edge's line between its ends, just upstream of a trailing
// edge (where a wing's last panels sit): there a^ + b^ is small, 1 + a^.b^ = |a^ + b^|^2 / 2. Lanes
// with 1 + a^.b^ < 0.1 (a few targets per strip) form a^ + b^ = S / (ra rb) instead from p's offset
// w from the line (da = w - alpha l, w.l = 0): S = (ra + rb) w + l (ra (1 - alpha) - alpha rb), and
// between the ends ra (1 - alpha) - alpha rb = w^2 (1 - 2 alpha) / (ra (1 - alpha) + alpha rb).
// Then tan(Omega / 2) = e.(l x w) / (|S|^2 / g + S.e) with g = 2 ra rb > 0, whose terms atan2 takes
// times g. The angle about the line is w's direction: w is formed from da and l to about 48 bits,
// since their rounding alone would turn it by eps |l| / |w| (on a fine wing's last panels, 1e-4
// rad, which moved the lift by 0.1%). Every sum that ra and rb enter has terms of one sign, so
// their 23-bit reciprocal square roots suffice.
template <class T>
PF_FN T solid_angle_strip_r(V3<T> a, V3<T> a_lo, V3<T> l, V3<T> l_lo, T inv_l2, V3<T> p,
                            V3<T> p_lo, V3<T> e) {
    const V3<T> da = (a - p) + (a_lo - p_lo);
    const V3<T> db = da + l;
    const T ra2 = dot(da, da), rb2 = dot(db, db);
    const T ia = pf_rsqrt(ra2), ib = pf_rsqrt(rb2);
    const V3<T> ua = da * ia, ub = db * ib;
    const T c = T(1.0f) + dot(ua, ub);
    T omega = T(2.0f) * pf_atan2(T(0.0f) - dot(ua, cross(ub, e)), c + dot(ua + ub, e));
    const auto near = c < T(0.1f);
    if (pf_any(near)) {
        const FF<T> dx = ff_diff(a.x, a_lo.x, p.x, p_lo.x);
        const FF<T> dy = ff_diff(a.y, a_lo.y, p.y, p_lo.y);
        const FF<T> dz = ff_diff(a.z, a_lo.z, p.z, p_lo.z);
        const T ra = ra2 * ia, rb = rb2 * ib;
        const T alpha = T(0.0f) - dot(make_v3(dx.hi, dy.hi, dz.hi), l) * inv_l2;
        // da + alpha l with one rounding of its large part: alpha's own rounding moves w along l,
        // removed next
        V3<T> w = make_v3(pf_fma(l.x, alpha, dx.hi) + pf_fma(l_lo.x, alpha, dx.lo),
                          pf_fma(l.y, alpha, dy.hi) + pf_fma(l_lo.y, alpha, dy.lo),
                          pf_fma(l.z, alpha, dz.hi) + pf_fma(l_lo.z, alpha, dz.lo));
        w = w - l * (dot(w, l) * inv_l2);
        const T ends = ra * (T(1.0f) - alpha) - alpha * rb;
        const T inner =
            pf_div(dot(w, w) * (T(1.0f) - T(2.0f) * alpha), ra * (T(1.0f) - alpha) + alpha * rb);
        const T k = pf_select((alpha >= T(0.0f)) & (alpha <= T(1.0f)), inner, ends);
        const V3<T> S = w * (ra + rb) + l * k;
        const T g = T(2.0f) * ra * rb;
        omega = pf_select(near,
                          T(2.0f) * pf_atan2(g * dot(e, cross(l, w)), dot(S, S) + g * dot(S, e)),
                          omega);
    }
    return omega;
}

template <class T>
PF_FN T solid_angle_strip(V3<T> p, V3<T> a, V3<T> b, V3<T> e) {
    const V3<T> l = b - a;
    const V3<T> zero = make_v3(T(0.0f), T(0.0f), T(0.0f));
    return solid_angle_strip_r(a, zero, l, zero, pf_div(T(1.0f), dot(l, l)), p, zero, e);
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

// Gradient of solid_angle_strip_r at p.
template <class T>
PF_FN V3<T> solid_angle_strip_grad_r(V3<T> da, V3<T> l, V3<T> e) {
    const V3<T> db = da + l;
    const T ra = pf_sqrt(dot(da, da)), rb = pf_sqrt(dot(db, db));
    const V3<T> s = ring_segment(da, db, ra, rb) + semi_infinite_line(db, rb, e) -
                    semi_infinite_line(da, ra, e);
    return make_v3(T(0.0f) - s.x, T(0.0f) - s.y, T(0.0f) - s.z);
}

template <class T>
PF_FN V3<T> solid_angle_strip_grad(V3<T> p, V3<T> a, V3<T> b, V3<T> e) {
    return solid_angle_strip_grad_r(a - p, b - a, e);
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
