// Derivatives of the panel kernels with respect to their source's positions, in closed form, for
// the fast backends' shape derivatives (Solver::gradient), where pairs are many: each costs about
// a velocity kernel. The rarer pairs (sources' exact kernels, thin sheets' rows) take dual
// numbers (dual.hpp) through the kernels themselves, which also test these.
//
// Moving a closed curve changes the solid angle it subtends at p by the flux of
// (p - x) / |p - x|^3 through the band it sweeps. Along an edge from a to b (relative to p), moved
// by (1 - s) da + s db, that is int_0^1 ((1 - s) da + s db) . (d(s) x l) / |d(s)|^3 ds with
// d(s) = a + s l, where d(s) x l = a x b throughout: so d Omega / d a = (a x b) / (ra (ra rb +
// a.b)) and d Omega / d b = (a x b) / (rb (ra rb + a.b)), Biot-Savart's segment (ring_segment)
// split between its ends. A piece of the boundary moved rigidly (a strip's ray) changes it by its
// own velocity, by translation invariance.
#pragma once

#include "panel.hpp"

namespace pf {

template <class T>
struct EndGrad {
    V3<T> a, b;
};

// d Omega / d a and d Omega / d b from one edge a -> b (relative to p, lengths ra and rb).
template <class T>
PF_FN EndGrad<T> edge_end_grad(V3<T> a, V3<T> b, T ra, T rb) {
    const V3<T> axb = cross(a, b);
    const T ab = ra * rb;
    const T adb = dot(a, b);
    // As ring_segment: ab + a.b cancels near the segment between its ends.
    const T denom = pf_select(adb < T(0.0f), pf_div(dot(axb, axb), ab - adb), ab + adb);
    const T inv = pf_div(T(1.0f), pf_max(ab * denom, T(1e-37f)));
    return {axb * (rb * inv), axb * (ra * inv)};
}

template <class T>
struct VertexGrad {
    V3<T> v0, v1, v2;
};

// d Omega / d v_k of a triangle's solid angle, from its vertices relative to p (d_k = v_k - p):
// their sum is -grad_p Omega (solid_angle_grad_d).
template <class T>
PF_FN VertexGrad<T> solid_angle_vertex_grad(V3<T> d0, V3<T> d1, V3<T> d2) {
    const T r0 = pf_sqrt(dot(d0, d0)), r1 = pf_sqrt(dot(d1, d1)), r2 = pf_sqrt(dot(d2, d2));
    const EndGrad<T> e0 = edge_end_grad(d0, d1, r0, r1);
    const EndGrad<T> e1 = edge_end_grad(d1, d2, r1, r2);
    const EndGrad<T> e2 = edge_end_grad(d2, d0, r2, r0);
    return {e0.a + e2.b, e0.b + e1.a, e1.b + e2.a};
}

// d Omega / d a and d Omega / d b of a wake strip's solid angle (solid_angle_strip_r), from da =
// a - p, l = b - a and its direction e: the edge's parts, and each end's ray, which moves with it.
template <class T>
PF_FN EndGrad<T> strip_end_grad(V3<T> da, V3<T> l, V3<T> e) {
    const V3<T> db = da + l;
    const T ra = pf_sqrt(dot(da, da)), rb = pf_sqrt(dot(db, db));
    EndGrad<T> g = edge_end_grad(da, db, ra, rb);
    g.a = g.a - semi_infinite_line(da, ra, e);
    g.b = g.b + semi_infinite_line(db, rb, e);
    return g;
}

// The point forms' (solid_angle_far, source_far) d/dv_k, the panel's centroid c and area vector A
// moving with its vertices: r = p - c, o_k the vertices relative to c, n the unit normal and
// `area` |A|. A's derivative along v_k, contracted with x, is (v_{k+1} - v_{k+2}) x x / 2.
template <class T>
PF_FN VertexGrad<T> point_doublet_vertex_grad(V3<T> r, V3<T> area, V3<T> o0, V3<T> o1,
                                              V3<T> o2) {
    const T inv = pf_rsqrt(dot(r, r));
    const T inv3 = inv * inv * inv;
    const V3<T> x = r * (T(0.5f) * inv3);
    // the centroid's part: -grad_p / 3
    const V3<T> c = (area * inv3 - r * (T(3.0f) * dot(area, r) * inv3 * inv * inv)) *
                    (T(-1.0f) / T(3.0f));
    return {cross(o1 - o2, x) + c, cross(o2 - o0, x) + c, cross(o0 - o1, x) + c};
}

// d S / d v_k of a triangle's source potential S = int_T 1/R dA (source_doublet_d's), from its
// vertices relative to p, its unit normal n and area vector A n. With N_k vertex k's hat function,
// moving v_k by dv moves the points of T by N_k dv, so dS = int_T N_k dv . grad_x (1/R) dA. Its
// part in the plane, by parts, is the boundary's int N_k nu / R ds less int (1/R) grad N_k dA,
// which the area's own change cancels; its part along n is h int_T N_k / R^3 dA. On edge e from a
// to b (F its int 1/R ds, l its length, la = t.(a - p)), int (s / l) / R ds = (rb - ra - la F) /
// l; over T, with p' p's foot on the plane and the edge opposite v_k (length l, nu . d = a),
// N_k(p') = a l / 2A and grad N_k = -nu l / 2A, and int_T h (x - p') / R^3 dA = -h sum nu F.
template <class T>
PF_FN VertexGrad<T> source_vertex_grad(V3<T> d0, V3<T> d1, V3<T> d2, V3<T> normal, V3<T> area) {
    const V3<T> d[3] = {d0, d1, d2};
    const T r[3] = {pf_sqrt(dot(d[0], d[0])), pf_sqrt(dot(d[1], d[1])), pf_sqrt(dot(d[2], d[2]))};
    const T h = T(0.0f) - dot(normal, d[0]);
    const T omega = solid_angle_r(d[0], d[1], d[2], r[0], r[1], r[2], area);
    V3<T> nu[3];
    T a[3], len[3], from[3], to[3];  // each edge's a and length, and its ends' shares of F
    V3<T> sum_nuF = make_v3(T(0.0f), T(0.0f), T(0.0f));
    for (int k = 0; k < 3; ++k) {
        const int k1 = k == 2 ? 0 : k + 1;
        const V3<T> e = d[k1] - d[k];
        const T len2 = dot(e, e);
        const T inv_len = pf_rsqrt(len2);
        const V3<T> t = e * inv_len;
        nu[k] = cross(t, normal);
        a[k] = dot(nu[k], d[k]);
        len[k] = len2 * inv_len;
        const T la = dot(t, d[k]);
        const T F = edge_log(r[k], r[k1], la, dot(t, d[k1]), a[k] * a[k] + h * h, len[k]);
        to[k] = (r[k1] - r[k] - la * F) * inv_len;
        from[k] = F - to[k];
        sum_nuF = sum_nuF + nu[k] * F;
    }
    const T inv_2a = pf_rsqrt(dot(area, area)) * T(0.5f);
    V3<T> g[3];
    for (int k = 0; k < 3; ++k) {
        const int k1 = k == 2 ? 0 : k + 1, k2 = k == 0 ? 2 : k - 1;
        const T tilt = len[k1] * inv_2a * (a[k1] * omega + h * dot(nu[k1], sum_nuF));
        g[k] = nu[k] * from[k] + nu[k2] * to[k2] + normal * tilt;
    }
    return {g[0], g[1], g[2]};
}

template <class T>
PF_FN VertexGrad<T> point_source_vertex_grad(V3<T> r, T area, V3<T> normal, V3<T> o0, V3<T> o1,
                                             V3<T> o2) {
    const T inv = pf_rsqrt(dot(r, r));
    const V3<T> x = normal * (T(0.5f) * inv);
    const V3<T> c = r * (area * inv * inv * inv / T(3.0f));
    return {cross(o1 - o2, x) + c, cross(o2 - o0, x) + c, cross(o0 - o1, x) + c};
}

// Both point forms' d/dv_k times the strengths, sigma S - mu Omega, are e_k x x + c with e_k =
// o_{k+1} - o_{k+2} (point_doublet_vertex_grad's and point_source_vertex_grad's): linear in x and
// c, so a panel's terms from many targets can sum x and c (vertex_terms) before the products.
template <class T>
struct PointTerms {
    V3<T> x, c;
};

template <class T>
PF_FN PointTerms<T> point_vertex_terms(V3<T> r, V3<T> area, T size, V3<T> normal, T mu, T sigma) {
    const T inv = pf_rsqrt(dot(r, r));
    const T inv3 = inv * inv * inv;
    const V3<T> x = normal * (T(0.5f) * inv * sigma) - r * (T(0.5f) * inv3 * mu);
    const V3<T> c = r * (size * inv3 * sigma / T(3.0f)) +
                    (area * inv3 - r * (T(3.0f) * dot(area, r) * inv3 * inv * inv)) *
                        (mu / T(3.0f));
    return {x, c};
}

template <class T>
PF_FN VertexGrad<T> vertex_terms(V3<T> x, V3<T> c, V3<T> o0, V3<T> o1, V3<T> o2) {
    return {cross(o1 - o2, x) + c, cross(o2 - o0, x) + c, cross(o0 - o1, x) + c};
}

}  // namespace pf
