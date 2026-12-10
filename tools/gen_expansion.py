#!/usr/bin/env python3
"""Writes src/kernels/expansion.hpp: the treecode's Taylor coefficients as straight-line code.

The coefficients a_k(r) of 1/|r - h| in h, for the multi-indices k of order |k| <= p, follow from
a_0 = 1/|r| by the recurrence (Lindsay & Krasny 2001, for the Coulomb kernel)

    a_k = ((2m - 1)/m sum_i r_i a_{k - e_i} - (m - 1)/m sum_i a_{k - 2 e_i}) / |r|^2,  m = |k|,

where terms with a negative index are absent. Unrolled, they compile to the same code for the CPU
SIMD batches, CUDA and Metal (whose C++14 subset has no `if constexpr` to unroll it with).

The terms are ordered by order m, then by k_x and k_y descending, as in src/backends/treecode.hpp.

    python3 tools/gen_expansion.py 4 > src/kernels/expansion.hpp
"""

import sys


def terms(p):
    return [(x, y, m - x - y) for m in range(p + 1) for x in range(m, -1, -1)
            for y in range(m - x, -1, -1)]


def literal(v):
    s = f"{v:.9g}"
    return s + "f" if "." in s else s + ".0f"


def constants(top):
    """The recurrence's constants c_m = (2m - 1)/m and d_m = (m - 1)/m for m in [2, top)."""
    return [
        f"    const T c{m} = T({literal((2 * m - 1) / m)}), d{m} = T({literal((m - 1) / m)});"
        for m in range(2, top)
    ]


def recurrence(p, arr, indent="    "):
    """Lines computing arr[i] = a_k for the terms of order <= p (arr[0] = inv_r set by the caller),
    with i2 = 1/|r|^2 and c_m, d_m in scope."""
    ks = terms(p)
    index = {k: i for i, k in enumerate(ks)}
    axes = "xyz"
    out = []
    for i, k in enumerate(ks):
        m = sum(k)
        if m == 0:
            continue
        first = []
        second = []
        for ax in range(3):
            k1 = list(k)
            k1[ax] -= 1
            if k1[ax] >= 0:
                first.append(f"r.{axes[ax]} * {arr}[{index[tuple(k1)]}]")
            k2 = list(k)
            k2[ax] -= 2
            if k2[ax] >= 0:
                second.append(f"{arr}[{index[tuple(k2)]}]")
        s1 = " + ".join(first)
        if m > 1:
            s1 = f"c{m} * ({s1})"
        expr = s1
        if second:
            s2 = " + ".join(second)
            s2 = f"({s2})" if len(second) > 1 else s2
            expr = f"{s1} - d{m} * {s2}"
        out.append(f"{indent}{arr}[{i}] = ({expr}) * i2;")
    return out


def monomial_lines(p):
    """Lines setting b.m[i] = h^k for the terms of order <= p, each from one of lower order."""
    ks = terms(p)
    index = {k: i for i, k in enumerate(ks)}
    out = ["    b.m[0] = T(1.0f);"]
    for i, k in enumerate(ks[1:], 1):
        ax = next(a for a in range(3) if k[a] > 0)
        k1 = list(k)
        k1[ax] -= 1
        out.append(f"    b.m[{i}] = b.m[{index[tuple(k1)]}] * h.{'xyz'[ax]};")
    return out


def strip_coefficients(p, arr):
    """Lines computing arr[i] = b_k, the Taylor coefficients in h of G(r - h) = -ln(R - z) for the
    terms of order <= p, in the frame where the strips stream along z (a local array a of the 1/R
    coefficients to order p - 1 is declared). inv_r = 1/|r| and r in scope.

    A strip of unit doublet strength sheds a line of doublets from each point of its edge, and
    int_0^inf ds / |r - s z| = -ln(R - z) + const: G, the semi-infinite line source. Its z
    derivative is 1/R, so b_k = -a_(k - e_z) / k_z for k_z >= 1, a the coefficients of 1/R. The
    others (k_z = 0) follow from G as a function of s = x^2 + y^2 at fixed z: with
    delta = -2 x h_x - 2 y h_y + h_x^2 + h_y^2, G(s + delta) = sum_j g_j delta^j. In the scaled
    variable v = delta / x0, x0 = R^2 u and u = 1 - z/R (formed as s / (R (R + z)) downstream,
    without cancellation), the series of x0 / (R (R - z)) = -2 x0 dG/ds is that of 1 / xh with
    xh = 1 + (1 + u)/2 v - sum_(j >= 2) c_j u^(j - 1) (z/R) v^j, c_j = binom(1/2, j); so every term
    is of the size of the result: none overflows float where it does not.
    """
    ks = terms(p)
    index = {k: i for i, k in enumerate(ks)}
    out = [f"    T a[{len(terms(p - 1))}];", "    const T i2 = inv_r * inv_r;"]
    out.extend(constants(p))
    out.append("    a[0] = inv_r;")
    out.extend(recurrence(p - 1, "a"))
    sub = {k: i for i, k in enumerate(terms(p - 1))}
    out.append("    const T s = r.x * r.x + r.y * r.y;")
    out.append("    const T zeta = r.z * inv_r;")
    out.append("    const T u = pf_select(r.z > T(0.0f), s * inv_r * pf_div(T(1.0f), "
               "(s + r.z * r.z) * inv_r + r.z),")
    out.append("                          T(1.0f) - zeta);")
    out.append("    const T Z = pf_div(i2, u);")
    out.append("    const T X = T(-2.0f) * r.x * Z, Y = T(-2.0f) * r.y * Z;")
    from math import comb, factorial
    c = [1.0]
    for j in range(1, p):
        c.append(c[-1] * (0.5 - (j - 1)) / j)
    # xh_1 .. xh_(p-1); yh_0 = 1, yh_1 .. yh_(p-1); g_j = -yh_(j-1) / (2 j)
    out.append("    const T x1 = T(0.5f) * (T(1.0f) + u);")
    tp = "u"
    for j in range(2, p):
        out.append(f"    const T x{j} = T({literal(-c[j])}) * {tp} * zeta;")
        tp = f"{tp} * u"
    for j in range(1, p):
        terms_y = [f"x{i} * y{j - i}" if j - i > 0 else f"x{i}" for i in range(1, j + 1)]
        out.append(f"    const T y{j} = T(0.0f) - ({' + '.join(terms_y)});")
    out.append("    const T g1 = T(-0.5f);")
    for j in range(2, p + 1):
        out.append(f"    const T g{j} = T({literal(-1 / (2 * j))}) * y{j - 1};")
    for v, top in (("X", p), ("Y", p), ("Z", p // 2)):  # Z^(C + D), 2 (C + D) <= p
        for e in range(2, top + 1):
            out.append(f"    const T {v}{e} = {v}{e - 1 if e > 2 else ''} * {v};")
    for i, k in enumerate(ks):
        if k[2] >= 1:
            k1 = (k[0], k[1], k[2] - 1)
            coef = "" if k[2] == 1 else f"T({literal(1 / k[2])}) * "
            out.append(f"    {arr}[{i}] = T(0.0f) - {coef}a[{sub[k1]}];")
            continue
        if sum(k) == 0:
            out.append(f"    {arr}[{i}] = T(0.0f);")
            continue
        parts = []
        for A in range(k[0] + 1):
            for B in range(k[1] + 1):
                if (k[0] - A) % 2 or (k[1] - B) % 2:
                    continue
                C, D = (k[0] - A) // 2, (k[1] - B) // 2
                j = A + B + C + D
                mult = factorial(j) // (factorial(A) * factorial(B) * factorial(C) * factorial(D))
                f = [f"g{j}"]
                for v, e in (("X", A), ("Y", B), ("Z", C + D)):
                    if e:
                        f.append(v if e == 1 else f"{v}{e}")
                if mult != 1:
                    f.insert(0, f"T({mult}.0f)")
                parts.append(" * ".join(f))
        line = f"    {arr}[{i}] = {' + '.join(parts)};"
        if len(line) > 100:
            lines = [f"    {arr}[{i}] = {parts[0]}"]
            for piece in parts[1:]:
                if len(lines[-1]) + len(piece) + 3 > 99:
                    lines.append(f"        + {piece}")
                else:
                    lines[-1] += f" + {piece}"
            lines[-1] += ";"
            out.extend(lines)
        else:
            out.append(line)
    return out


def derivative_lines(ks, index_hi, src, dst):
    """Lines setting dst[i] = q . grad of the coefficient of term i,
    -sum_j q_j (k_j + 1) src[k + e_j], src holding the coefficients to one order more than ks."""
    out = []
    for i, k in enumerate(ks):
        parts = []
        for ax in range(3):
            k1 = list(k)
            k1[ax] += 1
            coef = f"T({k[ax] + 1}.0f) * " if k[ax] > 0 else ""
            parts.append(f"{coef}q.{'xyz'[ax]} * {src}[{index_hi[tuple(k1)]}]")
        out.append(f"    {dst}[{i}] = T(0.0f) - ({' + '.join(parts)});")
    return out


def centre_functions(p):
    """The coefficients to order p + 1 that gradients take for clusters' centres."""
    k1s, k2s = terms(p + 1), terms(p + 2)
    index2 = {k: i for i, k in enumerate(k2s)}
    out = ["""// ---- Clusters' centres, for gradients. A cluster's truncated expansion at x,
// sum_(|k| <= p) a_k(x - c) m_k, depends on its centre c, the bounding box of its panels: with
// d a_k(x - c) / d c_i = (k_i + 1) a_(k + e_i) and d m_k / d c_i = -k_i m_(k - e_i), the sum's
// derivative telescopes to sum_(|k| = p) (k_i + 1) a_(k + e_i) m_k, its terms of order p + 1. The
// functions below give the coefficients to order p + 1 (those of order <= p as taylor and the like
// give them, then kExpansionExt - kExpansionTerms of order p + 1).
template <class T>
struct TaylorExt {
    T a[kExpansionExt];
};

// taylor's, to order p + 1.
template <class T>
PF_FN TaylorExt<T> taylor_ext(V3<T> r, T inv_r) {"""]
    out.append(f"    T a[{len(k1s)}];")
    out.append("    const T i2 = inv_r * inv_r;")
    out.extend(constants(p + 2))
    out.append("    a[0] = inv_r;")
    out.extend(recurrence(p + 1, "a"))
    out.append("""    TaylorExt<T> t;
    for (int i = 0; i < kExpansionExt; ++i) {
        t.a[i] = a[i];
    }
    return t;
}

// taylor_derivative's, to order p + 1.
template <class T>
PF_FN TaylorExt<T> taylor_derivative_ext(V3<T> r, T inv_r, V3<T> q) {""")
    out.append(f"    T a[{len(k2s)}];")
    out.append("    const T i2 = inv_r * inv_r;")
    out.extend(constants(p + 3))
    out.append("    a[0] = inv_r;")
    out.extend(recurrence(p + 2, "a"))
    out.append("    TaylorExt<T> t;")
    out.extend(derivative_lines(k1s, index2, "a", "t.a"))
    out.append("""    return t;
}

// strip_taylor's, to order p + 1.
template <class T>
PF_FN TaylorExt<T> strip_taylor_ext(V3<T> r, T inv_r) {""")
    out.append(f"    T b[{len(k1s)}];")
    out.extend(strip_coefficients(p + 1, "b"))
    out.append("""    TaylorExt<T> t;
    for (int i = 0; i < kExpansionExt; ++i) {
        t.a[i] = b[i];
    }
    return t;
}

// strip_taylor_derivative's, to order p + 1.
template <class T>
PF_FN TaylorExt<T> strip_taylor_derivative_ext(V3<T> r, T inv_r, V3<T> q) {""")
    out.append(f"    T b[{len(k2s)}];")
    out.extend(strip_coefficients(p + 2, "b"))
    out.append("    TaylorExt<T> t;")
    out.extend(derivative_lines(k1s, index2, "b", "t.a"))
    out.append("""    return t;
}
""")
    return out


def main():
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ks = terms(p)
    index = {k: i for i, k in enumerate(ks)}
    out = [f"""// Generated by tools/gen_expansion.py for order {p} ({len(ks)} terms); do not edit.
//
// The treecode's expansion: the Taylor coefficients a_k(r) of 1/|r - h| in h, for the multi-indices
// k of order |k| <= {p}, ordered as in src/backends/treecode.hpp. A cluster with moments m_k about
// its centre c has potential sum_k a_k(x - c) m_k at x.
#pragma once

#include "vec.hpp"

namespace pf {{

// An enum, since Metal allows no program-scope variables outside the constant address space.
enum {{ kExpansionOrder = {p}, kExpansionTerms = {len(ks)}, kExpansionExt = {len(terms(p + 1))} }};

template <class T>
struct Taylor {{
    T a[kExpansionTerms];
}};

// The coefficients at r, given 1/|r|.
template <class T>
PF_FN Taylor<T> taylor(V3<T> r, T inv_r) {{
    Taylor<T> t;
    const T i2 = inv_r * inv_r;"""]
    out.extend(constants(p + 1))
    out.append("    t.a[0] = inv_r;")
    axes = "xyz"
    out.extend(recurrence(p, "t.a"))
    out.append("""    return t;
}

// The coefficients of the directional derivative q . grad_x at x = c + r: b_k with
// q . grad sum_k a_k(r) m_k = sum_k b_k m_k. As a_k(r) depends on r - h,
// d a_k / d r_i = -(k_i + 1) a_(k + e_i), so b_k = -sum_i q_i (k_i + 1) a_(k + e_i), with the a to
// one order more.
template <class T>
PF_FN Taylor<T> taylor_derivative(V3<T> r, T inv_r, V3<T> q) {""")
    k1s = terms(p + 1)
    index1 = {k: i for i, k in enumerate(k1s)}
    out.append(f"    T a[{len(k1s)}];")
    out.append("    const T i2 = inv_r * inv_r;")
    out.extend(constants(p + 2))
    out.append("    a[0] = inv_r;")
    out.extend(recurrence(p + 1, "a"))
    out.append("    Taylor<T> t;")
    for i, k in enumerate(ks):
        parts = []
        for ax in range(3):
            k1 = list(k)
            k1[ax] += 1
            coef = f"T({k[ax] + 1}.0f) * " if k[ax] > 0 else ""
            parts.append(f"{coef}q.{axes[ax]} * a[{index1[tuple(k1)]}]")
        out.append(f"    t.a[{i}] = T(0.0f) - ({' + '.join(parts)});")
    out.append("""    return t;
}

// The gradient at x = c + r of a cluster's potential sum_k a_k(r) m_k, for moments read as m[k]
// (a pointer in any address space): grad_i = -sum_k (k_i + 1) a_(k + e_i) m_k, with the a to one
// order more. For field points, which need all three components.
template <class T, class M>
PF_FN V3<T> expansion_gradient(V3<T> r, T inv_r, M m) {""")
    out.append(f"    T a[{len(k1s)}];")
    out.append("    const T i2 = inv_r * inv_r;")
    out.extend(constants(p + 2))
    out.append("    a[0] = inv_r;")
    out.extend(recurrence(p + 1, "a"))
    out.append("    T gx = T(0.0f), gy = T(0.0f), gz = T(0.0f);")
    for i, k in enumerate(ks):
        out.append("    {")
        out.append(f"        const T mk = T(m[{i}]);")
        for ax in range(3):
            k1 = list(k)
            k1[ax] += 1
            factor = f"(T({k[ax] + 1}.0f) * mk)" if k[ax] > 0 else "mk"
            out.append(f"        g{axes[ax]} = g{axes[ax]} + a[{index1[tuple(k1)]}] * {factor};")
        out.append("    }")
    out.append("""    return make_v3(T(0.0f) - gx, T(0.0f) - gy, T(0.0f) - gz);
}

// A cluster's moments (one vector), for the GPUs' upward pass.
template <class T>
struct Moments {
    T m[kExpansionTerms];
};

// The moments of a doublet layer of unit strength on a flat panel with unit normal n, from its
// integrals b_k of h^k: sum_i n_i k_i b_{k - e_i}.
template <class T>
PF_FN Moments<T> doublet_moments(V3<T> n, Moments<T> b) {
    Moments<T> d;""")
    for i, k in enumerate(ks):
        parts = []
        for ax in range(3):
            if k[ax] > 0:
                k1 = list(k)
                k1[ax] -= 1
                coef = f"T({k[ax]}.0f) * " if k[ax] > 1 else ""
                parts.append(f"{coef}n.{axes[ax]} * b.m[{index[tuple(k1)]}]")
        out.append(f"    d.m[{i}] = {' + '.join(parts) if parts else 'T(0.0f)'};")
    out.append("""    return d;
}

// Moments m about a centre shifted to a centre at -d from it (d: the old centre relative to the
// new): sum_{l <= k} C(k, l) d^(k - l) m_l.
template <class T>
PF_FN Moments<T> shift_moments(V3<T> d, Moments<T> m) {""")
    # powers of d needed
    for ax in range(3):
        prev = None
        for e in range(2, p + 1):
            src = f"d.{axes[ax]}" if e == 2 else f"{axes[ax]}{e - 1}"
            out.append(f"    const T {axes[ax]}{e} = {src} * d.{axes[ax]};")
    out.append("    Moments<T> r;")

    def power(ax, e):
        return "" if e == 0 else (f"d.{axes[ax]}" if e == 1 else f"{axes[ax]}{e}")

    from math import comb
    for i, k in enumerate(ks):
        parts = []
        for l, kl in enumerate(ks):
            if any(kl[a] > k[a] for a in range(3)):
                continue
            b = comb(k[0], kl[0]) * comb(k[1], kl[1]) * comb(k[2], kl[2])
            factors = [power(a, k[a] - kl[a]) for a in range(3)]
            factors = [f for f in factors if f]
            if b != 1:
                factors.insert(0, f"T({b}.0f)")
            factors.append(f"m.m[{l}]")
            parts.append(" * ".join(factors))
        expr = " + ".join(parts)
        line = f"    r.m[{i}] = {expr};"
        # wrap long lines at the + signs
        if len(line) > 100:
            pieces = parts
            lines = [f"    r.m[{i}] = {pieces[0]}"]
            for piece in pieces[1:]:
                if len(lines[-1]) + len(piece) + 3 > 99:
                    lines.append(f"             + {piece}")
                else:
                    lines[-1] += f" + {piece}"
            lines[-1] += ";"
            out.extend(lines)
        else:
            out.append(line)
    out.append("""    return r;
}

// The transpose of shift_moments, for gradients: for cotangents L of the moments about the new
// centre, those of the moments about the old, sum_{k >= l} C(k, l) d^(k - l) L_k (the
// coefficients of sum_k L_k (h + d)^k in h).
template <class T>
PF_FN Moments<T> shift_moments_transposed(V3<T> d, Moments<T> L) {""")
    for ax in range(3):
        for e in range(2, p + 1):
            src = f"d.{axes[ax]}" if e == 2 else f"{axes[ax]}{e - 1}"
            out.append(f"    const T {axes[ax]}{e} = {src} * d.{axes[ax]};")
    out.append("    Moments<T> r;")
    for l, kl in enumerate(ks):
        parts = []
        for i, k in enumerate(ks):
            if any(kl[a] > k[a] for a in range(3)):
                continue
            b = comb(k[0], kl[0]) * comb(k[1], kl[1]) * comb(k[2], kl[2])
            factors = [f for f in (power(a, k[a] - kl[a]) for a in range(3)) if f]
            if b != 1:
                factors.insert(0, f"T({b}.0f)")
            factors.append(f"L.m[{i}]")
            parts.append(" * ".join(factors))
        line = f"    r.m[{l}] = {' + '.join(parts)};"
        if len(line) > 100:
            lines = [f"    r.m[{l}] = {parts[0]}"]
            for piece in parts[1:]:
                if len(lines[-1]) + len(piece) + 3 > 99:
                    lines.append(f"             + {piece}")
                else:
                    lines[-1] += f" + {piece}"
            lines[-1] += ";"
            out.extend(lines)
        else:
            out.append(line)
    out.append("""    return r;
}

// The monomials h^k of every term.
template <class T>
PF_FN Moments<T> monomials(V3<T> h) {
    Moments<T> b;""" + "\n" + "\n".join(monomial_lines(p)) + """
    return b;
}

// The integrals of h^k over a flat panel of area `area` about a centre: its centroid at h0 from
// the centre and its vertices at h0 + o_i. Radon's 7-point rule, exact to degree 5, whose points,
// as o_0 + o_1 + o_2 = 0, are the centroid and h0 + a o_i for two values of a.
template <class T>
PF_FN Moments<T> panel_integrals(V3<T> h0, V3<T> o0, V3<T> o1, V3<T> o2, T area) {
    const T s = pf_sqrt(T(15.0f));  // the rule's constants in T's precision, from sqrt(15)
    const T a1 = pf_div(T(1.0f) - s, T(7.0f)), a2 = pf_div(T(1.0f) + s, T(7.0f));
    const T w0 = pf_div(T(9.0f), T(40.0f)) * area;
    const T w1 = pf_div(T(155.0f) + s, T(1200.0f)) * area;
    const T w2 = pf_div(T(155.0f) - s, T(1200.0f)) * area;
    Moments<T> b = monomials(h0);
    for (int i = 0; i < kExpansionTerms; ++i) {
        b.m[i] *= w0;
    }
    const V3<T> o[3] = {o0, o1, o2};
    for (int v = 0; v < 3; ++v) {
        const Moments<T> m1 = monomials(h0 + o[v] * a1), m2 = monomials(h0 + o[v] * a2);
        for (int i = 0; i < kExpansionTerms; ++i) {
            b.m[i] += w1 * m1.m[i] + w2 * m2.m[i];
        }
    }
    return b;
}

// The moments about a centre of a wake strip of unit strength in the frame where it streams along
// z: its edge from h0 (relative to the centre) to h0 + l is a doublet layer of normal l x z, whose
// integrals along the edge Gauss-Legendre's 3 points take exactly (to degree 5).
template <class T>
PF_FN Moments<T> strip_moments(V3<T> h0, V3<T> l) {
    const T g = T(0.112701665f), wc = T(0.444444444f), we = T(0.277777778f);
    const Moments<T> m0 = monomials(h0 + l * g), m1 = monomials(h0 + l * T(0.5f)),
                     m2 = monomials(h0 + l * (T(1.0f) - g));
    Moments<T> b;
    for (int i = 0; i < kExpansionTerms; ++i) {
        b.m[i] = we * (m0.m[i] + m2.m[i]) + wc * m1.m[i];
    }
    return doublet_moments(make_v3(l.y, T(0.0f) - l.x, T(0.0f)), b);
}

// ---- Wake strips: clusters of semi-infinite doublet strips streaming along one direction, in the
// frame where it is z. A strip's moments are a doublet layer's along its edge, l x z for normal,
// and the cluster's potential at x = c + r is sum_k b_k(r) m_k, b_k the coefficients of
// G(r - h) = -ln(R - z) (strip_coefficients in tools/gen_expansion.py). The series converges with
// the cluster's radius over x's distance from the ray c + s z, s >= 0, and a doublet layer's
// error, relative to its potential, as the p-th power of that.

// The coefficients at r, given 1/|r|.
template <class T>
PF_FN Taylor<T> strip_taylor(V3<T> r, T inv_r) {""")
    out.append(f"    T b[{len(ks)}];")
    out.extend(strip_coefficients(p, "b"))
    out.append("    Taylor<T> t;")
    for i in range(len(ks)):
        out.append(f"    t.a[{i}] = b[{i}];")
    out.append("""    return t;
}

// The coefficients of the directional derivative q . grad_x, as taylor_derivative's.
template <class T>
PF_FN Taylor<T> strip_taylor_derivative(V3<T> r, T inv_r, V3<T> q) {""")
    out.append(f"    T b[{len(k1s)}];")
    out.extend(strip_coefficients(p + 1, "b"))
    out.append("    Taylor<T> t;")
    for i, k in enumerate(ks):
        parts = []
        for ax in range(3):
            k1 = list(k)
            k1[ax] += 1
            coef = f"T({k[ax] + 1}.0f) * " if k[ax] > 0 else ""
            parts.append(f"{coef}q.{axes[ax]} * b[{index1[tuple(k1)]}]")
        out.append(f"    t.a[{i}] = T(0.0f) - ({' + '.join(parts)});")
    out.append("""    return t;
}

// The gradient of a strip cluster's potential, as expansion_gradient's.
template <class T, class M>
PF_FN V3<T> strip_expansion_gradient(V3<T> r, T inv_r, M m) {""")
    out.append(f"    T b[{len(k1s)}];")
    out.extend(strip_coefficients(p + 1, "b"))
    out.append("    T gx = T(0.0f), gy = T(0.0f), gz = T(0.0f);")
    for i, k in enumerate(ks):
        if sum(k) == 0:
            continue  # a doublet layer has no monopole moment
        out.append("    {")
        out.append(f"        const T mk = T(m[{i}]);")
        for ax in range(3):
            k1 = list(k)
            k1[ax] += 1
            factor = f"(T({k[ax] + 1}.0f) * mk)" if k[ax] > 0 else "mk"
            out.append(f"        g{axes[ax]} = g{axes[ax]} + b[{index1[tuple(k1)]}] * {factor};")
        out.append("    }")
    out.append("""    return make_v3(T(0.0f) - gx, T(0.0f) - gy, T(0.0f) - gz);
}
""")
    out.extend(centre_functions(p))
    out.append("}  // namespace pf\n")
    sys.stdout.write("\n".join(out))


if __name__ == "__main__":
    main()
