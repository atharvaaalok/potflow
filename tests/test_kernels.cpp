// The panel kernels against brute-force quadrature, finite differences and closed-surface
// identities.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <tuple>
#include <vector>

#include "backends/treecode.hpp"
#include "kernels/panel.hpp"
#include "potflow/shapes.hpp"

using pf::V3;

namespace {

constexpr double kPi = std::numbers::pi;

template <class T>
V3<T> v3(double x, double y, double z) {
    return pf::make_v3(T(x), T(y), T(z));
}

struct Triangle {
    V3<double> a, b, c;
    [[nodiscard]] V3<double> area() const { return pf::cross(b - a, c - a) * 0.5; }
    [[nodiscard]] V3<double> normal() const {
        const V3<double> n = area();
        return n * (1.0 / std::sqrt(pf::dot(n, n)));
    }
    [[nodiscard]] V3<double> centroid() const { return (a + b + c) * (1.0 / 3.0); }
};

// Integrates f over the triangle with the 7-point degree-5 rule on each of 4^levels sub-triangles.
template <class F>
double integrate(const Triangle& t, int levels, F f) {
    if (levels > 0) {
        const V3<double> ab = (t.a + t.b) * 0.5, bc = (t.b + t.c) * 0.5, ca = (t.c + t.a) * 0.5;
        return integrate({t.a, ab, ca}, levels - 1, f) + integrate({ab, t.b, bc}, levels - 1, f) +
               integrate({ca, bc, t.c}, levels - 1, f) + integrate({ab, bc, ca}, levels - 1, f);
    }
    const V3<double> n = t.area();
    const double area = std::sqrt(pf::dot(n, n));
    // Dunavant degree-5 rule.
    const double w0 = 0.225, w1 = 0.132394152788506, w2 = 0.125939180544827;
    const double a1 = 0.059715871789770, b1 = 0.470142064105115;
    const double a2 = 0.797426985353087, b2 = 0.101286507323456;
    auto at = [&](double l0, double l1, double l2) { return f(t.a * l0 + t.b * l1 + t.c * l2); };
    const double s = w0 * at(1.0 / 3, 1.0 / 3, 1.0 / 3) +
                     w1 * (at(a1, b1, b1) + at(b1, a1, b1) + at(b1, b1, a1)) +
                     w2 * (at(a2, b2, b2) + at(b2, a2, b2) + at(b2, b2, a2));
    return s * area;
}

const Triangle kTri{{0.1, -0.2, 0.05}, {1.3, 0.1, -0.1}, {0.4, 0.9, 0.2}};

std::vector<V3<double>> field_points() {
    const V3<double> c = kTri.centroid(), n = kTri.normal();
    return {
        c + n * 0.7,                         // above
        c - n * 0.3,                         // below
        kTri.a + n * 0.25,                   // above a vertex
        (kTri.a + kTri.b) * 0.5 + n * -0.2,  // below an edge midpoint
        v3<double>(2.5, 1.5, -0.4),          // off to the side
        v3<double>(-1.0, -0.5, 0.8),
        kTri.b + (kTri.b - kTri.c) * 0.5 + n * 0.02,  // near the plane, outside the panel
    };
}

}  // namespace

TEST_CASE("solid angle and source potential match quadrature") {
    const V3<double> n = kTri.normal(), area = kTri.area();
    for (const V3<double>& p : field_points()) {
        auto h_over_r3 = [&](V3<double> x) {
            const V3<double> r = p - x;
            const double d = std::sqrt(pf::dot(r, r));
            return pf::dot(n, r) / (d * d * d);
        };
        auto one_over_r = [&](V3<double> x) {
            const V3<double> r = p - x;
            return 1.0 / std::sqrt(pf::dot(r, r));
        };
        const double omega_q = integrate(kTri, 5, h_over_r3);
        const double source_q = integrate(kTri, 5, one_over_r);
        const auto k = pf::source_doublet(p, kTri.a, kTri.b, kTri.c, n, area);
        CHECK(k.omega == doctest::Approx(omega_q).epsilon(1e-7));
        CHECK(pf::solid_angle(p, kTri.a, kTri.b, kTri.c, area) == doctest::Approx(k.omega));
        CHECK(k.source == doctest::Approx(source_q).epsilon(1e-7));
    }
}

TEST_CASE("velocity kernels are the gradients of the potentials") {
    const V3<double> n = kTri.normal(), area = kTri.area();
    const double h = 1e-5;
    for (const V3<double>& p : field_points()) {
        const V3<double> axes[3] = {v3<double>(1, 0, 0), v3<double>(0, 1, 0), v3<double>(0, 0, 1)};
        const V3<double> grad_omega = pf::solid_angle_grad(p, kTri.a, kTri.b, kTri.c);
        const auto k = pf::source_doublet(p, kTri.a, kTri.b, kTri.c, n, area);
        double fd_omega[3], fd_source[3];
        for (int i = 0; i < 3; ++i) {
            const auto plus = pf::source_doublet(p + axes[i] * h, kTri.a, kTri.b, kTri.c, n, area);
            const auto minus = pf::source_doublet(p - axes[i] * h, kTri.a, kTri.b, kTri.c, n, area);
            fd_omega[i] = (plus.omega - minus.omega) / (2 * h);
            fd_source[i] = (plus.source - minus.source) / (2 * h);
        }
        const double scale_o =
            std::abs(fd_omega[0]) + std::abs(fd_omega[1]) + std::abs(fd_omega[2]);
        const double scale_s =
            std::abs(fd_source[0]) + std::abs(fd_source[1]) + std::abs(fd_source[2]);
        CHECK(grad_omega.x == doctest::Approx(fd_omega[0]).scale(scale_o).epsilon(1e-6));
        CHECK(grad_omega.y == doctest::Approx(fd_omega[1]).scale(scale_o).epsilon(1e-6));
        CHECK(grad_omega.z == doctest::Approx(fd_omega[2]).scale(scale_o).epsilon(1e-6));
        CHECK(k.source_grad.x == doctest::Approx(fd_source[0]).scale(scale_s).epsilon(1e-6));
        CHECK(k.source_grad.y == doctest::Approx(fd_source[1]).scale(scale_s).epsilon(1e-6));
        CHECK(k.source_grad.z == doctest::Approx(fd_source[2]).scale(scale_s).epsilon(1e-6));
    }
}

TEST_CASE("panel limits: just above and below the centroid, and the self source") {
    const V3<double> n = kTri.normal(), area = kTri.area(), c = kTri.centroid();
    CHECK(pf::solid_angle(c + n * 1e-9, kTri.a, kTri.b, kTri.c, area) == doctest::Approx(2 * kPi));
    CHECK(pf::solid_angle(c - n * 1e-9, kTri.a, kTri.b, kTri.c, area) == doctest::Approx(-2 * kPi));
    // In the plane at the centroid the source potential is finite and matches the limit.
    const double on = pf::source_doublet(c, kTri.a, kTri.b, kTri.c, n, area).source;
    const double near = pf::source_doublet(c + n * 1e-7, kTri.a, kTri.b, kTri.c, n, area).source;
    CHECK(on == doctest::Approx(near).epsilon(1e-6));
    // In the plane outside the panel the solid angle vanishes.
    CHECK(std::abs(pf::solid_angle(kTri.a * 2.0 - c, kTri.a, kTri.b, kTri.c, area)) < 1e-12);
}

TEST_CASE("solid angles of a closed surface sum to -4pi inside, 0 outside, -2pi on it") {
    const potflow::TriMesh m = potflow::shapes::sphere(1.0, 3);
    auto vert = [&](std::uint32_t i) {
        const auto& v = m.vertices[i];
        return v3<double>(v.x, v.y, v.z);
    };
    auto sum_at = [&](V3<double> p, std::size_t skip) {
        double s = 0.0;
        for (std::size_t f = 0; f < m.num_faces(); ++f) {
            if (f == skip) {
                continue;
            }
            const auto a = vert(m.faces[f][0]), b = vert(m.faces[f][1]), c = vert(m.faces[f][2]);
            s += pf::solid_angle(p, a, b, c, pf::cross(b - a, c - a) * 0.5);
        }
        return s;
    };
    CHECK(sum_at(v3<double>(0.1, -0.2, 0.3), SIZE_MAX) == doctest::Approx(-4 * kPi));
    CHECK(std::abs(sum_at(v3<double>(1.5, 0.2, -0.7), SIZE_MAX)) < 1e-10);
    const auto& f0 = m.faces[17];
    const V3<double> c = (vert(f0[0]) + vert(f0[1]) + vert(f0[2])) * (1.0 / 3.0);
    CHECK(sum_at(c, 17) == doctest::Approx(-2 * kPi).epsilon(1e-9));
}

TEST_CASE("far-field forms converge to the exact kernels at second order") {
    const V3<double> n = kTri.normal(), area = kTri.area(), c = kTri.centroid();
    const double a = std::sqrt(pf::dot(area, area));
    const V3<double> dir = pf::make_v3(0.48, -0.6, 0.64);
    double prev_err = 0.0;
    for (double dist : {10.0, 20.0, 40.0}) {
        const V3<double> p = c + dir * dist;
        const auto k = pf::source_doublet(p, kTri.a, kTri.b, kTri.c, n, area);
        const double err_o = std::abs(pf::solid_angle_far(p, c, area) / k.omega - 1);
        const double err_s = std::abs(pf::source_far(p, c, a) / k.source - 1);
        CHECK(err_o < 2.0 / (dist * dist));
        CHECK(err_s < 2.0 / (dist * dist));
        if (prev_err > 0) {
            CHECK(err_o < prev_err / 3.0);
        }
        prev_err = err_o;
        const V3<double> g = pf::solid_angle_grad(p, kTri.a, kTri.b, kTri.c);
        const V3<double> gf = pf::solid_angle_grad_far(p, c, area);
        const V3<double> sg = pf::source_grad_far(p, c, a);
        CHECK(std::sqrt(pf::dot(g - gf, g - gf) / pf::dot(g, g)) < 4.0 / (dist * dist));
        CHECK(std::sqrt(pf::dot(k.source_grad - sg, k.source_grad - sg) /
                        pf::dot(k.source_grad, k.source_grad)) < 4.0 / (dist * dist));
    }
}

TEST_CASE("float kernels agree with double to single precision") {
    const V3<double> n = kTri.normal(), area = kTri.area();
    auto f = [](V3<double> v) { return pf::make_v3(float(v.x), float(v.y), float(v.z)); };
    for (const V3<double>& p : field_points()) {
        const auto kd = pf::source_doublet(p, kTri.a, kTri.b, kTri.c, n, area);
        const auto kf = pf::source_doublet(f(p), f(kTri.a), f(kTri.b), f(kTri.c), f(n), f(area));
        CHECK(kf.omega == doctest::Approx(kd.omega).epsilon(2e-5));
        CHECK(kf.source == doctest::Approx(kd.source).epsilon(2e-5));
    }
}

TEST_CASE("poly_atan2 and poly_log are accurate to a few float ulp") {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-10.f, 10.f);
    float worst_atan = 0.f;
    for (int i = 0; i < 200000; ++i) {
        const float y = u(rng), x = u(rng);
        const double exact = std::atan2(double(y), double(x));
        worst_atan = std::max(worst_atan, float(std::abs(pf::poly_atan2(y, x) - exact)));
    }
    CHECK(worst_atan < 1e-6f);
    CHECK(pf::poly_atan2(0.f, 0.f) == 0.f);
    CHECK(pf::poly_atan2(0.f, -1.f) == doctest::Approx(kPi));
    CHECK(pf::poly_atan2(-1.f, 0.f) == doctest::Approx(-kPi / 2));

    float worst_log = 0.f;
    std::uniform_real_distribution<float> e(-30.f, 30.f);
    for (int i = 0; i < 200000; ++i) {
        const float x = std::exp2(e(rng));
        const double exact = std::log(double(x));
        const float got = pf::poly_log<float, std::int32_t>(x);
        worst_log =
            std::max(worst_log, float(std::abs(got - exact) / std::max(1.0, std::abs(exact))));
    }
    CHECK(worst_log < 4e-7f);
}

TEST_CASE("semi-infinite wake strip matches a very long panel pair and its gradient") {
    const V3<double> a = v3<double>(0.2, -0.3, 0.05), b = v3<double>(0.1, 0.6, -0.02);
    const V3<double> e = v3<double>(0.96, 0.0, 0.28);
    const double len = 1e5;
    const V3<double> a2 = a + e * len, b2 = b + e * len;
    auto area = [](V3<double> p, V3<double> q, V3<double> r) {
        return pf::cross(q - p, r - p) * 0.5;
    };
    const V3<double> pts[] = {v3<double>(0.5, 0.1, 0.4), v3<double>(-0.4, 0.2, -0.1),
                              v3<double>(3.0, 0.2, 0.9), v3<double>(2.0, -1.0, 0.5)};
    for (const V3<double>& p : pts) {
        const double finite = pf::solid_angle(p, a, b, b2, area(a, b, b2)) +
                              pf::solid_angle(p, a, b2, a2, area(a, b2, a2));
        CHECK(pf::solid_angle_strip(p, a, b, e) == doctest::Approx(finite).epsilon(1e-6));
        const double h = 1e-6;
        const V3<double> g = pf::solid_angle_strip_grad(p, a, b, e);
        const V3<double> axes[3] = {v3<double>(1, 0, 0), v3<double>(0, 1, 0), v3<double>(0, 0, 1)};
        const double gv[3] = {g.x, g.y, g.z};
        for (int i = 0; i < 3; ++i) {
            const double fd = (pf::solid_angle_strip(p + axes[i] * h, a, b, e) -
                               pf::solid_angle_strip(p - axes[i] * h, a, b, e)) /
                              (2 * h);
            CHECK(gv[i] == doctest::Approx(fd).epsilon(1e-6).scale(1));
        }
    }
}

TEST_CASE("solid angle stays accurate in float near a sliver's long edge") {
    // A trailing-edge-like sliver, 100 times longer than wide, seen from points just off its
    // plane near the long edges: van Oosterom's single atan2 loses three digits in float here.
    const V3<double> a = v3<double>(0, -0.13, 0), b = v3<double>(0.004, -0.13, 0.0006),
                     c = v3<double>(0.004, 0.26, 0.0006);
    const V3<double> area = pf::cross(b - a, c - a) * 0.5;
    auto f = [](V3<double> v) { return pf::make_v3(float(v.x), float(v.y), float(v.z)); };
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-1, 1);
    double worst = 0;
    for (int i = 0; i < 2000; ++i) {
        const V3<double> p =
            v3<double>(0.002 + 0.004 * u(rng), 0.3 * u(rng), 0.0003 + 0.001 * u(rng));
        const double exact = pf::solid_angle(p, a, b, c, area);
        const float got = pf::solid_angle(f(p), f(a), f(b), f(c), f(area));
        worst = std::max(worst, std::abs(got - exact));
    }
    CHECK(worst < 2e-5);
}

TEST_CASE("wake strip stays accurate in float near its edge, far from the origin") {
    // Points just upstream of a trailing edge, 1e-5 to 0.1 of its length from the edge's line and
    // 1000 chords from the origin, with positions as two floats each as the fast backends hold
    // them. Float differences of absolute positions put such points on the wrong side of the
    // sheet (an error of 2 pi).
    const V3<double> origin = v3<double>(1000, -500, 200);
    const V3<double> e = v3<double>(1, 0, 0.05) * (1 / std::sqrt(1.0025));
    auto split = [](V3<double> v, V3<float>& hi, V3<float>& lo) {
        hi = pf::make_v3(float(v.x), float(v.y), float(v.z));
        lo = pf::make_v3(float(v.x - hi.x), float(v.y - hi.y), float(v.z - hi.z));
    };
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(-1, 1), u01(0, 1);
    double worst = 0;
    for (int i = 0; i < 4000; ++i) {
        const V3<double> a = origin + v3<double>(u(rng), u(rng), 0.1 * u(rng));
        const V3<double> l = v3<double>(0.3 * u(rng), 0.2 + 0.1 * u01(rng), 0.05 * u(rng));
        V3<double> off = v3<double>(-1 - u01(rng), 0.3 * u(rng), 0.3 * u(rng));
        off = off - l * (pf::dot(off, l) / pf::dot(l, l));
        off = off * (std::pow(10.0, -5 + 4 * u01(rng)) * std::sqrt(pf::dot(l, l) / pf::dot(off, off)));
        const V3<double> p = a + l * (0.05 + 0.9 * u01(rng)) + off;
        const double exact = pf::solid_angle_strip(p, a, a + l, e);
        V3<float> ah, al, lh, ll, ph, pl, eh, el;
        split(a, ah, al);
        split(l, lh, ll);
        split(p, ph, pl);
        split(e, eh, el);
        const float got = pf::solid_angle_strip_r(ah, al, lh, ll, float(1 / pf::dot(l, l)), ph, pl, eh);
        worst = std::max(worst, std::abs(got - exact));
    }
    CHECK(worst < 1e-5);
}

using namespace potflow;

TEST_CASE("treecode expansion: Taylor series of 1/|r - h| in the treecode's term order") {
    // sum_k a_k(r) h^k against 1/|r - h|: the error is O((|h| / |r|)^(p + 1)).
    const pf::V3<double> r = pf::make_v3(0.9, -1.3, 2.1);
    const double rn = std::sqrt(pf::dot(r, r));
    const pf::Taylor<double> t = pf::taylor(r, 1.0 / rn);
    for (const double s : {0.05, 0.1, 0.2}) {
        const pf::V3<double> h = pf::make_v3(0.6 * s * rn, 0.48 * s * rn, -0.64 * s * rn);
        double sum = 0;
        for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
            const auto& k = detail::kTerms.k[i];
            sum += t.a[i] * std::pow(h.x, k[0]) * std::pow(h.y, k[1]) * std::pow(h.z, k[2]);
        }
        const pf::V3<double> d = r - h;
        const double exact = 1.0 / std::sqrt(pf::dot(d, d));
        CHECK(std::abs(sum - exact) < 2 * std::pow(s, detail::kTreeOrder + 1) * exact);
    }
}

TEST_CASE("treecode expansion: a panel's integrals of h^k, exact to degree 5") {
    // An exact rule gives a triangle's integrals as the sum of its four midpoint triangles'; the
    // zeroth is its area and the first its area times its centroid.
    using V = pf::V3<double>;
    auto integrals = [](V a, V b, V c) {
        const V g = (a + b + c) * (1.0 / 3);
        const V n = pf::cross(b - a, c - a);
        return pf::panel_integrals(g, a - g, b - g, c - g, 0.5 * std::sqrt(pf::dot(n, n)));
    };
    const V a = pf::make_v3(0.3, -0.2, 0.5), b = pf::make_v3(-0.4, 0.1, 0.2);
    const V c = pf::make_v3(0.1, 0.6, -0.3);
    const V ab = (a + b) * 0.5, bc = (b + c) * 0.5, ca = (c + a) * 0.5;
    const pf::Moments<double> whole = integrals(a, b, c);
    pf::Moments<double> parts{};
    for (const pf::Moments<double>& m : {integrals(a, ab, ca), integrals(ab, b, bc),
                                         integrals(ca, bc, c), integrals(ab, bc, ca)}) {
        for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
            parts.m[i] += m.m[i];
        }
    }
    const double area = whole.m[0];
    for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
        CHECK(std::abs(whole.m[i] - parts.m[i]) < 1e-14);
    }
    const V g = (a + b + c) * (1.0 / 3);
    const double gv[3] = {g.x, g.y, g.z};
    for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
        const auto& k = detail::kTerms.k[i];
        if (k[0] + k[1] + k[2] == 1) {
            const std::size_t x = k[0] == 1 ? 0 : (k[1] == 1 ? 1 : 2);
            CHECK(whole.m[i] == doctest::Approx(area * gv[x]).epsilon(1e-12));
        }
    }
    const V n = pf::cross(b - a, c - a);
    CHECK(area == doctest::Approx(0.5 * std::sqrt(pf::dot(n, n))).epsilon(1e-15));
}

TEST_CASE("treecode expansion: moment shifts and doublet layers") {
    // Point weights q_j at y_j: moments about c1, shifted to c2, equal the moments about c2.
    const std::vector<std::array<double, 4>> pts = {
        {0.3, -0.2, 0.5, 1.5}, {-0.4, 0.1, 0.2, -0.7}, {0.1, 0.6, -0.3, 2.0}};
    auto moments = [&](pf::V3<double> c) {
        pf::Moments<double> m{};
        for (const auto& p : pts) {
            for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
                const auto& k = detail::kTerms.k[i];
                m.m[i] += p[3] * std::pow(p[0] - c.x, k[0]) * std::pow(p[1] - c.y, k[1]) *
                          std::pow(p[2] - c.z, k[2]);
            }
        }
        return m;
    };
    const pf::V3<double> c1 = pf::make_v3(0.1, 0.2, -0.1), c2 = pf::make_v3(-0.3, 0.5, 0.4);
    const pf::Moments<double> shifted = pf::shift_moments(c1 - c2, moments(c1));
    const pf::Moments<double> direct = moments(c2);
    for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
        CHECK(shifted.m[i] == doctest::Approx(direct.m[i]).epsilon(1e-12));
    }
    // The transposed shift (gradients' downward pass): <S m, L> = <m, S^T L> for any L.
    pf::Moments<double> L{};
    for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
        L.m[i] = std::sin(1.0 + 0.7 * static_cast<double>(i));
    }
    const pf::Moments<double> m1 = moments(c1);
    const pf::Moments<double> back = pf::shift_moments_transposed(c1 - c2, L);
    double forward = 0, transposed = 0, scale = 0;
    for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
        forward += shifted.m[i] * L.m[i];
        transposed += m1.m[i] * back.m[i];
        scale += std::abs(shifted.m[i] * L.m[i]);
    }
    CHECK(std::abs(forward - transposed) <= 1e-14 * scale);
    // A doublet layer's moments are n . grad_h(h^k) integrated: sum_i n_i k_i b_{k - e_i}.
    const pf::V3<double> n = pf::make_v3(0.6, 0.0, 0.8);
    const pf::Moments<double> b = moments(c1);
    const pf::Moments<double> d = pf::doublet_moments(n, b);
    for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
        double want = 0;
        const double nv[3] = {n.x, n.y, n.z};
        for (std::size_t x = 0; x < 3; ++x) {
            const int lower = detail::kTerms.minus1[i][x];
            if (lower < detail::kTreeTerms) {
                want += nv[x] * detail::kTerms.k[i][x] * b.m[lower];
            }
        }
        CHECK(d.m[i] == doctest::Approx(want).epsilon(1e-12));
    }
}

TEST_CASE("treecode expansion: to order p + 1, and a centre's derivative") {
    const V3<double> r = pf::make_v3(0.9, -1.3, 2.1), q = pf::make_v3(0.3, 0.8, -0.5);
    using Ext = pf::TaylorExt<double>;
    const auto inv = [](V3<double> x) { return 1.0 / std::sqrt(pf::dot(x, x)); };
    const Ext a = pf::taylor_ext(r, inv(r)), aq = pf::taylor_derivative_ext(r, inv(r), q);
    const Ext b = pf::strip_taylor_ext(r, inv(r)),
              bq = pf::strip_taylor_derivative_ext(r, inv(r), q);
    // Up to order p, the terms taylor and the like give.
    const pf::Taylor<double> a0 = pf::taylor(r, inv(r)), aq0 = pf::taylor_derivative(r, inv(r), q);
    const pf::Taylor<double> b0 = pf::strip_taylor(r, inv(r));
    const pf::Taylor<double> bq0 = pf::strip_taylor_derivative(r, inv(r), q);
    for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
        CHECK(a.a[i] == doctest::Approx(a0.a[i]).epsilon(1e-14));
        CHECK(aq.a[i] == doctest::Approx(aq0.a[i]).epsilon(1e-14));
        CHECK(b.a[i] == doctest::Approx(b0.a[i]).epsilon(1e-14));
        CHECK(bq.a[i] == doctest::Approx(bq0.a[i]).epsilon(1e-14));
    }
    // Of order p + 1, from d a_k / d r_i = -(k_i + 1) a_(k + e_i) at order p; and the derivatives
    // along q of all of them, by central differences. The strips' have no k = 0 term (doublet
    // layers have no monopole moment).
    const double h = 1e-5;
    const auto step = [&](V3<double> d, auto f) {
        const V3<double> rp = r + d * h, rm = r - d * h;
        const Ext ep = f(rp, inv(rp)), em = f(rm, inv(rm));
        Ext g{};
        for (std::size_t i = 0; i < detail::kTreeExt; ++i) {
            g.a[i] = (ep.a[i] - em.a[i]) / (2 * h);
        }
        return g;
    };
    const auto plain = [](V3<double> x, double ir) { return pf::taylor_ext(x, ir); };
    const auto strip = [](V3<double> x, double ir) { return pf::strip_taylor_ext(x, ir); };
    for (const auto& [e, de, f] : {std::tuple{&a, &aq, 0}, std::tuple{&b, &bq, 1}}) {
        const Ext along = f == 0 ? step(q, plain) : step(q, strip);
        double scale = 0;
        for (std::size_t i = 0; i < detail::kTreeExt; ++i) {
            scale = std::max(scale, std::abs(de->a[i]));
        }
        for (std::size_t i = f; i < detail::kTreeExt; ++i) {
            CHECK(std::abs(along.a[i] - de->a[i]) <= 1e-6 * scale);
        }
        for (std::size_t x = 0; x < 3; ++x) {
            V3<double> ex = pf::make_v3(0.0, 0.0, 0.0);
            (x == 0 ? ex.x : x == 1 ? ex.y : ex.z) = 1.0;
            const Ext g = f == 0 ? step(ex, plain) : step(ex, strip);
            for (std::size_t i = f; i < detail::kTreeTerms; ++i) {
                const auto& k = detail::kTerms.k[i];
                const double want =
                    -(k[x] + 1) * e->a[static_cast<std::size_t>(detail::kTerms.plus1[i][x])];
                CHECK(std::abs(g.a[i] - want) <= 1e-6 * scale);
            }
        }
    }
    // A centre's derivative: point weights' truncated expansion about c at x, and for the strips'
    // kernel a doublet layer's of them, change with c as sum_(|k| = p) (k_i + 1) a_(k + e_i) m_k.
    const std::vector<std::array<double, 4>> pts = {
        {0.3, -0.2, 0.5, 1.5}, {-0.4, 0.1, 0.2, -0.7}, {0.1, 0.6, -0.3, 2.0}};
    const auto moments = [&](V3<double> c) {
        pf::Moments<double> m{};
        for (const auto& pt : pts) {
            const pf::Moments<double> h0 =
                pf::monomials(pf::make_v3(pt[0] - c.x, pt[1] - c.y, pt[2] - c.z));
            for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
                m.m[i] += pt[3] * h0.m[i];
            }
        }
        return m;
    };
    const V3<double> x = pf::make_v3(2.5, -1.8, 3.1), c = pf::make_v3(0.1, 0.2, -0.1);
    for (const bool strips : {false, true}) {
        const auto layer = [&](V3<double> cc) {
            const pf::Moments<double> m = moments(cc);
            return strips ? pf::doublet_moments(pf::make_v3(0.6, 0.0, 0.8), m) : m;
        };
        const auto phi = [&](V3<double> cc) {
            const V3<double> rc = x - cc;
            const pf::Taylor<double> t =
                strips ? pf::strip_taylor(rc, inv(rc)) : pf::taylor(rc, inv(rc));
            const pf::Moments<double> m = layer(cc);
            double s = 0;
            for (std::size_t i = 0; i < detail::kTreeTerms; ++i) {
                s += t.a[i] * m.m[i];
            }
            return s;
        };
        const V3<double> rc = x - c;
        const Ext t = strips ? pf::strip_taylor_ext(rc, inv(rc)) : pf::taylor_ext(rc, inv(rc));
        const pf::Moments<double> m = layer(c);
        for (std::size_t ax = 0; ax < 3; ++ax) {
            double want = 0;
            const std::size_t top = (detail::kTreeOrder + 1) * (detail::kTreeOrder + 2) / 2;
            for (std::size_t i = detail::kTreeTerms - top; i < detail::kTreeTerms; ++i) {
                const auto& k = detail::kTerms.k[i];
                want += (k[ax] + 1) * m.m[i] *
                        t.a[static_cast<std::size_t>(detail::kTerms.plus1[i][ax])];
            }
            V3<double> d = pf::make_v3(0.0, 0.0, 0.0);
            (ax == 0 ? d.x : ax == 1 ? d.y : d.z) = 1e-4;
            const double fd = (phi(c + d) - phi(c - d)) / 2e-4;
            INFO("strips ", strips, " axis ", ax);
            CHECK(std::abs(want) > 1e-6);  // the truncation's, small but not zero
            CHECK(fd == doctest::Approx(want).epsilon(1e-6));
        }
    }
}

namespace {

// A run of trailing-edge segments shedding strips along e, of strengths mu, at a scale: the
// cluster's moments about its centre in the frame (u1, u2, e), and its expansion's potential,
// gradient and derivative along q at x, as T.
struct StripCluster {
    V3<double> e, u1, u2, c;
    std::vector<V3<double>> pts;
    std::vector<double> mu = {0.7, 1.2, 0.9, 1.4, 0.6, 1.1, 1.3, 0.8};
    double radius = 0;
    pf::Moments<double> m{};

    explicit StripCluster(double scale) {
        e = pf::make_v3(1.0, 0.1, 0.05);
        e = e * (1 / std::sqrt(pf::dot(e, e)));
        u1 = pf::cross(pf::make_v3(0.0, 0.0, 1.0), e);
        u1 = u1 * (1 / std::sqrt(pf::dot(u1, u1)));
        u2 = pf::cross(e, u1);
        c = pf::make_v3(0.0, 0.0, 0.0);
        for (int i = 0; i <= 8; ++i) {
            const double t = -0.1 + 0.025 * i;
            pts.push_back(pf::make_v3(0.02 * std::sin(3 * t), t, 0.01 * t * t) * scale);
        }
        for (int j = 0; j < 8; ++j) {
            c = c + (pts[j] + pts[j + 1]) * (0.5 / 8);
        }
        for (const V3<double>& p : pts) {
            radius = std::max(radius, std::sqrt(pf::dot(p - c, p - c)));
        }
        for (int j = 0; j < 8; ++j) {
            const pf::Moments<double> sm =
                pf::strip_moments(rot(pts[j] - c), rot(pts[j + 1] - pts[j]));
            for (int i = 0; i < pf::kExpansionTerms; ++i) {
                m.m[i] += mu[j] * sm.m[i];
            }
        }
    }
    [[nodiscard]] V3<double> rot(V3<double> v) const {
        return pf::make_v3(pf::dot(u1, v), pf::dot(u2, v), pf::dot(e, v));
    }
    [[nodiscard]] double ray_distance(V3<double> x) const {
        const V3<double> d = x - c;
        const double u = pf::dot(d, e);
        const V3<double> w = u > 0 ? d - e * u : d;
        return std::sqrt(pf::dot(w, w));
    }
    [[nodiscard]] double exact(V3<double> x) const {
        double s = 0;
        for (int j = 0; j < 8; ++j) {
            s += mu[j] * pf::solid_angle_strip(x, pts[j], pts[j + 1], e);
        }
        return s;
    }
    [[nodiscard]] V3<double> exact_grad(V3<double> x) const {
        V3<double> s = pf::make_v3(0.0, 0.0, 0.0);
        for (int j = 0; j < 8; ++j) {
            s = s + pf::solid_angle_strip_grad(x, pts[j], pts[j + 1], e) * mu[j];
        }
        return s;
    }
    template <class T>
    [[nodiscard]] std::array<double, 5> expansion(V3<double> x, V3<double> q) const {
        const V3<double> rd = rot(x - c);
        const V3<T> r = pf::make_v3(T(rd.x), T(rd.y), T(rd.z));
        const T inv_r = T(1) / std::sqrt(pf::dot(r, r));
        T mt[pf::kExpansionTerms];
        for (int i = 0; i < pf::kExpansionTerms; ++i) {
            mt[i] = T(m.m[i]);
        }
        const pf::Taylor<T> b = pf::strip_taylor(r, inv_r);
        const V3<double> qd = rot(q);
        const pf::Taylor<T> bq =
            pf::strip_taylor_derivative(r, inv_r, pf::make_v3(T(qd.x), T(qd.y), T(qd.z)));
        double phi = 0, dq = 0;
        for (int i = 0; i < pf::kExpansionTerms; ++i) {
            phi += double(b.a[i]) * double(mt[i]);
            dq += double(bq.a[i]) * double(mt[i]);
        }
        const V3<T> g = pf::strip_expansion_gradient(r, inv_r, mt);
        const V3<double> gw = u1 * double(g.x) + u2 * double(g.y) + e * double(g.z);
        return {phi, gw.x, gw.y, gw.z, dq};
    }
};

}  // namespace

TEST_CASE("treecode expansion: clusters of wake strips against the exact strips") {
    // The error falls as (radius / distance from the ray c + s e)^p, as a doublet layer's does,
    // upstream, beside and far downstream, where the strips look two-dimensional.
    const StripCluster sc(1.0);
    const V3<double> q = pf::make_v3(0.3, -0.5, 0.8);
    V3<double> side = pf::cross(sc.e, pf::make_v3(0.0, 0.3, 1.0));
    side = side * (1 / std::sqrt(pf::dot(side, side)));
    for (const double ratio : {0.1, 0.25}) {
        const double d = sc.radius / ratio;
        for (const V3<double> x : {sc.c - sc.e * d, sc.c + side * d, sc.c + sc.e * 3.0 + side * d,
                                   sc.c + sc.e * 300.0 + side * d}) {
            CHECK(sc.ray_distance(x) == doctest::Approx(d).epsilon(0.02));
            const double phi = sc.exact(x);
            const V3<double> g = sc.exact_grad(x);
            const double gn = std::sqrt(pf::dot(g, g));
            const std::array<double, 5> a = sc.expansion<double>(x, q);
            const double tol = 3 * std::pow(ratio, detail::kTreeOrder);
            CHECK(std::abs(a[0] - phi) < tol * std::abs(phi));
            const V3<double> ga = pf::make_v3(a[1], a[2], a[3]);
            CHECK(std::sqrt(pf::dot(ga - g, ga - g)) < 2 * tol * gn);
            CHECK(std::abs(a[4] - pf::dot(q, g)) < 2 * tol * gn);
        }
    }
    // Float agrees with double at any scale: nothing overflows, upstream or just beside the sheet.
    for (const double scale : {1e-4, 1.0, 1e4}) {
        const StripCluster s(scale);
        for (const V3<double> x : {s.c - s.e * (4 * s.radius), s.c + s.e * (50 * s.radius) +
                                                                  side * (4 * s.radius)}) {
            const std::array<double, 5> a = s.expansion<double>(x, q);
            const std::array<double, 5> f = s.expansion<float>(x, q);
            const double gn = std::sqrt(a[1] * a[1] + a[2] * a[2] + a[3] * a[3]);
            CHECK(std::abs(f[0] - a[0]) < 1e-5 * std::abs(a[0]));
            for (int i = 1; i < 5; ++i) {
                CHECK(std::abs(f[i] - a[i]) < 1e-5 * gn);
            }
        }
    }
}
