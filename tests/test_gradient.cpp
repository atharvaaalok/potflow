// Gradients (Solver::gradient) and their pieces: dual numbers through the kernels, transposed
// operators and preconditioners, and whole gradients against finite differences.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <vector>

#include "core/geometry.hpp"
#include "core/mesh_repair.hpp"
#include "core/preconditioner.hpp"
#include "core/symmetry.hpp"
#include "kernels/dual.hpp"
#include "kernels/panel.hpp"
#include "potflow/shapes.hpp"

using pf::V3;

namespace {

std::vector<double> random_vector(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> v(n);
    for (double& x : v) {
        x = u(rng);
    }
    return v;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

using D12 = pf::Dual<double, 12>;

// The 12 inputs of a panel-target pair: vertices a, b, c and target p, as one array.
using Pair = std::array<double, 12>;

template <class T>
V3<T> at(const std::array<T, 12>& x, int k) {
    return pf::make_v3(x[3 * k], x[3 * k + 1], x[3 * k + 2]);
}

// Every output of the kernels for one pair, in a fixed order.
template <class T>
std::vector<T> outputs(const std::array<T, 12>& x) {
    const V3<T> a = at(x, 0), b = at(x, 1), c = at(x, 2), p = at(x, 3);
    const V3<T> area = pf::cross(b - a, c - a) * T(0.5);
    const V3<T> normal = area * pf::pf_rsqrt(pf::dot(area, area));
    const auto k = pf::source_doublet(p, a, b, c, normal, area);
    const V3<T> g = pf::solid_angle_grad(p, a, b, c);
    const V3<T> e = pf::make_v3(T(0.8), T(0.0), T(0.6));
    const T strip = pf::solid_angle_strip(p, a, b, e);
    const V3<T> sg = pf::solid_angle_strip_grad(p, a, b, e);
    return {k.omega, k.source, k.source_grad.x, k.source_grad.y, k.source_grad.z,
            g.x,     g.y,      g.z,             strip,           sg.x,
            sg.y,    sg.z,     pf::solid_angle_far(p, (a + b + c) * T(1.0 / 3.0), area)};
}

void check_pair(const Pair& x) {
    std::array<D12, 12> xd;
    for (int i = 0; i < 12; ++i) {
        xd[i] = D12::variable(x[i], i);
    }
    const std::vector<D12> out = outputs(xd);
    const double h = 1e-6;
    for (int i = 0; i < 12; ++i) {
        Pair plus = x, minus = x;
        plus[i] += h;
        minus[i] -= h;
        const std::vector<double> op = outputs(plus), om = outputs(minus);
        for (std::size_t o = 0; o < out.size(); ++o) {
            const double fd = (op[o] - om[o]) / (2 * h);
            CHECK(out[o].d[i] == doctest::Approx(fd).scale(1 + std::abs(out[o].v)).epsilon(1e-6));
        }
    }
}

}  // namespace

TEST_CASE("dual numbers through the panel kernels match finite differences") {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (int trial = 0; trial < 40; ++trial) {
        Pair x;
        for (double& v : x) {
            v = u(rng);
        }
        // Some targets close to the panel's plane, where the kernels change branches.
        if (trial % 4 == 0) {
            for (int k = 0; k < 3; ++k) {
                x[9 + k] = (x[k] + x[3 + k] + x[6 + k]) / 3;
            }
            x[11] += 1e-2;
        }
        check_pair(x);
    }
    // p's foot on the end of edge c -> a, where the edge integral changes branches, as a wing
    // tip's cap's centroids are for the panels along its edge.
    check_pair({0, 0, 0, 0.1, 1, 0.05, 1, 0, 0, 0, -0.6, 0.3});
}

TEST_CASE("repair, mirror and wakes keep the maps back to the given mesh") {
    using namespace potflow;
    // A wing whose vertices are each given twice, faces using either copy.
    TriMesh given = shapes::naca_wing("2412", 1, 4, 8, 6);
    const std::size_t nv = given.vertices.size();
    given.vertices.insert(given.vertices.end(), given.vertices.begin(), given.vertices.end());
    for (std::size_t f = 0; f < given.faces.size(); f += 2) {
        for (auto& v : given.faces[f]) {
            v += static_cast<std::uint32_t>(nv);
        }
    }
    TriMesh m = given;
    std::vector<std::uint32_t> source;
    detail::repair(m, {}, source);
    REQUIRE(source.size() == m.vertices.size());
    for (std::size_t v = 0; v < m.vertices.size(); ++v) {
        CHECK(norm(m.vertices[v] - given.vertices[source[v]]) == 0.0);
        CHECK(source[v] < nv);  // the first of the copies welded
    }

    const Plane planes[1] = {{{0, 0, 0}, {0, 1, 0}}};
    TriMesh half = shapes::naca_wing("2412", 1, 4, 8, 6);
    for (Vec3d& v : half.vertices) {
        v.y = std::abs(v.y);
    }
    const detail::Mirrored mr = detail::mirror(half, planes);
    REQUIRE(mr.source.size() == mr.all.vertices.size());
    for (std::size_t i = 0; i < mr.all.vertices.size(); ++i) {
        Vec3d x = mr.own.vertices[mr.source[i]];
        if (mr.copy[i] & 1) {
            x.y = -x.y;
        }
        CHECK(norm(mr.all.vertices[i] - x) == 0.0);
    }

    detail::WakeOptions wo;
    const detail::Geometry g = detail::build_geometry(m, true, wo);
    REQUIRE(g.wake.count() > 0);
    REQUIRE(g.wake.ends.size() == g.wake.count());
    for (std::size_t s = 0; s < g.wake.edges.size(); ++s) {
        CHECK(norm(g.wake.a[s] - (m.vertices[g.wake.ends[s][0]] - g.origin)) < 1e-15);
        CHECK(norm(g.wake.b[s] - (m.vertices[g.wake.ends[s][1]] - g.origin)) < 1e-15);
    }
}

TEST_CASE("the ILU's transposed solve is its solve's transpose") {
    using namespace potflow;
    for (const int size : {10, 60}) {  // one stage, and nested dissection's several
        TriMesh m = shapes::naca_wing("2412", 1, 4, size + 2, size);
        repair(m);
        detail::WakeOptions wo;
        const detail::Geometry g = detail::build_geometry(m, true, wo);
        const detail::Preconditioner pc(g, 2.0);
        const std::size_t n = g.unknowns();
        const int k = 3;
        const std::vector<double> x = random_vector(n * k, 5), y = random_vector(n * k, 6);
        std::vector<double> mx(n * k), my(n * k);
        pc.apply(x.data(), mx.data(), k);
        pc.apply_transposed(y.data(), my.data(), k);
        CHECK(dot(mx, y) == doctest::Approx(dot(x, my)).epsilon(1e-12));
        pc.apply_transposed(y.data(), my.data(), k);  // again, the transposed factors made
        CHECK(dot(mx, y) == doctest::Approx(dot(x, my)).epsilon(1e-12));
    }
}
