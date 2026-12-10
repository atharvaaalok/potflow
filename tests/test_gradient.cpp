// Gradients (Solver::gradient) and their pieces: dual numbers through the kernels, transposed
// operators and preconditioners, and whole gradients against finite differences.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <vector>

#include "kernels/dual.hpp"
#include "kernels/panel.hpp"

using pf::V3;

namespace {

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
}
