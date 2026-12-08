// The k-d tree's ball queries against brute force.
#include <doctest/doctest.h>

#include <algorithm>
#include <random>
#include <vector>

#include "core/kdtree.hpp"

using namespace potflow;

TEST_CASE("k-d tree ball queries find exactly the points within the radius") {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(-1, 1);
    std::vector<Vec3d> pts(3000);
    for (Vec3d& p : pts) {
        p = {u(rng), 0.2 * u(rng), 0.05 * u(rng)};  // flattened, like a wing's panels
    }
    const detail::KdTree tree(pts, 8);
    std::vector<std::uint32_t> order = tree.order();
    std::ranges::sort(order);
    for (std::uint32_t i = 0; i < pts.size(); ++i) {
        REQUIRE(order[i] == i);  // a permutation
    }
    for (int q = 0; q < 50; ++q) {
        const Vec3d c{u(rng), 0.2 * u(rng), 0.05 * u(rng)};
        const double r = 0.02 + 0.2 * (u(rng) + 1);
        std::vector<std::uint32_t> got, want;
        tree.for_each_within(c, r, [&](std::uint32_t i) { got.push_back(i); });
        for (std::uint32_t i = 0; i < pts.size(); ++i) {
            if (norm(pts[i] - c) <= r) {
                want.push_back(i);
            }
        }
        std::ranges::sort(got);
        CHECK(got == want);
    }
}
