// The k-d tree's ball queries against brute force, and the field points' Z-curve sort.
#include <doctest/doctest.h>

#include <algorithm>
#include <random>
#include <vector>

#include "backends/treecode.hpp"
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

TEST_CASE("field points sort into compact groups, as a permutation with their parts") {
    // Enough points for the radix sort to split its passes over threads.
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<Vec3d> pts(300001);
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const double s = i % 3 == 0 ? 0.01 : 1.0;  // a dense cluster within a sparse box
        pts[i] = Vec3d{u(rng), u(rng), u(rng)} * s + Vec3d{1000, -20, 3};
    }
    const std::size_t m = pts.size();
    const detail::FieldPoints p = detail::sort_points(pts.data(), m);
    REQUIRE(p.mpad == detail::field_padded(m));
    REQUIRE(p.mpad % detail::kTreeGroup == 0);
    std::vector<char> seen(m, 0);
    std::size_t repeats = 0, misplaced = 0;
    for (std::size_t s = 0; s < p.mpad; ++s) {
        const std::uint32_t i = s < m ? p.order[s] : p.order[m - 1];  // padding: the last point
        if (i >= m) {
            FAIL("not a point: ", i);
        }
        if (s < m) {
            repeats += seen[i];
            seen[i] = 1;
        }
        const Vec3d q{double(p.x()[s]) + p.lx()[s], double(p.y()[s]) + p.ly()[s],
                      double(p.z()[s]) + p.lz()[s]};
        misplaced += norm(q - pts[i]) > 1e-12 * norm(pts[i]) ? 1 : 0;
    }
    CHECK(repeats == 0);
    CHECK(misplaced == 0);
    // Groups are compact: the sparse points' spacing is about 1/67, a group of 32 spans a few.
    double sparse = 0;
    std::size_t sparse_groups = 0, bad_parts = 0;
    for (std::size_t g = 0; g < p.mpad / detail::kTreeGroup; ++g) {
        Vec3d lo{1e300, 1e300, 1e300}, hi = lo * -1.0;
        for (std::size_t s = g * detail::kTreeGroup; s < (g + 1) * detail::kTreeGroup; ++s) {
            const Vec3d q{p.x()[s], p.y()[s], p.z()[s]};
            lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
            hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
            // Parts number the runs of a group from 0, and cuts are where they change.
            const bool cut = std::binary_search(p.cuts.begin(), p.cuts.end(), s);
            bad_parts += s % detail::kTreeGroup == 0
                             ? p.part[s] != 0 || cut
                             : p.part[s] != p.part[s - 1] + (cut ? 1 : 0);
        }
        if (lo.x > 1000.02) {
            sparse += norm(hi - lo);
            ++sparse_groups;
        }
    }
    CHECK(bad_parts == 0);
    REQUIRE(sparse_groups > 0);
    CHECK(sparse / static_cast<double>(sparse_groups) < 0.25);
}
