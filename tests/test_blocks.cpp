// The block preconditioner's layout (src/backends/blocks.hpp), which the CUDA backend factors.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <vector>

#include "backends/blocks.hpp"
#include "backends/panel_data.hpp"
#include "core/geometry.hpp"
#include "potflow/shapes.hpp"

using namespace potflow;

TEST_CASE("block layout: cores tile the panels, neighbours are near, strips match") {
    const TriMesh m = shapes::naca_wing("2412", 1, 5, 40, 48);
    detail::WakeOptions wo;
    wo.direction = {1, 0, 0};
    const detail::Geometry g = detail::build_geometry(m, true, wo);
    REQUIRE(g.wake.count() > 0);
    const detail::PanelData d = detail::make_panel_data(g, 10.0, 64);
    const std::size_t core = 64, cap = 96;
    const double reach = 1.0;
    const detail::BlockLayout L = detail::make_blocks(d, core, reach, cap);

    REQUIRE(L.blocks() > 1);
    REQUIRE(L.offset.size() == L.blocks() + 1);
    REQUIRE(L.matrix.size() == L.blocks() + 1);
    std::vector<int> covered(d.n, 0);
    std::uint32_t next = 0;
    std::size_t largest = 0, extended = 0;
    for (std::size_t b = 0; b < L.blocks(); ++b) {
        // Cores are consecutive runs of sorted panels, in order, at most `core` long.
        CHECK(L.core[b] == next);
        CHECK(L.core_size[b] >= 1);
        CHECK(L.core_size[b] <= core);
        next += L.core_size[b];
        const std::size_t s = L.offset[b + 1] - L.offset[b];
        CHECK(s <= cap);
        CHECK(L.matrix[b + 1] - L.matrix[b] == s * s);
        largest = std::max(largest, s);
        extended += s > L.core_size[b] ? 1 : 0;
        // The core first, then distinct panels outside it, each near one of the core's panels.
        std::set<std::uint32_t> seen;
        for (std::size_t q = 0; q < s; ++q) {
            const std::uint32_t p = L.panel[L.offset[b] + q];
            REQUIRE(p < d.n);
            CHECK(seen.insert(p).second);
            if (q < L.core_size[b]) {
                CHECK(p == L.core[b] + q);
                ++covered[p];
                continue;
            }
            CHECK((p < L.core[b] || p >= L.core[b] + L.core_size[b]));
            bool near = false;
            for (std::uint32_t i = L.core[b]; i < L.core[b] + L.core_size[b] && !near; ++i) {
                const double dx = d.tx[p] - d.tx[i], dy = d.ty[p] - d.ty[i],
                             dz = d.tz[p] - d.tz[i];
                near = std::sqrt(dx * dx + dy * dy + dz * dz) <= reach * d.size[i] * (1 + 1e-6);
            }
            CHECK(near);
        }
    }
    CHECK(next == d.n);
    for (int c : covered) {
        CHECK(c == 1);
    }
    CHECK(L.max_size == largest);
    CHECK(extended > L.blocks() / 2);

    // Every strip's upper and lower panels list it, with the right sign, and nothing else does.
    REQUIRE(L.strip_offset.size() == d.n + 1);
    std::size_t listed = 0;
    for (std::uint32_t p = 0; p < d.n; ++p) {
        for (std::uint32_t e = L.strip_offset[p]; e < L.strip_offset[p + 1]; ++e) {
            const std::int32_t t = L.strip_of[e];
            const auto s = static_cast<std::size_t>(std::abs(t) - 1);
            REQUIRE(s < d.strip_upper.size());
            CHECK((t > 0 ? d.strip_upper[s] : d.strip_lower[s]) == p);
            ++listed;
        }
    }
    CHECK(listed == 2 * d.strip_upper.size());
}
