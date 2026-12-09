// Sorting a mesh's edge uses so that the uses of each edge are adjacent.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace potflow::detail {

// Sorts uses by key, the edge's lower vertex in its high 32 bits and the higher vertex in its low
// 32, for vertices below `vertices`: a counting sort on the lower vertex, then an insertion sort of
// each vertex's few uses. Linear time; uses of one edge end up adjacent, in no particular order.
template <class Use>
void sort_edge_uses(std::vector<Use>& uses, std::size_t vertices) {
    std::vector<std::size_t> start(vertices + 1, 0);
    for (const Use& u : uses) {
        ++start[(u.key >> 32) + 1];
    }
    for (std::size_t v = 0; v < vertices; ++v) {
        start[v + 1] += start[v];
    }
    std::vector<Use> sorted(uses.size());
    {
        std::vector<std::size_t> next(start.begin(), start.end() - 1);
        for (const Use& u : uses) {
            sorted[next[u.key >> 32]++] = u;
        }
    }
    for (std::size_t v = 0; v < vertices; ++v) {
        for (std::size_t i = start[v] + 1; i < start[v + 1]; ++i) {
            const Use u = sorted[i];
            std::size_t j = i;
            for (; j > start[v] && sorted[j - 1].key > u.key; --j) {
                sorted[j] = sorted[j - 1];
            }
            sorted[j] = u;
        }
    }
    uses.swap(sorted);
}

}  // namespace potflow::detail
