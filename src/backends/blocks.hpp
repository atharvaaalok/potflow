// Overlapping blocks of panels for the fast backends' preconditioner: restricted additive Schwarz.
//
// The operator's strongest couplings are between nearby panels, above all across thin regions such
// as trailing edges, where the upper and lower surfaces and the wake almost touch. Each block is a
// cluster of the panels' k-d tree (its core) together with the panels near its panels; M^-1 r
// solves the dense operator restricted to each block and keeps the solution on the block's core.
// Batched dense algebra suits GPUs and SIMD cores, and it needs fewer iterations than a near-field
// ILU(0) (src/core/preconditioner.hpp; GMRES iterations, ILU(0) at radius 1 and 2 against blocks
// of at most 256 core panels, reach 1, capped at 384: a 37k-panel wing 28 and 21 against 18, a
// light aircraft 42 and 33 against 25, a 129k-panel wing 32 and 27 against 23). Without the cap, a
// wing tip's large panels reach thousands of small ones. The factors take 4 cap^2 bytes per block:
// 300 MB for the 129k-panel wing's 500 blocks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/panel_data.hpp"

namespace potflow::detail {

// The blocks: cores of at most kBlockCore panels, at most kBlockCap panels in all, which keeps the
// CUDA LU's staging within the 48 KB of shared memory every GPU gives a block. (On an M4 Max's CPU,
// blocks of 512 and 768 take fewer iterations, 17 against 20 on the 129k-panel wing, but twice the
// memory, and no less time for a first solve.)
constexpr std::size_t kBlockCore = 256;
constexpr std::size_t kBlockCap = 384;

struct BlockLayout {
    // Block b's panels are panel[offset[b] .. offset[b + 1]), sorted positions: its core, the
    // first core_size[b] of them in increasing order, then its neighbours, mirror images among
    // them (whose values are their unknowns', PanelData::unknown). The cores partition the
    // unknowns.
    std::vector<std::uint32_t> offset, panel, core_size;
    // Block b's dense matrix (size^2 floats, column-major) starts at matrix[b].
    std::vector<std::uint64_t> matrix;
    std::size_t max_size = 0;
    // The wake strips each sorted panel's strength feeds: strip s as s + 1 if the panel is its
    // upper panel, -(s + 1) if its lower one, at strip_of[strip_offset[p] .. strip_offset[p + 1]).
    std::vector<std::uint32_t> strip_offset;
    std::vector<std::int32_t> strip_of;

    [[nodiscard]] std::size_t blocks() const { return core_size.size(); }
};

// Cores are the leaves of a k-d tree of the panels with at most `core` each: not the clusters of
// data.tree, which keeps Neumann rows apart (make_panel_data) and would cut trailing edges from
// the panels beside them (a 129k-panel wing: 33 iterations against 20). A block adds the panels
// within `reach` panel sizes of any of its core's panels, the nearest first (distance over size),
// up to `cap` panels in all.
BlockLayout make_blocks(const PanelData& data, std::size_t core, double reach, std::size_t cap);

}  // namespace potflow::detail
