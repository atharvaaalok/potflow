#include "core/kdtree.hpp"

#include <algorithm>
#include <numeric>

#include "core/parallel.hpp"

namespace potflow::detail {

KdTree::KdTree(const std::vector<Vec3d>& points, std::size_t leaf_size,
               const std::vector<bool>& apart)
    : points_(points) {
    order_.resize(points.size());
    std::iota(order_.begin(), order_.end(), 0u);
    if (points.empty()) {
        return;
    }
    leaf_size = std::max<std::size_t>(1, leaf_size);
    nodes_.reserve(2 * points.size() / leaf_size + 3);
    // The tree's shape depends only on the number of points: lay it out (in pre-order), then
    // split its nodes a level at a time, each level's in parallel. A node's points are in its
    // range once its parent is split.
    std::vector<std::vector<std::int32_t>> levels;
    const auto n = static_cast<std::uint32_t>(points.size());
    const auto rest = static_cast<std::uint32_t>(
        std::stable_partition(order_.begin(), order_.end(),
                              [&](std::uint32_t i) { return apart.empty() || !apart[i]; }) -
        order_.begin());
    if (rest > 0 && rest < n) {
        root_apart_ = true;
        nodes_.push_back(Node{{}, {}, 0, n});
        levels.push_back({0});
        nodes_[0].left = shape(0, rest, leaf_size, 1, levels);
        nodes_[0].right = shape(rest, n, leaf_size, 1, levels);
    } else {
        shape(0, n, leaf_size, 0, levels);
    }
    for (const std::vector<std::int32_t>& level : levels) {
        parallel_for(level.size(), [&](std::size_t i) {
            split(nodes_[static_cast<std::size_t>(level[i])]);
        });
    }
}

std::int32_t KdTree::shape(std::uint32_t begin, std::uint32_t end, std::size_t leaf_size,
                           std::size_t depth, std::vector<std::vector<std::int32_t>>& levels) {
    const auto id = static_cast<std::int32_t>(nodes_.size());
    nodes_.push_back(Node{{}, {}, begin, end});
    if (levels.size() <= depth) {
        levels.resize(depth + 1);
    }
    levels[depth].push_back(id);
    if (end - begin > leaf_size) {
        const std::uint32_t mid = begin + (end - begin) / 2;
        const std::int32_t left = shape(begin, mid, leaf_size, depth + 1, levels);
        const std::int32_t right = shape(mid, end, leaf_size, depth + 1, levels);
        nodes_[static_cast<std::size_t>(id)].left = left;
        nodes_[static_cast<std::size_t>(id)].right = right;
    }
    return id;
}

void KdTree::split(Node& nd) {
    nd.lo = nd.hi = points_[order_[nd.begin]];
    for (std::uint32_t k = nd.begin; k < nd.end; ++k) {
        const Vec3d& q = points_[order_[k]];
        nd.lo = {std::min(nd.lo.x, q.x), std::min(nd.lo.y, q.y), std::min(nd.lo.z, q.z)};
        nd.hi = {std::max(nd.hi.x, q.x), std::max(nd.hi.y, q.y), std::max(nd.hi.z, q.z)};
    }
    if (nd.left < 0 || (root_apart_ && &nd == nodes_.data())) {
        return;
    }
    // At the median of the longest side.
    const Vec3d ext = nd.hi - nd.lo;
    const int axis = ext.x >= ext.y && ext.x >= ext.z ? 0 : (ext.y >= ext.z ? 1 : 2);
    const auto coord = [&](std::uint32_t i) {
        return axis == 0 ? points_[i].x : (axis == 1 ? points_[i].y : points_[i].z);
    };
    const std::uint32_t mid = nd.begin + (nd.end - nd.begin) / 2;
    std::nth_element(order_.begin() + nd.begin, order_.begin() + mid, order_.begin() + nd.end,
                     [&](std::uint32_t a, std::uint32_t b) { return coord(a) < coord(b); });
}

}  // namespace potflow::detail
