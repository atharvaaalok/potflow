#include "core/kdtree.hpp"

#include <algorithm>
#include <numeric>

#include "core/parallel.hpp"

namespace potflow::detail {

KdTree::KdTree(const std::vector<Vec3d>& points, std::size_t leaf_size,
               const std::vector<std::uint8_t>& classes)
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
    if (classes.empty()) {
        shape(0, n, leaf_size, 0, levels);
    } else {
        std::ranges::stable_sort(order_, {}, [&](std::uint32_t i) { return classes[i]; });
        const std::size_t top = classes[order_[n - 1]];
        std::vector<std::uint32_t> cuts(top + 2, n);  // cuts[c]: where class c begins
        for (std::uint32_t k = n; k-- > 0;) {
            cuts[classes[order_[k]]] = k;
        }
        for (std::size_t c = top; c-- > 0;) {
            cuts[c] = std::min(cuts[c], cuts[c + 1]);
        }
        shape_classes(0, n, top, cuts, leaf_size, 0, levels);
    }
    fixed_.resize(nodes_.size(), 0);
    for (const std::vector<std::int32_t>& level : levels) {
        parallel_for(level.size(), [&](std::size_t i) {
            split(static_cast<std::size_t>(level[i]));
        });
    }
}

std::int32_t KdTree::shape_classes(std::uint32_t begin, std::uint32_t end, std::size_t top,
                                   const std::vector<std::uint32_t>& cuts, std::size_t leaf_size,
                                   std::size_t depth,
                                   std::vector<std::vector<std::int32_t>>& levels) {
    // The highest class with points here, and where it begins; one class alone splits as usual.
    while (top > 0 && cuts[top] >= end) {
        --top;
    }
    if (top == 0 || cuts[top] <= begin) {
        return shape(begin, end, leaf_size, depth, levels);
    }
    const auto id = static_cast<std::int32_t>(nodes_.size());
    nodes_.push_back(Node{{}, {}, begin, end});
    if (levels.size() <= depth) {
        levels.resize(depth + 1);
    }
    levels[depth].push_back(id);
    fixed_.resize(nodes_.size(), 0);
    fixed_[static_cast<std::size_t>(id)] = 1;
    const std::int32_t left =
        shape_classes(begin, cuts[top], top - 1, cuts, leaf_size, depth + 1, levels);
    const std::int32_t right = shape(cuts[top], end, leaf_size, depth + 1, levels);
    nodes_[static_cast<std::size_t>(id)].left = left;
    nodes_[static_cast<std::size_t>(id)].right = right;
    return id;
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

void KdTree::split(std::size_t id) {
    Node& nd = nodes_[id];
    nd.lo = nd.hi = points_[order_[nd.begin]];
    for (std::uint32_t k = nd.begin; k < nd.end; ++k) {
        const Vec3d& q = points_[order_[k]];
        nd.lo = {std::min(nd.lo.x, q.x), std::min(nd.lo.y, q.y), std::min(nd.lo.z, q.z)};
        nd.hi = {std::max(nd.hi.x, q.x), std::max(nd.hi.y, q.y), std::max(nd.hi.z, q.z)};
    }
    const auto first = order_.begin() + nd.begin, last = order_.begin() + nd.end;
    if (nd.left < 0) {
        // A leaf: its points in order, which nth_element left to the standard library.
        std::sort(first, last, [&](std::uint32_t a, std::uint32_t b) {
            return before<0>(points_, a, b);
        });
        return;
    }
    if (fixed_[id] != 0) {
        return;
    }
    // At the median of the longest side, in a strict total order: which of the points equal
    // along the axis go to which side is then the same everywhere.
    const Vec3d ext = nd.hi - nd.lo;
    const int axis = ext.x >= ext.y && ext.x >= ext.z ? 0 : (ext.y >= ext.z ? 1 : 2);
    const auto mid = order_.begin() + (nd.begin + (nd.end - nd.begin) / 2);
    const auto by = [&]<int A>() {
        std::nth_element(first, mid, last, [&](std::uint32_t a, std::uint32_t b) {
            return before<A>(points_, a, b);
        });
    };
    axis == 0 ? by.template operator()<0>()
              : (axis == 1 ? by.template operator()<1>() : by.template operator()<2>());
}

}  // namespace potflow::detail
