#include "core/kdtree.hpp"

#include <algorithm>
#include <numeric>

namespace potflow::detail {

KdTree::KdTree(const std::vector<Vec3d>& points, std::size_t leaf_size) : points_(points) {
    order_.resize(points.size());
    std::iota(order_.begin(), order_.end(), 0u);
    if (!points.empty()) {
        nodes_.reserve(2 * points.size() / std::max<std::size_t>(1, leaf_size) + 1);
        build(0, static_cast<std::uint32_t>(points.size()), std::max<std::size_t>(1, leaf_size));
    }
}

std::int32_t KdTree::build(std::uint32_t begin, std::uint32_t end, std::size_t leaf_size) {
    const auto id = static_cast<std::int32_t>(nodes_.size());
    Node nd{points_[order_[begin]], points_[order_[begin]], begin, end};
    for (std::uint32_t k = begin; k < end; ++k) {
        const Vec3d& q = points_[order_[k]];
        nd.lo = {std::min(nd.lo.x, q.x), std::min(nd.lo.y, q.y), std::min(nd.lo.z, q.z)};
        nd.hi = {std::max(nd.hi.x, q.x), std::max(nd.hi.y, q.y), std::max(nd.hi.z, q.z)};
    }
    nodes_.push_back(nd);
    if (end - begin <= leaf_size) {
        return id;
    }
    const Vec3d ext = nd.hi - nd.lo;
    const int axis = ext.x >= ext.y && ext.x >= ext.z ? 0 : (ext.y >= ext.z ? 1 : 2);
    const auto coord = [&](std::uint32_t i) {
        return axis == 0 ? points_[i].x : (axis == 1 ? points_[i].y : points_[i].z);
    };
    const std::uint32_t mid = begin + (end - begin) / 2;
    std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end,
                     [&](std::uint32_t a, std::uint32_t b) { return coord(a) < coord(b); });
    const std::int32_t left = build(begin, mid, leaf_size);
    const std::int32_t right = build(mid, end, leaf_size);
    nodes_[static_cast<std::size_t>(id)].left = left;
    nodes_[static_cast<std::size_t>(id)].right = right;
    return id;
}

}  // namespace potflow::detail
