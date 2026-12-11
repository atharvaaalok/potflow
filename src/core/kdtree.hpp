// A k-d tree over points: spatial order, bounding boxes per node, and ball queries.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "potflow/vec3.hpp"

namespace potflow::detail {

class KdTree {
public:
    struct Node {
        Vec3d lo, hi;                        // bounding box of the node's points
        std::uint32_t begin, end;            // the node's points are order[begin .. end)
        std::int32_t left = -1, right = -1;  // children; -1 for leaves
    };

    // Splits at the median of the longest side until nodes have at most `leaf_size` points. With
    // classes (class[i] for point i, if not empty) the points come in increasing class, each class
    // a subtree: the root's right subtree holds the highest class present, its left the others,
    // split the same way. The tree and its order are functions of the points alone, on every
    // platform and whatever their order: points equal along the split axis are ordered by their
    // coordinates (by index only where they coincide), and each leaf's points in that order.
    KdTree(const std::vector<Vec3d>& points, std::size_t leaf_size = 16,
           const std::vector<std::uint8_t>& classes = {});

    // Calls f(i) for every point i within `radius` of `center`.
    template <class F>
    void for_each_within(const Vec3d& center, double radius, F&& f) const;

    [[nodiscard]] const std::vector<std::uint32_t>& order() const { return order_; }
    [[nodiscard]] const std::vector<Node>& nodes() const { return nodes_; }

    // A strict total order of points by position, axis first: the coordinate along it, then x, y
    // and z, then the index. Ties broken this way do not depend on the standard library.
    template <int Axis>
    static bool before(const std::vector<Vec3d>& p, std::uint32_t a, std::uint32_t b) {
        const Vec3d &u = p[a], &v = p[b];
        const double ua = Axis == 0 ? u.x : (Axis == 1 ? u.y : u.z);
        const double va = Axis == 0 ? v.x : (Axis == 1 ? v.y : v.z);
        if (ua != va) {
            return ua < va;
        }
        if (u.x != v.x) {
            return u.x < v.x;
        }
        if (u.y != v.y) {
            return u.y < v.y;
        }
        if (u.z != v.z) {
            return u.z < v.z;
        }
        return a < b;
    }

private:
    // Appends the node for points [begin, end) and its descendants, in pre-order, recording each
    // node's id by depth in levels; returns its id.
    std::int32_t shape(std::uint32_t begin, std::uint32_t end, std::size_t leaf_size,
                       std::size_t depth, std::vector<std::vector<std::int32_t>>& levels);
    // As shape, for points [begin, end) in increasing class: the highest class's apart from the
    // others' (at cuts[c], where class c begins), down to class 0.
    std::int32_t shape_classes(std::uint32_t begin, std::uint32_t end, std::size_t top,
                               const std::vector<std::uint32_t>& cuts, std::size_t leaf_size,
                               std::size_t depth, std::vector<std::vector<std::int32_t>>& levels);
    // Sets node id's bounding box and, unless it is a leaf or a split between classes, partitions
    // its points about the median of the box's longest side.
    void split(std::size_t id);

    const std::vector<Vec3d>& points_;
    std::vector<std::uint32_t> order_;
    std::vector<Node> nodes_;
    std::vector<std::uint8_t> fixed_;  // per node: its children are classes, already apart
};

template <class F>
void KdTree::for_each_within(const Vec3d& c, double radius, F&& f) const {
    if (nodes_.empty()) {
        return;
    }
    const double r2 = radius * radius;
    std::int32_t stack[128];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const Node& nd = nodes_[static_cast<std::size_t>(stack[--top])];
        // Squared distance from the centre to the node's box.
        const double dx = std::max({nd.lo.x - c.x, 0.0, c.x - nd.hi.x});
        const double dy = std::max({nd.lo.y - c.y, 0.0, c.y - nd.hi.y});
        const double dz = std::max({nd.lo.z - c.z, 0.0, c.z - nd.hi.z});
        if (dx * dx + dy * dy + dz * dz > r2) {
            continue;
        }
        if (nd.left < 0) {
            for (std::uint32_t k = nd.begin; k < nd.end; ++k) {
                const std::uint32_t i = order_[k];
                const Vec3d d = points_[i] - c;
                if (dot(d, d) <= r2) {
                    f(i);
                }
            }
        } else {
            stack[top++] = nd.left;
            stack[top++] = nd.right;
        }
    }
}

}  // namespace potflow::detail
