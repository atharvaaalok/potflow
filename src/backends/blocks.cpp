#include "backends/blocks.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel.hpp"

namespace potflow::detail {

BlockLayout make_blocks(const PanelData& d, std::size_t core, double reach, std::size_t cap) {
    const std::size_t n = d.n;
    std::vector<Vec3d> c(n);
    for (std::size_t s = 0; s < n; ++s) {
        c[s] = {d.tx[s], d.ty[s], d.tz[s]};
    }
    const std::vector<float>& size = d.size;

    BlockLayout L;
    // Cores: the leaves of a tree of the unknowns' own, each's panels at cores[core_at[b] ..), in
    // order. Their neighbours may be mirror images: a block is then the full mesh's.
    const std::vector<Vec3d> unknowns(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(d.m));
    const KdTree split(unknowns, core);
    std::vector<std::uint32_t> cores = split.order(), core_at;
    for (const KdTree::Node& nd : split.nodes()) {
        if (nd.left < 0) {
            core_at.push_back(nd.begin);
            L.core_size.push_back(nd.end - nd.begin);
            std::sort(cores.begin() + nd.begin, cores.begin() + nd.end);
        }
    }

    // The leaves of the panels' tree near each: those whose boxes come within its panels' reach of
    // its box. A ball of radius reach * size[i] about one of its panels lies within that margin of
    // the box, so the leaves it meets are among them; one walk a leaf finds them, where a walk a
    // panel would.
    std::vector<std::uint32_t> leaf_node, leaf_of(n);
    for (std::size_t a = 0; a < d.tree.size(); ++a) {
        const KdTree::Node& nd = d.tree[a];
        if (nd.left < 0) {
            std::fill(leaf_of.begin() + nd.begin, leaf_of.begin() + nd.end,
                      static_cast<std::uint32_t>(leaf_node.size()));
            leaf_node.push_back(static_cast<std::uint32_t>(a));
        }
    }
    std::vector<std::vector<std::uint32_t>> near_leaves(leaf_node.size());
    parallel_for(leaf_node.size(), [&](std::size_t q) {
        const KdTree::Node& A = d.tree[leaf_node[q]];
        double r = 0;
        for (std::uint32_t j = A.begin; j < A.end; ++j) {
            r = std::max(r, reach * size[j]);
        }
        const double r2 = r * r;
        std::int32_t st[128];
        int top = 0;
        st[top++] = 0;
        while (top > 0) {
            const auto b = static_cast<std::size_t>(st[--top]);
            const KdTree::Node& B = d.tree[b];
            const double dx = std::max({B.lo.x - A.hi.x, 0.0, A.lo.x - B.hi.x});
            const double dy = std::max({B.lo.y - A.hi.y, 0.0, A.lo.y - B.hi.y});
            const double dz = std::max({B.lo.z - A.hi.z, 0.0, A.lo.z - B.hi.z});
            if (dx * dx + dy * dy + dz * dz > r2) {
                continue;
            }
            if (B.left < 0) {
                near_leaves[q].push_back(static_cast<std::uint32_t>(b));
            } else {
                st[top++] = B.left;
                st[top++] = B.right;
            }
        }
    });

    // Calls f(j, |c_j - c_i|^2) for the sorted panels j whose centroids are within r of panel i's.
    auto within = [&](std::uint32_t i, double r, auto&& f) {
        const Vec3d x = c[i];
        const double r2 = r * r;
        for (const std::uint32_t b : near_leaves[leaf_of[i]]) {
            const KdTree::Node& nd = d.tree[b];
            const double dx = std::max({nd.lo.x - x.x, 0.0, x.x - nd.hi.x});
            const double dy = std::max({nd.lo.y - x.y, 0.0, x.y - nd.hi.y});
            const double dz = std::max({nd.lo.z - x.z, 0.0, x.z - nd.hi.z});
            if (dx * dx + dy * dy + dz * dz > r2) {
                continue;
            }
            for (std::uint32_t j = nd.begin; j < nd.end; ++j) {
                const Vec3d e = c[j] - x;
                const double e2 = dot(e, e);
                if (e2 <= r2) {
                    f(j, e2);
                }
            }
        }
    };

    // Each block's neighbours, the nearest (in distance over the finding panel's size, compared
    // squared) first. A range of blocks shares scratch: a panel's stamp says which block found it
    // last, and its ratio is the nearest so far for that block.
    const std::size_t blocks = L.core_size.size();
    std::vector<std::vector<std::uint32_t>> extra(blocks);
    parallel_for_chunks(blocks, std::max<std::size_t>(1, blocks / (4 * num_threads())),
                        [&](std::size_t b0, std::size_t b1) {
        std::vector<std::uint32_t> stamp(n, 0);
        std::vector<float> ratio(n);
        for (std::size_t b = b0; b < b1; ++b) {
            const auto id = static_cast<std::uint32_t>(b + 1);
            const std::uint32_t* own = cores.data() + core_at[b];
            std::vector<std::uint32_t>& found = extra[b];
            for (std::uint32_t q = 0; q < L.core_size[b]; ++q) {
                stamp[own[q]] = id;
                ratio[own[q]] = -1;  // the core's own
            }
            for (std::uint32_t q = 0; q < L.core_size[b]; ++q) {
                const std::uint32_t i = own[q];
                const double inv2 = 1.0 / (double(size[i]) * size[i]);
                within(i, reach * size[i], [&](std::uint32_t j, double e2) {
                    const auto r = static_cast<float>(e2 * inv2);
                    if (stamp[j] != id) {
                        stamp[j] = id;
                        ratio[j] = r;
                        found.push_back(j);
                    } else if (ratio[j] >= 0) {
                        ratio[j] = std::min(ratio[j], r);
                    }
                });
            }
            const std::size_t room = cap > L.core_size[b] ? cap - L.core_size[b] : 0;
            if (found.size() > room) {
                std::ranges::nth_element(found, found.begin() + static_cast<std::ptrdiff_t>(room),
                                         [&](std::uint32_t p, std::uint32_t q) {
                                             return ratio[p] != ratio[q] ? ratio[p] < ratio[q]
                                                                         : p < q;
                                         });
                found.resize(room);
            }
            std::ranges::sort(found);
        }
    });

    L.offset.resize(blocks + 1, 0);
    L.matrix.resize(blocks + 1, 0);
    for (std::size_t b = 0; b < blocks; ++b) {
        const std::size_t s = L.core_size[b] + extra[b].size();
        L.offset[b + 1] = L.offset[b] + static_cast<std::uint32_t>(s);
        L.matrix[b + 1] = L.matrix[b] + s * s;
        L.max_size = std::max(L.max_size, s);
    }
    L.panel.resize(L.offset[blocks]);
    parallel_for(blocks, [&](std::size_t b) {
        std::uint32_t* p = L.panel.data() + L.offset[b];
        p = std::copy_n(cores.data() + core_at[b], L.core_size[b], p);
        std::ranges::copy(extra[b], p);
    });

    L.strip_offset.assign(n + 1, 0);
    const std::size_t strips = d.strip_upper.size();
    for (std::size_t s = 0; s < strips; ++s) {
        ++L.strip_offset[d.strip_upper[s] + 1];
        if (d.strip_lower[s] != kNoPanel) {
            ++L.strip_offset[d.strip_lower[s] + 1];
        }
    }
    for (std::size_t p = 0; p < n; ++p) {
        L.strip_offset[p + 1] += L.strip_offset[p];
    }
    L.strip_of.resize(L.strip_offset[n]);
    std::vector<std::uint32_t> fill(L.strip_offset.begin(), L.strip_offset.end() - 1);
    for (std::size_t s = 0; s < strips; ++s) {
        const auto id = static_cast<std::int32_t>(s + 1);
        L.strip_of[fill[d.strip_upper[s]]++] = id;
        if (d.strip_lower[s] != kNoPanel) {
            L.strip_of[fill[d.strip_lower[s]]++] = -id;
        }
    }
    return L;
}

}  // namespace potflow::detail
