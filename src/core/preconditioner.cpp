#include "core/preconditioner.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numbers>
#include <span>

#include "core/kdtree.hpp"
#include "core/parallel.hpp"
#include "kernels/panel.hpp"

namespace potflow::detail {
namespace {

pf::V3<double> v(const Vec3d& a) { return pf::make_v3(a.x, a.y, a.z); }

// Levels of nested dissection for n rows: subdomains of at least 4096 rows, and at most 32 (from
// 262k rows), enough for 16-core CPUs; smaller ones cost more in separators than they gain. A
// function of n alone, so that the preconditioner, and the iterates, do not depend on the number of
// threads.
int dissection_levels(std::size_t n) {
    int levels = 0;
    while (levels < 5 && (n >> (levels + 1)) >= 4096) {
        ++levels;
    }
    return levels;
}

// Rows of column indices, stored one after another.
struct Csr {
    std::vector<std::size_t> offset{0};
    std::vector<std::uint32_t> col;

    [[nodiscard]] std::size_t rows() const { return offset.size() - 1; }
    [[nodiscard]] std::span<const std::uint32_t> row(std::size_t i) const {
        return {col.data() + offset[i], col.data() + offset[i + 1]};
    }
};

// The transpose of a pattern of n columns.
Csr transpose(const Csr& a, std::size_t n) {
    std::vector<std::atomic<std::uint32_t>> count(n);
    parallel_for(a.rows(), [&](std::size_t i) {
        for (std::uint32_t j : a.row(i)) {
            count[j].fetch_add(1, std::memory_order_relaxed);
        }
    });
    Csr t;
    t.offset.resize(n + 1, 0);
    for (std::size_t j = 0; j < n; ++j) {
        t.offset[j + 1] = t.offset[j] + count[j].exchange(0, std::memory_order_relaxed);
    }
    t.col.resize(t.offset[n]);
    parallel_for(a.rows(), [&](std::size_t i) {
        for (std::uint32_t j : a.row(i)) {
            t.col[t.offset[j] + count[j].fetch_add(1, std::memory_order_relaxed)] =
                static_cast<std::uint32_t>(i);
        }
    });
    return t;
}

// Nested dissection of rows in a spatial order, with a symmetric pattern: each set of rows is cut
// in half, in that order, and the rows of the first half coupled to the second (the separator) go
// after both halves, which are then uncoupled, and are cut in turn. ILU(0) loses no couplings: the
// halves factor and solve independently, then their separator.
struct Dissection {
    Dissection(const Csr& n, const Csr& f) : near(n), far(f) {}

    const Csr &near, &far;  // row i's neighbours: those of near's row i and far's
    std::vector<std::uint32_t> perm;  // new row -> old row
    // Ranges [first, second) of new rows by stage: a range depends only on earlier stages' rows
    // (and, in U, on later stages').
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> stages;
    std::vector<std::uint32_t> owner;  // the set a row is in, while it is being cut
    std::vector<std::uint8_t> second;  // in the second half of its set
    std::uint32_t sets = 1;

    void run(int levels) {
        const std::size_t n = near.rows();
        perm.reserve(n);
        owner.assign(n, 0);
        second.assign(n, 0);
        std::vector<std::uint32_t> all(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            all[i] = i;
        }
        order(all, 0, levels);
    }

    // Appends the set (the rows owned by id) to perm, in order; returns its height.
    int order(const std::vector<std::uint32_t>& set, std::uint32_t id, int levels) {
        if (levels == 0 || set.size() < 2) {
            append(set, 0);
            return 0;
        }
        const std::size_t half = set.size() / 2;
        for (std::size_t q = 0; q < set.size(); ++q) {
            second[set[q]] = q >= half ? 1 : 0;
        }
        std::vector<std::uint8_t> coupled(half);
        parallel_for(half, [&](std::size_t q) {
            const auto across = [&](std::uint32_t j) { return owner[j] == id && second[j] != 0; };
            coupled[q] = std::ranges::any_of(near.row(set[q]), across) ||
                         std::ranges::any_of(far.row(set[q]), across);
        });
        std::vector<std::uint32_t> first, cut;
        const std::vector<std::uint32_t> rest(set.begin() + static_cast<std::ptrdiff_t>(half),
                                              set.end());
        for (std::size_t q = 0; q < half; ++q) {
            (coupled[q] != 0 ? cut : first).push_back(set[q]);
        }
        const std::uint32_t a = sets++, b = sets++;
        for (std::uint32_t i : first) {
            owner[i] = a;
        }
        for (std::uint32_t i : rest) {
            owner[i] = b;
        }
        const int height =
            1 + std::max(order(first, a, levels - 1), order(rest, b, levels - 1));
        append(cut, height);
        return height;
    }

    void append(const std::vector<std::uint32_t>& part, int stage) {
        const auto st = static_cast<std::size_t>(stage);
        if (stages.size() <= st) {
            stages.resize(st + 1);
        }
        if (!part.empty()) {
            stages[st].push_back({perm.size(), perm.size() + part.size()});
            perm.insert(perm.end(), part.begin(), part.end());
        }
    }
};

}  // namespace

// Row i of ILU(0) in a dense work row w: row k's U part is subtracted whole, fill-in included, and
// only the pattern's entries are read back. Fill-in left in w is never read: a row overwrites every
// entry of w it reads (its pattern) before it starts. No lookups or branches in the inner loop.
void Preconditioner::factor_row(std::size_t i, double* w) {
    const std::size_t first = row_[i], last = row_[i + 1];
    for (std::size_t e = first; e < last; ++e) {
        w[col_[e]] = val_[e];
    }
    for (std::size_t e = first; e < diag_[i]; ++e) {
        const std::uint32_t k = col_[e];
        const double f = w[k] / val_[diag_[k]];
        w[k] = f;
        for (std::size_t q = diag_[k] + 1; q < row_[k + 1]; ++q) {
            w[col_[q]] -= f * val_[q];
        }
    }
    for (std::size_t e = first; e < last; ++e) {
        val_[e] = w[col_[e]];
    }
    if (std::abs(val_[diag_[i]]) < 1e-12) {
        val_[diag_[i]] = -2 * std::numbers::pi;  // keep the factors invertible
    }
}

Preconditioner::Preconditioner(const Geometry& g, double radius) : n_(g.unknowns()) {
    const PanelSet& b = g.body;
    const Wake& w = g.wake;
    // Rows and columns are the unknowns; a column sums its panel's influence and its mirror
    // images', and a row's neighbours found among the images stand for their unknowns.
    const std::size_t copies = g.copies;
    const KdTree tree(b.centroid);
    if (copies == 1) {
        order_ = tree.order();
    } else {
        const std::vector<Vec3d> own(b.centroid.begin(),
                                     b.centroid.begin() + static_cast<std::ptrdiff_t>(n_));
        order_ = KdTree(own).order();
    }
    std::vector<std::uint32_t> rank(n_);
    for (std::uint32_t i = 0; i < n_; ++i) {
        rank[order_[i]] = i;
    }

    // Pattern: j near i when closer than r times either panel's size, so the panels within r times
    // i's size, and the transpose of that. Rows stay unsorted, with repeats, until they are
    // renumbered. A row keeps its 64 r^2 nearest panels at most: a large panel among small ones
    // would otherwise couple to thousands (a wing tip's cap at a clustered leading edge, 8,600
    // with r = 2), and the ILU's work grows with the square of the rows' lengths (328k-panel
    // wing, r = 2: a third the set-up time, as many iterations).
    //
    // Neumann rows take r = 2 at least. Across a thin trailing edge the two surfaces' panels, in
    // normal-velocity rows, nearly cancel (equal doublets on both stand for no jump): within a
    // panel's reach the rows are close to singular, and only the panels further along fix the
    // sum. Meshed with a mesher's triangles, ILU(0) on r = 1 then finds pivots of 1e-3 times the
    // diagonal and GMRES stalls (an 82k-panel aircraft, a 10.7k-panel wing: no convergence in 500
    // iterations, and 192; with r = 2 for these rows, 35 and 28, about as many as r = 2 gives
    // throughout).
    constexpr double kNeumannRadius = 2;
    Csr near;  // the rows' queries, in chunks of rows, each into its own buffer, then into one
    {
        constexpr std::size_t kRows = 1024;
        const std::size_t chunks = (n_ + kRows - 1) / kRows;
        std::vector<std::vector<std::uint32_t>> found(chunks);
        near.offset.resize(n_ + 1, 0);
        parallel_for(chunks, [&](std::size_t c) {
            std::vector<std::uint32_t> r;
            for (std::size_t i = c * kRows; i < std::min(n_, (c + 1) * kRows); ++i) {
                const std::uint32_t pi = order_[i];
                const Vec3d x = b.centroid[pi];
                const double reach = g.is_neumann(pi) ? std::max(radius, kNeumannRadius) : radius;
                const auto cap =
                    std::max<std::size_t>(16, static_cast<std::size_t>(64 * reach * reach));
                r.clear();
                tree.for_each_within(x, reach * b.size[pi], [&](std::uint32_t pj) {
                    r.push_back(pj);
                });
                if (r.size() > cap) {
                    // Ties (common on regular meshes) by position: the same choice everywhere.
                    auto closer = [&](std::uint32_t p, std::uint32_t q) {
                        const Vec3d dp = b.centroid[p] - x, dq = b.centroid[q] - x;
                        const double ep = dot(dp, dp), eq = dot(dq, dq);
                        return ep != eq ? ep < eq : KdTree::before<0>(b.centroid, p, q);
                    };
                    std::ranges::nth_element(r, r.begin() + static_cast<std::ptrdiff_t>(cap),
                                             closer);
                    r.resize(cap);
                }
                for (std::uint32_t pj : r) {
                    found[c].push_back(rank[pj % n_]);
                }
                near.offset[i + 1] = r.size();
            }
        });
        for (std::size_t i = 0; i < n_; ++i) {
            near.offset[i + 1] += near.offset[i];
        }
        near.col.resize(near.offset[n_]);
        parallel_for(chunks, [&](std::size_t c) {
            std::ranges::copy(found[c], near.col.begin() + static_cast<std::ptrdiff_t>(
                                                              near.offset[c * kRows]));
            found[c] = {};
        });
    }
    const Csr far = transpose(near, n_);

    // Nested dissection, renumbering the rows: a row's queries and transpose, sorted, without
    // repeats.
    {
        Dissection nd(near, far);
        nd.run(dissection_levels(n_));
        stages_ = std::move(nd.stages);
        std::vector<std::uint32_t> to_new(n_);
        const std::vector<std::uint32_t> spatial = order_;
        for (std::uint32_t p = 0; p < n_; ++p) {
            to_new[nd.perm[p]] = p;
            order_[p] = spatial[nd.perm[p]];
            rank[order_[p]] = p;
        }
        std::vector<std::size_t> bound(n_ + 1, 0);
        for (std::size_t p = 0; p < n_; ++p) {
            const std::uint32_t o = nd.perm[p];
            bound[p + 1] = bound[p] + near.row(o).size() + far.row(o).size();
        }
        std::vector<std::uint32_t> merged(bound[n_]);
        row_.resize(n_ + 1, 0);
        parallel_for(n_, [&](std::size_t p) {
            const std::uint32_t o = nd.perm[p];
            const auto first = merged.begin() + static_cast<std::ptrdiff_t>(bound[p]);
            auto last = first;
            for (std::uint32_t j : near.row(o)) {
                *last++ = to_new[j];
            }
            for (std::uint32_t j : far.row(o)) {
                *last++ = to_new[j];
            }
            std::sort(first, last);
            row_[p + 1] = static_cast<std::size_t>(std::unique(first, last) - first);
        });
        for (std::size_t p = 0; p < n_; ++p) {
            row_[p + 1] += row_[p];
        }
        col_.resize(row_[n_]);
        parallel_for(n_, [&](std::size_t p) {
            const auto first = merged.begin() + static_cast<std::ptrdiff_t>(bound[p]);
            std::copy(first, first + static_cast<std::ptrdiff_t>(row_[p + 1] - row_[p]),
                      col_.begin() + static_cast<std::ptrdiff_t>(row_[p]));
        });
    }
    val_.resize(row_[n_]);
    diag_.resize(n_);

    // Wake strips by the unknowns whose strengths they carry: +1 upper, -1 lower.
    std::vector<std::vector<std::pair<std::uint32_t, double>>> strips_of(n_);
    for (std::uint32_t s = 0; s < w.count(); ++s) {
        strips_of[rank[w.upper[s] % n_]].push_back({s, 1.0});
        if (w.lower[s] != kNoPanel) {
            strips_of[rank[w.lower[s] % n_]].push_back({s, -1.0});
        }
    }

    parallel_for(n_, [&](std::size_t i) {
        const std::uint32_t pi = order_[i];
        // The potential at panel pt's centroid, or its scaled normal velocity there.
        const auto add = [&](std::uint32_t pt, bool neumann, double weight) {
            const pf::V3<double> x = v(b.centroid[pt]);
            const pf::V3<double> q = neumann ? v(g.neumann[pt]) : pf::make_v3(0.0, 0.0, 0.0);
            for (std::size_t e = row_[i]; e < row_[i + 1]; ++e) {
                const std::uint32_t j = col_[e];
                double a = 0;
                for (std::size_t k = 0; k < copies; ++k) {
                    const std::size_t pj = order_[j] + k * n_;
                    if (neumann) {
                        a += pf::dot(
                            q, pf::solid_angle_grad(x, v(b.v0[pj]), v(b.v1[pj]), v(b.v2[pj])));
                    } else {
                        a += pj == pt ? -2 * std::numbers::pi
                                      : pf::solid_angle(x, v(b.v0[pj]), v(b.v1[pj]), v(b.v2[pj]),
                                                        v(b.area[pj]));
                    }
                }
                for (const auto& [s, sign] : strips_of[j]) {
                    a += sign *
                         (neumann ? pf::dot(q, pf::solid_angle_strip_grad(x, v(w.a[s]), v(w.b[s]),
                                                                          v(w.direction)))
                                  : pf::solid_angle_strip(x, v(w.a[s]), v(w.b[s]), v(w.direction)));
                }
                val_[e] += weight * a;
            }
        };
        add(pi, g.is_neumann(pi), 1.0);
        g.each_potential(pi, [&](std::size_t pt, double weight) {
            add(static_cast<std::uint32_t>(pt), false, weight);
        });
        diag_[i] = static_cast<std::size_t>(
            std::ranges::lower_bound(col_.begin() + static_cast<std::ptrdiff_t>(row_[i]),
                                     col_.begin() + static_cast<std::ptrdiff_t>(row_[i + 1]), i) -
            col_.begin());
    });

    // ILU(0), row by row (IKJ), the ranges of a stage in parallel.
    for (const auto& stage : stages_) {
        parallel_for(stage.size(), [&](std::size_t t) {
            std::vector<double> row(n_);
            for (std::size_t i = stage[t].first; i < stage[t].second; ++i) {
                factor_row(i, row.data());
            }
        });
    }

    // U's rows divided by their diagonals, which become the reciprocals: the backward solve then
    // multiplies instead of dividing.
    parallel_for(n_, [&](std::size_t i) {
        const double inv = 1 / val_[diag_[i]];
        val_[diag_[i]] = inv;
        for (std::size_t e = diag_[i] + 1; e < row_[i + 1]; ++e) {
            val_[e] *= inv;
        }
    });
}

namespace {

// sum of val[e] * x[col[e]] for e in [b, e): four partial sums, so that the row's products do not
// wait on one another (the solves are otherwise bound by the latency of one long chain).
double dot_range(const double* val, const std::uint32_t* col, std::size_t b, std::size_t e,
                 const double* x) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (; b + 4 <= e; b += 4) {
        s0 += val[b] * x[col[b]];
        s1 += val[b + 1] * x[col[b + 1]];
        s2 += val[b + 2] * x[col[b + 2]];
        s3 += val[b + 3] * x[col[b + 3]];
    }
    for (; b < e; ++b) {
        s0 += val[b] * x[col[b]];
    }
    return (s0 + s1) + (s2 + s3);
}

}  // namespace

double Preconditioner::row_dot(std::size_t b, std::size_t e, const double* x) const {
    return dot_range(val_.data(), col_.data(), b, e, x);
}

void Preconditioner::apply(const double* r, double* z, int k) const {
    const auto kk = static_cast<std::size_t>(k);
    std::vector<double> xs(kk * n_);
    parallel_for_chunks(n_, 4096, [&](std::size_t first, std::size_t last) {
        for (std::size_t c = 0; c < kk; ++c) {
            for (std::size_t i = first; i < last; ++i) {
                xs[c * n_ + i] = r[c * n_ + order_[i]];
            }
        }
    });
    // Each row's term from the nearest solved row (the last of L's, the first of U's), most often
    // the row just solved, comes last: the other terms need not wait for it.
    for (const auto& stage : stages_) {
        parallel_for(kk * stage.size(), [&](std::size_t task) {
            double* x = xs.data() + (task / stage.size()) * n_;
            const auto [first, last] = stage[task % stage.size()];
            for (std::size_t i = first; i < last; ++i) {
                const std::size_t b = row_[i], e = diag_[i];
                if (b < e) {
                    const double s = x[i] - row_dot(b, e - 1, x);
                    x[i] = s - val_[e - 1] * x[col_[e - 1]];
                }
            }
        });
    }
    for (auto st = stages_.rbegin(); st != stages_.rend(); ++st) {
        const auto& stage = *st;
        parallel_for(kk * stage.size(), [&](std::size_t task) {
            double* x = xs.data() + (task / stage.size()) * n_;
            const auto [first, last] = stage[task % stage.size()];
            for (std::size_t i = last; i-- > first;) {
                const std::size_t b = diag_[i] + 1, e = row_[i + 1];
                const double s = x[i] * val_[diag_[i]];
                x[i] = b < e ? s - row_dot(b + 1, e, x) - val_[b] * x[col_[b]] : s;
            }
        });
    }
    parallel_for_chunks(n_, 4096, [&](std::size_t first, std::size_t last) {
        for (std::size_t c = 0; c < kk; ++c) {
            for (std::size_t i = first; i < last; ++i) {
                z[c * n_ + order_[i]] = xs[c * n_ + i];
            }
        }
    });
}

void Preconditioner::apply_transposed(const double* r, double* z, int k) const {
    // M^T = U^T L^T. Row j of U^T holds U's column j: from row i < j, U_ij = val_ / its diagonal's
    // val_ (U's rows were divided by their diagonals, which hold the reciprocals); row j of L^T
    // holds L's column j. The pattern is symmetric, so each transposed row has the columns its
    // own row has, in the same order, and the stages order the solves as they do apply's.
    std::call_once(transposed_once_, [this] {
        t_.row.assign(n_ + 1, 0);
        for (const std::uint32_t c : col_) {
            ++t_.row[c + 1];
        }
        for (std::size_t i = 0; i < n_; ++i) {
            t_.row[i + 1] += t_.row[i];
        }
        t_.col.resize(col_.size());
        t_.val.resize(col_.size());
        t_.diag.resize(n_);
        std::vector<std::size_t> next(t_.row.begin(), t_.row.end() - 1);
        for (std::size_t i = 0; i < n_; ++i) {
            for (std::size_t e = row_[i]; e < row_[i + 1]; ++e) {
                const std::uint32_t j = col_[e];
                const std::size_t at = next[j]++;
                t_.col[at] = static_cast<std::uint32_t>(i);
                if (e == diag_[i]) {
                    t_.diag[i] = at;
                    t_.val[at] = val_[e];
                } else {
                    t_.val[at] = e > diag_[i] ? val_[e] / val_[diag_[i]] : val_[e];
                }
            }
        }
    });
    const auto kk = static_cast<std::size_t>(k);
    std::vector<double> xs(kk * n_);
    parallel_for_chunks(n_, 4096, [&](std::size_t first, std::size_t last) {
        for (std::size_t c = 0; c < kk; ++c) {
            for (std::size_t i = first; i < last; ++i) {
                xs[c * n_ + i] = r[c * n_ + order_[i]];
            }
        }
    });
    const double* val = t_.val.data();
    const std::uint32_t* col = t_.col.data();
    for (const auto& stage : stages_) {  // U^T: lower, its diagonal's reciprocal stored
        parallel_for(kk * stage.size(), [&](std::size_t task) {
            double* x = xs.data() + (task / stage.size()) * n_;
            const auto [first, last] = stage[task % stage.size()];
            for (std::size_t i = first; i < last; ++i) {
                const std::size_t d = t_.diag[i];
                x[i] = (x[i] - dot_range(val, col, t_.row[i], d, x)) * val[d];
            }
        });
    }
    for (auto st = stages_.rbegin(); st != stages_.rend(); ++st) {  // L^T: upper, unit diagonal
        const auto& stage = *st;
        parallel_for(kk * stage.size(), [&](std::size_t task) {
            double* x = xs.data() + (task / stage.size()) * n_;
            const auto [first, last] = stage[task % stage.size()];
            for (std::size_t i = last; i-- > first;) {
                x[i] -= dot_range(val, col, t_.diag[i] + 1, t_.row[i + 1], x);
            }
        });
    }
    parallel_for_chunks(n_, 4096, [&](std::size_t first, std::size_t last) {
        for (std::size_t c = 0; c < kk; ++c) {
            for (std::size_t i = first; i < last; ++i) {
                z[c * n_ + order_[i]] = xs[c * n_ + i];
            }
        }
    });
}

}  // namespace potflow::detail
