#include "core/gmres.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/parallel.hpp"

namespace potflow::detail {
namespace {

// Vector kernels, parallel for long vectors. Reductions sum fixed chunks in a fixed order, so
// results do not depend on the thread count.
constexpr std::size_t kChunk = 8192;
// Chunks are swept in blocks small enough that a block of all the Krylov vectors stays in cache
// between two sweeps over it.
constexpr std::size_t kBlock = 256;

// Sum of a[i] b[i] over [0, len), in eight interleaved partial sums: a fixed order, unlike a
// vectorizing compiler's, and no chain of dependent additions.
double dot_block(const double* a, const double* b, std::size_t len) {
    double s[8] = {};
    std::size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        for (std::size_t l = 0; l < 8; ++l) {
            s[l] += a[i + l] * b[i + l];
        }
    }
    for (; i < len; ++i) {
        s[0] += a[i] * b[i];
    }
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

std::size_t chunks_of(std::size_t n) { return (n + kChunk - 1) / kChunk; }

double dot(std::size_t n, const double* a, const double* b) {
    std::vector<double> part(chunks_of(n));
    parallel_for(part.size(), [&](std::size_t c) {
        const std::size_t bgn = c * kChunk;
        part[c] = dot_block(a + bgn, b + bgn, std::min(n, bgn + kChunk) - bgn);
    });
    double s = 0;
    for (double p : part) {
        s += p;
    }
    return s;
}

// Orthogonalizes w against the m vectors V (length n, one after another) by classical
// Gram-Schmidt twice, as stable as modified Gram-Schmidt and parallel-friendly; h <- the sums of
// the two passes' coefficients; returns the norm of w. Three sweeps over V, not four: the first
// pass's update and the second pass's dot products go block by block, in cache.
double orthogonalize(std::size_t n, std::size_t m, const double* V, double* w, double* h) {
    const std::size_t chunks = chunks_of(n);
    std::vector<double> part(chunks * (m + 1)), h1(m, 0.0), h2(m, 0.0);
    auto sum_parts = [&](std::size_t width, double* out) {
        for (std::size_t j = 0; j < width; ++j) {
            out[j] = 0;
            for (std::size_t c = 0; c < chunks; ++c) {
                out[j] += part[c * (m + 1) + j];
            }
        }
    };
    // Each chunk's partial sums are over its blocks, in order.
    auto sweep = [&](auto&& block) {
        parallel_for(chunks, [&](std::size_t c) {
            double* p = part.data() + c * (m + 1);
            std::fill_n(p, m + 1, 0.0);
            for (std::size_t b = c * kChunk, e = std::min(n, b + kChunk); b < e; b += kBlock) {
                block(b, std::min(e, b + kBlock) - b, p);
            }
        });
    };
    auto subtract = [&](const double* coef, std::size_t b, std::size_t len) {
        for (std::size_t j = 0; j < m; ++j) {
            const double* v = V + j * n + b;
            const double cj = coef[j];
            for (std::size_t i = 0; i < len; ++i) {
                w[b + i] -= cj * v[i];
            }
        }
    };
    sweep([&](std::size_t b, std::size_t len, double* p) {
        for (std::size_t j = 0; j < m; ++j) {
            p[j] += dot_block(V + j * n + b, w + b, len);
        }
    });
    sum_parts(m, h1.data());
    sweep([&](std::size_t b, std::size_t len, double* p) {
        subtract(h1.data(), b, len);
        for (std::size_t j = 0; j < m; ++j) {
            p[j] += dot_block(V + j * n + b, w + b, len);
        }
    });
    sum_parts(m, h2.data());
    sweep([&](std::size_t b, std::size_t len, double* p) {
        subtract(h2.data(), b, len);
        p[m] += dot_block(w + b, w + b, len);
    });
    double norm2 = 0;
    for (std::size_t c = 0; c < chunks; ++c) {
        norm2 += part[c * (m + 1) + m];
    }
    for (std::size_t j = 0; j < m; ++j) {
        h[j] = h1[j] + h2[j];
    }
    return std::sqrt(norm2);
}

// The host's Krylov vectors: the operator and the preconditioner see batches of the systems'
// vectors, copied one after another.
class HostKrylov final : public Krylov {
public:
    HostKrylov(std::size_t n, int k, int restart, const BlockOperator& apply, const double* b,
               double* x, std::function<BlockOperator()> make_preconditioner)
        : n_(n), m_(static_cast<std::size_t>(std::max(1, restart))), apply_(apply), b_(b), x_(x),
          make_preconditioner_(std::move(make_preconditioner)),
          V_(static_cast<std::size_t>(k), std::vector<double>((m_ + 1) * n)) {}

    void b_norms(double* out) override {
        for (std::size_t s = 0; s < V_.size(); ++s) {
            out[s] = std::sqrt(dot(n_, b_ + s * n_, b_ + s * n_));
        }
    }

    // Without the product for systems whose x is zero, as every cold start's is. A start that
    // leaves more residual than zero would (a warm start from a different problem's solution) is
    // dropped for zero.
    void restart(std::span<const int> systems, double* beta) override {
        std::vector<int> nonzero;
        for (const int s : systems) {
            const double* x = x_ + static_cast<std::size_t>(s) * n_;
            if (std::any_of(x, x + n_, [](double v) { return v != 0; })) {
                nonzero.push_back(s);
            }
        }
        if (!nonzero.empty()) {
            batch_apply(nonzero, [this](int s) { return x_ + static_cast<std::size_t>(s) * n_; },
                        false);
        }
        for (std::size_t q = 0, m = 0; q < systems.size(); ++q) {
            const auto s = static_cast<std::size_t>(systems[q]);
            double* r = V_[s].data();
            const double* b = b_ + s * n_;
            const bool applied = m < nonzero.size() && nonzero[m] == systems[q];
            if (applied) {
                for (std::size_t i = 0; i < n_; ++i) {
                    r[i] = b[i] - out_[m * n_ + i];
                }
                ++m;
            } else {
                std::copy_n(b, n_, r);
            }
            beta[q] = std::sqrt(dot(n_, r, r));
            if (applied) {
                const double bnorm = std::sqrt(dot(n_, b, b));
                if (beta[q] > bnorm) {
                    std::fill_n(x_ + s * n_, n_, 0.0);
                    std::copy_n(b, n_, r);
                    beta[q] = bnorm;
                }
            }
            scale(r, beta[q]);
        }
    }

    void step(std::span<const int> systems, int j, double* h) override {
        const auto jj = static_cast<std::size_t>(j);
        batch_apply(
            systems,
            [this, jj](int s) { return V_[static_cast<std::size_t>(s)].data() + jj * n_; },
            true);
        for (std::size_t q = 0; q < systems.size(); ++q) {
            double* V = V_[static_cast<std::size_t>(systems[q])].data();
            double* w = V + (jj + 1) * n_;
            std::copy_n(out_.data() + q * n_, n_, w);
            double* hq = h + q * (jj + 2);
            hq[jj + 1] = orthogonalize(n_, jj + 1, V, w, hq);
            scale(w, hq[jj + 1]);
        }
    }

    void update(int system, const double* y, int count) override {
        const double* V = V_[static_cast<std::size_t>(system)].data();
        std::vector<double> u(n_, 0.0);
        parallel_for(chunks_of(n_), [&](std::size_t c) {
            const std::size_t bgn = c * kChunk, e = std::min(n_, bgn + kChunk);
            for (std::size_t l = 0; l < static_cast<std::size_t>(count); ++l) {
                const double* v = V + l * n_;
                for (std::size_t i = bgn; i < e; ++i) {
                    u[i] += y[l] * v[i];
                }
            }
        });
        if (precondition_) {
            std::vector<double> mu(n_);
            precondition_(u.data(), mu.data(), 1);
            u.swap(mu);
        }
        double* x = x_ + static_cast<std::size_t>(system) * n_;
        for (std::size_t i = 0; i < n_; ++i) {
            x[i] += u[i];
        }
    }

    bool precondition() override {
        if (!precondition_ && make_preconditioner_) {
            precondition_ = make_preconditioner_();
        }
        return static_cast<bool>(precondition_);
    }

    void solution(double* x) override {
        if (x != x_) {
            std::copy_n(x_, V_.size() * n_, x);
        }
    }

private:
    void scale(double* v, double norm) const {
        if (norm > 0) {
            for (std::size_t i = 0; i < n_; ++i) {
                v[i] /= norm;
            }
        }
    }

    // out_ = A in, or A M^-1 in, for the listed systems' vectors.
    template <class VectorOf>
    void batch_apply(std::span<const int> systems, VectorOf vector_of, bool preconditioned) {
        const std::size_t na = systems.size();
        in_.resize(na * n_);
        out_.resize(na * n_);
        for (std::size_t q = 0; q < na; ++q) {
            std::copy_n(vector_of(systems[q]), n_, in_.data() + q * n_);
        }
        if (preconditioned && precondition_) {
            z_.resize(na * n_);
            precondition_(in_.data(), z_.data(), static_cast<int>(na));
            std::swap(in_, z_);
        }
        apply_(in_.data(), out_.data(), static_cast<int>(na));
    }

    std::size_t n_, m_;
    BlockOperator apply_;
    const double* b_;
    double* x_;
    std::function<BlockOperator()> make_preconditioner_;
    BlockOperator precondition_;
    std::vector<std::vector<double>> V_;  // per system, restart + 1 vectors
    std::vector<double> in_, out_, z_;
};

// One system's least-squares problem: the Hessenberg matrix reduced to triangular by Givens
// rotations as it grows.
struct System {
    double bnorm = 0;
    double residual = 0;
    bool done = false;
    int steps = 0;          // Arnoldi steps since the last restart
    std::vector<double> H;  // column-major (restart + 1) x restart
    std::vector<double> cs, sn, g;
};

}  // namespace

std::unique_ptr<Krylov> make_host_krylov(std::size_t n, int k, int restart,
                                         const BlockOperator& apply, const double* b, double* x,
                                         std::function<BlockOperator()> make_preconditioner) {
    return std::make_unique<HostKrylov>(n, k, restart, apply, b, x,
                                        std::move(make_preconditioner));
}

GmresStats gmres(Krylov& krylov, int k, const GmresOptions& options) {
    const std::size_t mm = static_cast<std::size_t>(std::max(1, options.restart));
    std::vector<System> sys(static_cast<std::size_t>(k));
    std::vector<double> bnorm(sys.size());
    krylov.b_norms(bnorm.data());
    for (std::size_t r = 0; r < sys.size(); ++r) {
        System& s = sys[r];
        s.bnorm = bnorm[r];
        s.H.assign((mm + 1) * mm, 0.0);
        s.cs.resize(mm);
        s.sn.resize(mm);
        s.g.resize(mm + 1);
        s.done = s.bnorm == 0;
    }

    GmresStats stats;
    std::vector<int> active, still;
    std::vector<double> beta, h;
    while (stats.iterations < options.max_iterations) {
        // Restart: r = b - A x.
        active.clear();
        for (std::size_t r = 0; r < sys.size(); ++r) {
            if (!sys[r].done) {
                active.push_back(static_cast<int>(r));
            }
        }
        if (active.empty()) {
            break;
        }
        beta.resize(active.size());
        krylov.restart(active, beta.data());
        still.clear();
        for (std::size_t q = 0; q < active.size(); ++q) {
            System& s = sys[static_cast<std::size_t>(active[q])];
            s.residual = beta[q] / s.bnorm;
            if (s.residual <= options.tolerance) {
                s.done = true;
                continue;
            }
            std::fill(s.g.begin(), s.g.end(), 0.0);
            s.g[0] = beta[q];
            still.push_back(active[q]);
        }
        active.swap(still);

        // Arnoldi steps, in lockstep across the active systems.
        for (std::size_t j = 0;
             j < mm && !active.empty() && stats.iterations < options.max_iterations; ++j) {
            h.resize(active.size() * (j + 2));
            krylov.step(active, static_cast<int>(j), h.data());
            ++stats.iterations;
            still.clear();
            for (std::size_t q = 0; q < active.size(); ++q) {
                System& s = sys[static_cast<std::size_t>(active[q])];
                double* hj = s.H.data() + j * (mm + 1);
                std::copy_n(h.data() + q * (j + 2), j + 2, hj);
                const double hn = hj[j + 1];
                // Apply the previous rotations, then make a new one to zero hj[j + 1].
                for (std::size_t i = 0; i < j; ++i) {
                    const double t = s.cs[i] * hj[i] + s.sn[i] * hj[i + 1];
                    hj[i + 1] = -s.sn[i] * hj[i] + s.cs[i] * hj[i + 1];
                    hj[i] = t;
                }
                const double rr = std::hypot(hj[j], hj[j + 1]);
                s.cs[j] = rr > 0 ? hj[j] / rr : 1.0;
                s.sn[j] = rr > 0 ? hj[j + 1] / rr : 0.0;
                hj[j] = rr;
                hj[j + 1] = 0;
                s.g[j + 1] = -s.sn[j] * s.g[j];
                s.g[j] = s.cs[j] * s.g[j];
                s.residual = std::abs(s.g[j + 1]) / s.bnorm;
                s.steps = static_cast<int>(j + 1);
                if (s.residual > options.tolerance && hn > 0) {
                    still.push_back(active[q]);
                }
            }
            active.swap(still);
        }

        // Update x with the least-squares solution of each system's Hessenberg problem.
        for (std::size_t idx = 0; idx < sys.size(); ++idx) {
            System& s = sys[idx];
            const auto js = static_cast<std::size_t>(s.steps);
            if (js == 0) {
                continue;
            }
            std::vector<double> y(js);
            for (std::size_t i = js; i-- > 0;) {
                double t = s.g[i];
                for (std::size_t l = i + 1; l < js; ++l) {
                    t -= s.H[l * (mm + 1) + i] * y[l];
                }
                y[i] = t / s.H[i * (mm + 1) + i];
            }
            krylov.update(static_cast<int>(idx), y.data(), s.steps);
            s.steps = 0;
            // Trust the recurrence's residual: checking it would cost one more application.
            if (s.residual <= options.tolerance) {
                s.done = true;
            }
        }
    }

    stats.converged = true;
    stats.residual = 0;
    for (const System& s : sys) {
        stats.residual = std::max(stats.residual, s.residual);
        stats.converged = stats.converged && (s.done || s.residual <= options.tolerance);
    }
    return stats;
}

}  // namespace potflow::detail
