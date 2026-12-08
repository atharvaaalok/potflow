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

double dot(std::size_t n, const double* a, const double* b) {
    const std::size_t chunks = (n + kChunk - 1) / kChunk;
    std::vector<double> part(chunks);
    parallel_for(chunks, [&](std::size_t c) {
        double s = 0;
        for (std::size_t i = c * kChunk, e = std::min(n, i + kChunk); i < e; ++i) {
            s += a[i] * b[i];
        }
        part[c] = s;
    });
    double s = 0;
    for (double p : part) {
        s += p;
    }
    return s;
}

// h[i] = <V_i, w> for i < m, then w -= sum_i h[i] V_i (one classical Gram-Schmidt pass).
void project_out(std::size_t n, std::size_t m, const double* V, double* w, double* h) {
    const std::size_t chunks = (n + kChunk - 1) / kChunk;
    std::vector<double> part(chunks * m);
    parallel_for(chunks, [&](std::size_t c) {
        const std::size_t b = c * kChunk, e = std::min(n, b + kChunk);
        for (std::size_t j = 0; j < m; ++j) {
            const double* v = V + j * n;
            double s = 0;
            for (std::size_t i = b; i < e; ++i) {
                s += v[i] * w[i];
            }
            part[c * m + j] = s;
        }
    });
    for (std::size_t j = 0; j < m; ++j) {
        h[j] = 0;
        for (std::size_t c = 0; c < chunks; ++c) {
            h[j] += part[c * m + j];
        }
    }
    parallel_for(chunks, [&](std::size_t c) {
        const std::size_t b = c * kChunk, e = std::min(n, b + kChunk);
        for (std::size_t j = 0; j < m; ++j) {
            const double* v = V + j * n;
            for (std::size_t i = b; i < e; ++i) {
                w[i] -= h[j] * v[i];
            }
        }
    });
}

struct System {
    const double* b;
    double* x;
    double bnorm = 0;
    double residual = 0;
    bool done = false;
    std::vector<double> V;  // (restart + 1) Krylov vectors of length n
    std::vector<double> H;  // Hessenberg, column-major (restart + 1) x restart
    std::vector<double> cs, sn, g;
};

}  // namespace

GmresStats gmres(std::size_t n, int k, const BlockOperator& apply, const double* b, double* x,
                 const GmresOptions& options, const BlockOperator& precondition) {
    const int m = std::max(1, options.restart);
    const std::size_t mm = static_cast<std::size_t>(m);
    std::vector<System> sys(static_cast<std::size_t>(k));
    for (int r = 0; r < k; ++r) {
        System& s = sys[static_cast<std::size_t>(r)];
        s.b = b + static_cast<std::size_t>(r) * n;
        s.x = x + static_cast<std::size_t>(r) * n;
        s.bnorm = std::sqrt(dot(n, s.b, s.b));
        s.V.resize((mm + 1) * n);
        s.H.assign((mm + 1) * mm, 0.0);
        s.cs.resize(mm);
        s.sn.resize(mm);
        s.g.resize(mm + 1);
        if (s.bnorm == 0) {
            std::fill(s.x, s.x + n, 0.0);
            s.done = true;
        }
    }

    GmresStats stats;
    std::vector<double> in, out, z;
    std::vector<System*> active;
    // out = A in, or A M^-1 in for the Krylov vectors (preconditioned).
    auto batch_apply = [&](auto vector_of, bool preconditioned) {
        const std::size_t na = active.size();
        in.resize(na * n);
        out.resize(na * n);
        for (std::size_t a = 0; a < na; ++a) {
            std::copy_n(vector_of(*active[a]), n, in.data() + a * n);
        }
        if (preconditioned && precondition) {
            z.resize(na * n);
            precondition(in.data(), z.data(), static_cast<int>(na));
            std::swap(in, z);
        }
        apply(in.data(), out.data(), static_cast<int>(na));
    };

    while (stats.iterations < options.max_iterations) {
        // Restart: r = b - A x.
        active.clear();
        for (System& s : sys) {
            if (!s.done) {
                active.push_back(&s);
            }
        }
        if (active.empty()) {
            break;
        }
        batch_apply([](System& s) { return static_cast<const double*>(s.x); }, false);
        for (std::size_t a = 0; a < active.size(); ++a) {
            System& s = *active[a];
            double* r = s.V.data();
            for (std::size_t i = 0; i < n; ++i) {
                r[i] = s.b[i] - out[a * n + i];
            }
            const double beta = std::sqrt(dot(n, r, r));
            s.residual = beta / s.bnorm;
            if (s.residual <= options.tolerance) {
                s.done = true;
                continue;
            }
            for (std::size_t i = 0; i < n; ++i) {
                r[i] /= beta;
            }
            std::fill(s.g.begin(), s.g.end(), 0.0);
            s.g[0] = beta;
        }
        std::erase_if(active, [](System* s) { return s->done; });

        // Arnoldi steps, in lockstep across the active systems.
        std::vector<int> steps(sys.size(), 0);
        for (std::size_t j = 0;
             j < mm && !active.empty() && stats.iterations < options.max_iterations; ++j) {
            batch_apply(
                [j, n](System& s) { return static_cast<const double*>(s.V.data() + j * n); }, true);
            ++stats.iterations;
            std::vector<System*> still;
            for (std::size_t a = 0; a < active.size(); ++a) {
                System& s = *active[a];
                double* w = s.V.data() + (j + 1) * n;
                std::copy_n(out.data() + a * n, n, w);
                double* h = s.H.data() + j * (mm + 1);
                // Two classical Gram-Schmidt passes: as stable as modified Gram-Schmidt and
                // parallel-friendly.
                std::vector<double> h2(j + 1);
                project_out(n, j + 1, s.V.data(), w, h);
                project_out(n, j + 1, s.V.data(), w, h2.data());
                for (std::size_t i = 0; i <= j; ++i) {
                    h[i] += h2[i];
                }
                const double hn = std::sqrt(dot(n, w, w));
                h[j + 1] = hn;
                if (hn > 0) {
                    for (std::size_t i = 0; i < n; ++i) {
                        w[i] /= hn;
                    }
                }
                // Apply the previous rotations, then make a new one to zero h[j + 1].
                for (std::size_t i = 0; i < j; ++i) {
                    const double t = s.cs[i] * h[i] + s.sn[i] * h[i + 1];
                    h[i + 1] = -s.sn[i] * h[i] + s.cs[i] * h[i + 1];
                    h[i] = t;
                }
                const double rr = std::hypot(h[j], h[j + 1]);
                s.cs[j] = rr > 0 ? h[j] / rr : 1.0;
                s.sn[j] = rr > 0 ? h[j + 1] / rr : 0.0;
                h[j] = rr;
                h[j + 1] = 0;
                s.g[j + 1] = -s.sn[j] * s.g[j];
                s.g[j] = s.cs[j] * s.g[j];
                s.residual = std::abs(s.g[j + 1]) / s.bnorm;
                const std::size_t idx = static_cast<std::size_t>(&s - sys.data());
                steps[idx] = static_cast<int>(j + 1);
                if (s.residual > options.tolerance && hn > 0) {
                    still.push_back(&s);
                }
            }
            active = std::move(still);
        }

        // Update x with the least-squares solution of each system's Hessenberg problem.
        for (std::size_t idx = 0; idx < sys.size(); ++idx) {
            System& s = sys[idx];
            const std::size_t js = static_cast<std::size_t>(steps[idx]);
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
            // x += M^-1 V y.
            std::vector<double> u(n, 0.0);
            parallel_for((n + kChunk - 1) / kChunk, [&](std::size_t c) {
                const std::size_t bgn = c * kChunk, e = std::min(n, bgn + kChunk);
                for (std::size_t l = 0; l < js; ++l) {
                    const double* v = s.V.data() + l * n;
                    for (std::size_t i = bgn; i < e; ++i) {
                        u[i] += y[l] * v[i];
                    }
                }
            });
            if (precondition) {
                std::vector<double> mu(n);
                precondition(u.data(), mu.data(), 1);
                u.swap(mu);
            }
            for (std::size_t i = 0; i < n; ++i) {
                s.x[i] += u[i];
            }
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
