#include "core/trefftz.hpp"

#include <numbers>
#include <vector>

#include "core/parallel.hpp"

namespace potflow::detail {
namespace {

struct Plane {
    std::vector<Vec3d> a, b;      // the strips' ends, projected
    std::vector<double> gamma;    // their strengths
    double tiny = 0;              // squared lengths below this count as zero
};

Plane project(const Wake& w, std::span<const double> mu) {
    const Vec3d e = w.direction;
    Plane p;
    const std::size_t ns = w.count();
    p.a.resize(ns);
    p.b.resize(ns);
    p.gamma.resize(ns);
    double size = 0;
    for (std::size_t s = 0; s < ns; ++s) {
        p.a[s] = w.a[s] - e * dot(e, w.a[s]);
        p.b[s] = w.b[s] - e * dot(e, w.b[s]);
        p.gamma[s] = mu[w.upper[s]] - (w.lower[s] != kNoPanel ? mu[w.lower[s]] : 0.0);
        size = std::max(size, norm(p.b[s] - p.a[s]));
    }
    p.tiny = 1e-24 * size * size;
    return p;
}

// s . r / |r|^2, and its derivatives with respect to s and r.
struct Term {
    double f = 0;
    Vec3d ds{}, dr{};
};

Term term(const Vec3d& s, const Vec3d& r, double tiny) {
    const double r2 = dot(r, r);
    if (r2 <= tiny) {
        return {};
    }
    const double inv = 1 / r2, sr = dot(s, r) * inv;
    return {sr, r * inv, (s - r * (2 * sr)) * inv};
}

}  // namespace

double induced_drag(const Wake& w, std::span<const double> mu, double density) {
    const Plane p = project(w, mu);
    const std::size_t ns = w.count();
    std::vector<double> row(ns, 0.0);
    parallel_for(ns, [&](std::size_t i) {
        const Vec3d s = p.b[i] - p.a[i];
        if (p.gamma[i] == 0 || dot(s, s) <= p.tiny) {
            return;
        }
        const Vec3d m = (p.a[i] + p.b[i]) * 0.5;
        double k = 0;
        for (std::size_t j = 0; j < ns; ++j) {
            k += p.gamma[j] * (term(s, p.b[j] - m, p.tiny).f - term(s, p.a[j] - m, p.tiny).f);
        }
        row[i] = p.gamma[i] * k;
    });
    double sum = 0;
    for (const double x : row) {
        sum += x;
    }
    return density * 0.5 * sum / (2 * std::numbers::pi);
}

Vec3d induced_drag_back(const Wake& w, std::span<const double> mu, double density, double d_bar,
                        std::span<double> mu_b, std::span<Vec3d> a_b, std::span<Vec3d> b_b) {
    const Plane p = project(w, mu);
    const std::size_t ns = w.count();
    const double c = d_bar * density * 0.5 / (2 * std::numbers::pi);
    // Per strip: d/dGamma, and d/da and d/db in the plane, as target (i) and as source (j). The
    // source parts gather over targets, so each strip's sums are its own.
    std::vector<double> gamma_b(ns, 0.0);
    std::vector<Vec3d> ga(ns), gb(ns);
    parallel_for(ns, [&](std::size_t q) {
        double g_b = 0;
        Vec3d qa{}, qb{};
        // q as target i: Gamma_q sum_j Gamma_j K_qj.
        const Vec3d s = p.b[q] - p.a[q];
        if (dot(s, s) > p.tiny) {
            const Vec3d m = (p.a[q] + p.b[q]) * 0.5;
            Vec3d s_b{}, m_b{};
            for (std::size_t j = 0; j < ns; ++j) {
                const Term t2 = term(s, p.b[j] - m, p.tiny), t1 = term(s, p.a[j] - m, p.tiny);
                const double k = t2.f - t1.f;
                g_b += p.gamma[j] * k;  // d/dGamma_q of Gamma_q Gamma_j K_qj
                const double wq = p.gamma[q] * p.gamma[j];
                s_b += (t2.ds - t1.ds) * wq;
                m_b -= (t2.dr - t1.dr) * wq;
            }
            qa += m_b * 0.5 - s_b;
            qb += m_b * 0.5 + s_b;
        }
        // q as source j: sum_i Gamma_i Gamma_q K_iq.
        for (std::size_t i = 0; i < ns; ++i) {
            const Vec3d si = p.b[i] - p.a[i];
            if (dot(si, si) <= p.tiny) {
                continue;
            }
            const Vec3d m = (p.a[i] + p.b[i]) * 0.5;
            const Term t2 = term(si, p.b[q] - m, p.tiny), t1 = term(si, p.a[q] - m, p.tiny);
            g_b += p.gamma[i] * (t2.f - t1.f);
            const double wi = p.gamma[i] * p.gamma[q];
            qb += t2.dr * wi;
            qa -= t1.dr * wi;
        }
        gamma_b[q] = g_b * c;
        ga[q] = qa * c;
        gb[q] = qb * c;
    });
    // Into mu, the ends and, by the rotation identity (turning the ends and the direction
    // together changes nothing), the direction: e x sum x x d/dx.
    const Vec3d e = w.direction;
    Vec3d torque{};
    for (std::size_t s = 0; s < ns; ++s) {
        mu_b[w.upper[s]] += gamma_b[s];
        if (w.lower[s] != kNoPanel) {
            mu_b[w.lower[s]] -= gamma_b[s];
        }
        a_b[s] += ga[s];
        b_b[s] += gb[s];
        torque += cross(w.a[s], ga[s]) + cross(w.b[s], gb[s]);
    }
    return cross(e, torque);
}

}  // namespace potflow::detail
