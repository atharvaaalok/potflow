// Reproducibility (docs/reproducibility.md): what repeats bit for bit (a solve and its gradient,
// whatever the solver did before and on any number of threads) and what agrees to rounding (the
// instruction set, the mesh's order, and the platforms CI runs on, against stored values).
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <numeric>
#include <random>
#include <vector>

#include "core/parallel.hpp"
#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

const double kAlpha = 4 * std::numbers::pi / 180;
const Vec3d kWind{std::cos(kAlpha), 0, std::sin(kAlpha)};
const Vec3d kLift{-std::sin(kAlpha), 0, std::cos(kAlpha)};

// A wing past the treecode's threshold (6,524 panels), with wakes.
TriMesh wing() { return shapes::naca_wing("2412", 1, 6, 32, 50); }

struct Run {
    Result r;
    Gradient g;
};

// The CPU backend's solve at kWind and the lift's gradient.
Run run(const TriMesh& mesh) {
    SolverOptions opt;
    opt.backend = Backend::Cpu;
    Solver s(mesh, opt);
    Run out{s.solve({.velocity = kWind}), {}};
    Cotangents ct;
    ct.force = kLift;
    out.g = s.gradient({&out.r, 1}, {&ct, 1}).front();
    return out;
}

bool same(const Vec3d& a, const Vec3d& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
bool same(const std::vector<Vec3d>& a, const std::vector<Vec3d>& b) {
    return std::ranges::equal(a, b, [](const Vec3d& p, const Vec3d& q) { return same(p, q); });
}
// Every bit of the results and the gradients.
bool same(const Result& a, const Result& b) {
    return a.iterations == b.iterations && a.cp == b.cp && a.potential == b.potential &&
           same(a.velocity, b.velocity) && same(a.force, b.force) && same(a.moment, b.moment) &&
           a.induced_drag == b.induced_drag;
}
bool same(const Run& a, const Run& b) {
    return same(a.r, b.r) && same(a.g.vertices, b.g.vertices) && same(a.g.velocity, b.g.velocity);
}

// Two cp distributions (b's face k a's face order[k]) agree to rounding: by their RMS difference,
// and at worst by a few parts in ten thousand at trailing edges, whose stencils amplify rounding.
void same_cp(const std::vector<double>& a, const std::vector<double>& b,
             const std::vector<std::uint32_t>& order) {
    double m = 0, s = 0;
    for (std::size_t k = 0; k < b.size(); ++k) {
        const double d = b[k] - a[order[k]];
        m = std::max(m, std::abs(d));
        s += d * d;
    }
    const double rms = std::sqrt(s / static_cast<double>(b.size()));
    INFO("cp: largest difference ", m, ", RMS ", rms);
    CHECK(m <= 5e-4);
    CHECK(rms <= 2e-5);
}
// The largest difference of two vertices' gradients, relative to the largest of the first.
double relative(const std::vector<Vec3d>& a, const std::vector<Vec3d>& b) {
    double d = 0, s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, norm(a[i] - b[i]));
        s = std::max(s, norm(a[i]));
    }
    return d / s;
}

}  // namespace

TEST_CASE("a solve and its gradient repeat bit for bit, whatever the solver solved before") {
    // A box without wakes, which needs preconditioning after its unaided start: a solve used to
    // switch it on for every later one, which then took another path to the solution.
    const TriMesh box = shapes::box(4, 1, 0.2, 16);
    SolverOptions opt;
    opt.backend = Backend::Cpu;
    opt.wakes = false;
    const Conditions c{.velocity = {1, 0, 0.1}};
    Cotangents ct;
    ct.force = {0, 0, 1};
    ct.moment = {0, 1, 0};
    Solver s(box, opt);
    const Result first = s.solve(c);
    const Gradient g = s.gradient({&first, 1}, {&ct, 1}).front();
    s.solve({.velocity = {0.2, 1, 0.3}});
    const Result again = s.solve(c);
    CHECK(first.iterations > 10);  // preconditioned
    CHECK(same(first, again));
    CHECK(same(s.gradient({&again, 1}, {&ct, 1}).front().vertices, g.vertices));
    Solver fresh(box, opt);
    const Result r = fresh.solve(c);
    CHECK(same(first, r));
    CHECK(same(fresh.gradient({&r, 1}, {&ct, 1}).front().vertices, g.vertices));
}

TEST_CASE("Stats records the preconditioner the solves used, and build_info the build") {
    SolverOptions opt;
    opt.backend = Backend::Cpu;
    opt.wakes = false;
    Solver sphere(shapes::sphere(1, 3), opt), box(shapes::box(4, 1, 0.2, 16), opt);
    sphere.solve({.velocity = {1, 0, 0}});  // converges unaided
    box.solve({.velocity = {1, 0, 0.1}});
    CHECK(sphere.stats().preconditioner == "none");
    CHECK(box.stats().preconditioner == "blocks");
    opt.backend = Backend::Reference;  // a lifting wing: preconditioned, by the host's ILU
    opt.wakes = true;
    Solver reference(shapes::naca_wing("2412", 1, 4, 8, 6), opt);
    reference.solve({.velocity = {1, 0, 0.1}});
    CHECK(reference.stats().preconditioner == "ILU");
    CHECK(build_info().starts_with("potflow "));
}

TEST_CASE("results and gradients do not depend on the number of threads") {
    const TriMesh mesh = wing();
    const int threads = detail::num_threads();
    detail::set_num_threads(1);
    const Run one = run(mesh);
    detail::set_num_threads(3);
    const Run three = run(mesh);
    detail::set_num_threads(std::max(threads, 2));
    const Run many = run(mesh);
    detail::set_num_threads(threads);
    CHECK(same(one, three));
    CHECK(same(one, many));
}

TEST_CASE("the CPU's instruction set moves results by rounding alone") {
    // The portable kernels (4 lanes) against the best this CPU has (8 with AVX2, 16 with
    // AVX-512; the same on ARM).
    const TriMesh mesh = wing();
    const char* had = std::getenv("POTFLOW_CPU_ISA");
    const std::string keep = had != nullptr ? had : "";
    setenv("POTFLOW_CPU_ISA", "generic", 1);
    const Run generic = run(mesh);
    if (had != nullptr) {
        setenv("POTFLOW_CPU_ISA", keep.c_str(), 1);
    } else {
        unsetenv("POTFLOW_CPU_ISA");
    }
    const Run best = run(mesh);
    const double lift = dot(best.r.force, kLift);
    INFO("lift ", lift, " against ", dot(generic.r.force, kLift));
    CHECK(std::abs(dot(generic.r.force, kLift) - lift) <= 2e-6 * std::abs(lift));
    std::vector<std::uint32_t> faces(best.r.cp.size());
    std::iota(faces.begin(), faces.end(), 0u);
    same_cp(best.r.cp, generic.r.cp, faces);
    // Per-vertex gradients cancel large terms: 1.0e-4 seen on x86 CI, 2.3e-4 CPU against Metal.
    CHECK(relative(generic.g.vertices, best.g.vertices) <= 3e-4);
}

TEST_CASE("the mesh's order moves results by rounding alone") {
    // The same wing with its vertices and faces shuffled.
    const TriMesh mesh = wing();
    std::mt19937 rng(5);
    std::vector<std::uint32_t> vp(mesh.vertices.size()), fp(mesh.faces.size());
    std::iota(vp.begin(), vp.end(), 0u);
    std::iota(fp.begin(), fp.end(), 0u);
    std::ranges::shuffle(vp, rng);
    std::ranges::shuffle(fp, rng);
    TriMesh shuffled;
    shuffled.vertices.resize(vp.size());
    for (std::size_t v = 0; v < vp.size(); ++v) {
        shuffled.vertices[vp[v]] = mesh.vertices[v];  // vertex v is now vp[v]
    }
    for (const std::uint32_t f : fp) {
        const auto& face = mesh.faces[f];
        shuffled.faces.push_back({vp[face[0]], vp[face[1]], vp[face[2]]});
    }
    const Run a = run(mesh), b = run(shuffled);
    const double lift = dot(a.r.force, kLift);
    INFO("lift ", lift, " against ", dot(b.r.force, kLift));
    CHECK(std::abs(dot(b.r.force, kLift) - lift) <= 2e-6 * std::abs(lift));
    same_cp(a.r.cp, b.r.cp, fp);
    std::vector<Vec3d> g(vp.size());
    for (std::size_t v = 0; v < vp.size(); ++v) {
        g[v] = b.g.vertices[vp[v]];
    }
    CHECK(relative(a.g.vertices, g) <= 1e-4);
}

TEST_CASE("results agree with stored values on every platform") {
    // From macOS on an M4 Max (NEON kernels, Apple Clang, libc++). Linux on x86 (AVX2 or
    // AVX-512, GCC, libstdc++) and on ARM agree to a few parts in ten million; a change beyond
    // the tolerance changes the problem discretized, and these with it.
    const Run w = run(wing());
    CHECK(dot(w.r.force, kLift) == doctest::Approx(1.7499397684830833).epsilon(2e-6));
    CHECK(dot(w.r.force, kWind) == doctest::Approx(0.042353136445501233).epsilon(2e-5));
    CHECK(w.r.induced_drag == doctest::Approx(0.044250630637492912).epsilon(2e-6));
    CHECK(w.r.moment.y == doctest::Approx(-0.60280142092099409).epsilon(2e-6));
    double g2 = 0;
    for (const Vec3d& v : w.g.vertices) {
        g2 += dot(v, v);
    }
    CHECK(std::sqrt(g2) == doctest::Approx(52.131830280227533).epsilon(2e-5));

    // A box without wakes, below the treecode's threshold: dense sums.
    SolverOptions opt;
    opt.backend = Backend::Cpu;
    opt.wakes = false;
    Solver s(shapes::box(4, 1, 0.2, 16), opt);
    const Result b = s.solve({.velocity = {1, 0, 0.1}});
    CHECK(b.moment.y == doctest::Approx(0.19763881285011572).epsilon(2e-6));
    CHECK(*std::ranges::max_element(b.cp) == doctest::Approx(0.99962624943867839).epsilon(2e-6));
}
