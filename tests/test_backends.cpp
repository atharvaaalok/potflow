// The fast backends against the double-precision reference, operator by operator.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "core/backend.hpp"
#include "core/geometry.hpp"
#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

using namespace potflow;

namespace {

double max_abs(const std::vector<double>& v) {
    double m = 0;
    for (double x : v) {
        m = std::max(m, std::abs(x));
    }
    return m;
}

// Largest difference relative to the largest reference value.
double relative_error(const std::vector<double>& ref, const std::vector<double>& got) {
    double m = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        m = std::max(m, std::abs(ref[i] - got[i]));
    }
    return m / max_abs(ref);
}

std::vector<double> random_vector(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1, 1);
    std::vector<double> v(n);
    for (double& x : v) {
        x = u(rng);
    }
    return v;
}

// A lifting wing (with wake strips) far from the mesh origin: the body frame keeps float positions
// precise.
detail::Geometry wing_geometry() {
    TriMesh m = shapes::naca_wing("2412", 1, 5, 16, 12);
    for (Vec3d& v : m.vertices) {
        v = v + Vec3d{1000, -500, 200};
    }
    detail::WakeOptions wo;
    wo.direction = normalized(Vec3d{1, 0, 0.05});
    return detail::build_geometry(m, true, wo);
}

// The wing with a thin plate below and ahead of it: Dirichlet and Neumann rows (thin sheets), in
// separate and mixed SIMD batches and treecode groups, and wake strips with and without a lower
// panel.
detail::Geometry wing_and_sheet_geometry() {
    TriMesh m = shapes::naca_wing("2412", 1, 5, 16, 12);
    const TriMesh p = shapes::plate(0.5, 2, 8, 12);
    const auto base = static_cast<std::uint32_t>(m.vertices.size());
    for (const Vec3d& v : p.vertices) {
        m.vertices.push_back(v + Vec3d{-1.5, 0, -0.4});
    }
    for (auto f : p.faces) {
        m.faces.push_back({f[0] + base, f[1] + base, f[2] + base});
    }
    for (Vec3d& v : m.vertices) {
        v = v + Vec3d{1000, -500, 200};
    }
    detail::WakeOptions wo;
    wo.direction = normalized(Vec3d{1, 0, 0.05});
    detail::Geometry g = detail::build_geometry(m, true, wo);
    REQUIRE(g.sheet_panels == p.num_faces());
    return g;
}

void compare(const detail::Geometry& g, detail::Backend& ref, detail::Backend& fast, double tol) {
    const std::size_t n = g.body.count();
    const int k = 7;  // more right-hand sides than one kernel pass takes
    const std::vector<double> x = random_vector(n * k, 1);
    std::vector<double> yr(n * k), yf(n * k);
    ref.apply(x.data(), yr.data(), k);
    fast.apply(x.data(), yf.data(), k);
    CHECK(relative_error(yr, yf) < tol);
    std::vector<double> sources = x;  // zero on thin sheets, as the solver's (Backend::source)
    for (std::size_t i = 0; i < sources.size(); ++i) {
        if (g.is_sheet(i % n)) {
            sources[i] = 0;
        }
    }
    ref.source(sources.data(), yr.data(), k);
    fast.source(sources.data(), yf.data(), k);
    CHECK(relative_error(yr, yf) < tol);

    // Field points (in the body frame) around the body, some close to it.
    std::vector<Vec3d> pts;
    std::mt19937 rng(2);
    std::uniform_int_distribution<std::size_t> pick(0, n - 1);
    std::uniform_real_distribution<double> u(0.02, 1.0);
    for (int i = 0; i < 101; ++i) {
        const std::size_t f = pick(rng);
        pts.push_back(g.body.centroid[f] + g.body.normal[f] * u(rng));
    }
    const std::vector<double> sigma = random_vector(n, 3);
    std::vector<Vec3d> gr(pts.size()), gf(pts.size());
    ref.velocity(pts.data(), pts.size(), x.data(), sigma.data(), gr.data());
    fast.velocity(pts.data(), pts.size(), x.data(), sigma.data(), gf.data());
    std::vector<double> flat_r, flat_f;
    for (std::size_t i = 0; i < pts.size(); ++i) {
        flat_r.insert(flat_r.end(), {gr[i].x, gr[i].y, gr[i].z});
        flat_f.insert(flat_f.end(), {gf[i].x, gf[i].y, gf[i].z});
    }
    CHECK(relative_error(flat_r, flat_f) < tol);
}

}  // namespace

TEST_CASE("cpu backend matches the reference operators") {
    const detail::Geometry g = wing_geometry();
    REQUIRE(g.wake.count() > 0);
    auto ref = detail::make_reference_backend(g);

    SUBCASE("exact kernels everywhere") {
        detail::BackendOptions o;
        o.far_field_ratio = 1e9;
        auto cpu = detail::make_cpu_backend(g, o);
        compare(g, *ref, *cpu, 2e-5);
    }
    SUBCASE("default far field") {
        auto cpu = detail::make_cpu_backend(g, {});
        compare(g, *ref, *cpu, 2e-3);
    }
    SUBCASE("treecode, exact kernels near") {
        detail::BackendOptions o;
        o.far_field_ratio = 1e9;
        o.tree_theta = 0.4;
        auto cpu = detail::make_cpu_backend(g, o);
        CHECK(cpu->name().ends_with("-tree"));
        compare(g, *ref, *cpu, 3e-4);
    }
    SUBCASE("treecode, default far field") {
        detail::BackendOptions o;
        o.tree_theta = 0.5;
        compare(g, *ref, *detail::make_cpu_backend(g, o), 2e-3);
    }
}

#if defined(POTFLOW_HAVE_METAL)
TEST_CASE("metal backend matches the reference operators") {
    const detail::Geometry g = wing_geometry();
    auto ref = detail::make_reference_backend(g);
    std::string why;
    detail::BackendOptions exact;
    exact.far_field_ratio = 1e9;
    auto gpu = detail::make_metal_backend(g, exact, &why);
    if (!gpu) {
        // Skip only where there is no GPU: kernels that fail to compile are a failure.
        CHECK_MESSAGE(why == "no Metal device", why);
        return;
    }
    MESSAGE(gpu->name());
    compare(g, *ref, *gpu, 2e-5);
    compare(g, *ref, *detail::make_metal_backend(g, {}), 2e-3);
    exact.tree_theta = 0.4;
    auto tree = detail::make_metal_backend(g, exact);
    CHECK(tree->name().ends_with("-tree"));
    compare(g, *ref, *tree, 3e-4);
    detail::BackendOptions o;
    o.tree_theta = 0.5;
    compare(g, *ref, *detail::make_metal_backend(g, o), 2e-3);
}
#endif

#if defined(POTFLOW_HAVE_CUDA)
TEST_CASE("cuda backend matches the reference operators") {
    const detail::Geometry g = wing_geometry();
    auto ref = detail::make_reference_backend(g);
    std::string why;
    detail::BackendOptions exact;
    exact.far_field_ratio = 1e9;
    auto gpu = detail::make_cuda_backend(g, exact, &why);
    if (!gpu) {
        // Skip only where there is no GPU or driver: kernels that fail to load are a failure.
        CHECK_MESSAGE((why.starts_with("no ") || why.find("too old") != std::string::npos), why);
        return;
    }
    MESSAGE(gpu->name());
    compare(g, *ref, *gpu, 2e-5);
    compare(g, *ref, *detail::make_cuda_backend(g, {}), 2e-3);
    exact.tree_theta = 0.4;
    auto tree = detail::make_cuda_backend(g, exact);
    CHECK(tree->name().ends_with("-tree"));
    compare(g, *ref, *tree, 3e-4);
    detail::BackendOptions o;
    o.tree_theta = 0.5;
    compare(g, *ref, *detail::make_cuda_backend(g, o), 2e-3);
}

TEST_CASE("cuda backend solves like the cpu, with GMRES and its preconditioner on the GPU") {
    std::string why;
    if (!detail::make_cuda_backend(wing_geometry(), {}, &why)) {
        CHECK_MESSAGE((why.starts_with("no ") || why.find("too old") != std::string::npos), why);
        return;
    }
    const TriMesh mesh = shapes::naca_wing("2412", 1, 6, 48, 64);
    SolverOptions co;
    co.backend = potflow::Backend::Cpu;
    co.wake_direction = Vec3d{1, 0, 0};
    SolverOptions go = co;
    go.backend = potflow::Backend::Cuda;
    // Two systems at once: GMRES runs them in lockstep on the GPU.
    std::vector<Conditions> cs(2);
    cs[0].velocity = {std::cos(0.07), 0, std::sin(0.07)};
    cs[1].velocity = normalized(Vec3d{1, 0.1, 0.03});
    const std::vector<Result> rc = Solver(mesh, co).solve_all(cs);
    Solver gpu(mesh, go);
    const std::vector<Result> rg = gpu.solve_all(cs);
    CHECK(gpu.stats().backend.starts_with("cuda"));
    for (std::size_t c = 0; c < cs.size(); ++c) {
        double sq = 0;
        for (std::size_t i = 0; i < rc[c].cp.size(); ++i) {
            sq += (rg[c].cp[i] - rc[c].cp[i]) * (rg[c].cp[i] - rc[c].cp[i]);
        }
        CHECK(std::sqrt(sq / static_cast<double>(rc[c].cp.size())) < 5e-3);
        CHECK(std::abs(rg[c].force.z - rc[c].force.z) < 2e-3 * std::abs(rc[0].force.z));
        CHECK(rg[c].residual < 1e-6);
        // Unpreconditioned, this wing takes over 100 iterations.
        CHECK(rg[c].iterations < 25);
    }
}
#endif

TEST_CASE("the treecode solves like the dense sums") {
    const TriMesh mesh = shapes::naca_wing("0012", 1, 6, 48, 64);
    Conditions c;
    c.velocity = {std::cos(0.07), 0, std::sin(0.07)};
    SolverOptions o;
    o.backend = potflow::Backend::Cpu;
    o.tree_theta = 0;
    const Result dense = Solver(mesh, o).solve(c);
    o.tree_theta = 0.4;
    Solver tree(mesh, o);
    const Result r = tree.solve(c);
    CHECK(tree.stats().backend.ends_with("-tree"));
    double sq = 0;
    for (std::size_t i = 0; i < r.cp.size(); ++i) {
        sq += (r.cp[i] - dense.cp[i]) * (r.cp[i] - dense.cp[i]);
    }
    CHECK(std::sqrt(sq / static_cast<double>(r.cp.size())) < 5e-3);
    CHECK(std::abs(r.force.z - dense.force.z) < 2e-3 * std::abs(dense.force.z));
}

TEST_CASE("fast backends: lift of a wing with sliver trailing-edge panels, far from the origin") {
    // The last panels are 1e-4 chord wide and 0.75 long, the surfaces there 1e-5 chord apart:
    // float positions measured from the mesh origin, or from 1000 chords away, made the lift 2%
    // too high. Measured from each panel, with the rare unresolved pairs in double, it is within
    // 0.05%.
    TriMesh m = shapes::naca_wing("0012", 1, 6, 128, 8);
    for (Vec3d& v : m.vertices) {
        v = v + Vec3d{1000, -500, 200};
    }
    const double alpha = 4 * std::numbers::pi / 180;
    Conditions c;
    c.velocity = {std::cos(alpha), 0, std::sin(alpha)};
    SolverOptions o;
    o.backend = potflow::Backend::Reference;
    o.wake_direction = Vec3d{1, 0, 0};
    o.tolerance = 1e-8;
    o.tree_theta = 0;
    auto lift = [&](const Result& r) { return r.force.z * c.velocity.x - r.force.x * c.velocity.z; };
    const double ref = lift(Solver(m, o).solve(c));
    auto check = [&](potflow::Backend b) {
        o.backend = b;
        std::optional<Solver> fast;
        try {
            fast.emplace(m, o);
        } catch (const std::exception& e) {
            MESSAGE("skipped: ", e.what());  // no such GPU here
            return;
        }
        const double got = lift(fast->solve(c));
        MESSAGE(fast->stats().backend, ": lift ", got / ref - 1, " from the reference's");
        CHECK(std::abs(got / ref - 1) < 1e-3);
    };
    check(potflow::Backend::Cpu);
#if defined(POTFLOW_HAVE_METAL)
    check(potflow::Backend::Metal);
#endif
#if defined(POTFLOW_HAVE_CUDA)
    check(potflow::Backend::Cuda);
#endif
}

TEST_CASE("cpu backend solves like the reference") {
    SolverOptions ro;
    ro.backend = potflow::Backend::Reference;
    SolverOptions co;
    co.backend = potflow::Backend::Cpu;
    Conditions c;
    c.velocity = normalized(Vec3d{1, 0.2, 0.1});
    const TriMesh mesh = shapes::ellipsoid(1, 0.6, 0.3, 3);
    const Result rr = Solver(mesh, ro).solve(c);
    const Result rc = Solver(mesh, co).solve(c);
    double worst = 0;
    for (std::size_t i = 0; i < rr.cp.size(); ++i) {
        worst = std::max(worst, std::abs(rr.cp[i] - rc.cp[i]));
    }
    CHECK(worst < 3e-3);
    CHECK(rc.iterations == rr.iterations);
}

TEST_CASE("fast backends match the reference on thin sheets' rows") {
    const detail::Geometry g = wing_and_sheet_geometry();
    auto ref = detail::make_reference_backend(g);
    detail::BackendOptions exact, exact_tree, tree;
    exact.far_field_ratio = 1e9;
    exact_tree.far_field_ratio = 1e9;
    exact_tree.tree_theta = 0.4;
    tree.tree_theta = 0.5;
    auto all = [&](auto make) {
        auto fast = make(exact);
        if (!fast) {
            return;  // no such GPU here (the other test cases tell why)
        }
        MESSAGE(fast->name());
        compare(g, *ref, *fast, 2e-5);
        compare(g, *ref, *make(detail::BackendOptions{}), 2e-3);
        compare(g, *ref, *make(exact_tree), 3e-4);
        compare(g, *ref, *make(tree), 2e-3);
    };
    all([&](const detail::BackendOptions& o) { return detail::make_cpu_backend(g, o); });
#if defined(POTFLOW_HAVE_METAL)
    all([&](const detail::BackendOptions& o) { return detail::make_metal_backend(g, o); });
#endif
#if defined(POTFLOW_HAVE_CUDA)
    all([&](const detail::BackendOptions& o) { return detail::make_cuda_backend(g, o); });
#endif
}
