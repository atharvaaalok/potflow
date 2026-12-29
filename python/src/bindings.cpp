// Python bindings (nanobind). Arrays cross as NumPy arrays: inputs are converted if needed, results
// are views of the C++ data kept alive by the Python object that owns it.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>

#include "potflow/mesh.hpp"
#include "potflow/shapes.hpp"
#include "potflow/solver.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace potflow;

static_assert(sizeof(Vec3d) == 3 * sizeof(double), "Vec3d arrays are viewed as (n, 3) doubles");

// Vec3d <-> any sequence of three numbers / a tuple of three floats.
namespace nanobind::detail {
template <>
struct type_caster<Vec3d> {
    NB_TYPE_CASTER(Vec3d, const_name("tuple[float, float, float]"))

    bool from_python(handle src, uint8_t, cleanup_list*) noexcept {
        PyObject* o = src.ptr();
        if (!PySequence_Check(o) || PySequence_Size(o) != 3) {
            PyErr_Clear();
            return false;
        }
        double c[3];
        for (Py_ssize_t i = 0; i < 3; ++i) {
            PyObject* item = PySequence_GetItem(o, i);
            c[i] = item != nullptr ? PyFloat_AsDouble(item) : -1.0;
            Py_XDECREF(item);
            if (PyErr_Occurred() != nullptr) {
                PyErr_Clear();
                return false;
            }
        }
        value = {c[0], c[1], c[2]};
        return true;
    }

    static handle from_cpp(const Vec3d& v, rv_policy, cleanup_list*) noexcept {
        return nb::make_tuple(v.x, v.y, v.z).release();
    }
};
}  // namespace nanobind::detail

namespace {

using Points = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Indices = nb::ndarray<const std::uint32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Scalars = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// A read-only (n, 3) or (n,) NumPy view of data owned by `owner`.
nb::ndarray<nb::numpy, const double> view3(const Vec3d* p, std::size_t n, nb::handle owner) {
    const std::size_t shape[2] = {n, 3};
    return {reinterpret_cast<const double*>(p), 2, shape, owner};
}
nb::ndarray<nb::numpy, const double> view1(const double* p, std::size_t n, nb::handle owner) {
    const std::size_t shape[1] = {n};
    return {p, 1, shape, owner};
}

// A NumPy (n, 3) array that owns a moved-in vector.
nb::ndarray<nb::numpy, double> own3(std::vector<Vec3d>&& v) {
    auto* heap = new std::vector<Vec3d>(std::move(v));
    nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<Vec3d>*>(p); });
    const std::size_t shape[2] = {heap->size(), 3};
    return {reinterpret_cast<double*>(heap->data()), 2, shape, owner};
}

std::vector<Vec3d> to_points(const Points& a) {
    const auto* p = reinterpret_cast<const Vec3d*>(a.data());
    return {p, p + a.shape(0)};
}

std::vector<Vec3d> to_points(const std::optional<Points>& a) {
    return a ? to_points(*a) : std::vector<Vec3d>{};
}
std::vector<double> to_scalars(const std::optional<Scalars>& a) {
    return a ? std::vector<double>(a->data(), a->data() + a->shape(0)) : std::vector<double>{};
}

potflow::Backend parse_backend(const std::string& s) {
    if (s == "auto")
        return potflow::Backend::Auto;
    if (s == "cpu")
        return potflow::Backend::Cpu;
    if (s == "metal")
        return potflow::Backend::Metal;
    if (s == "cuda")
        return potflow::Backend::Cuda;
    if (s == "reference")
        return potflow::Backend::Reference;
    throw std::invalid_argument("backend must be one of auto, cpu, metal, cuda, reference; got '" +
                                s + "'");
}

TriMesh make_mesh(const Points& vertices, const Indices& faces) {
    TriMesh m;
    m.vertices = to_points(vertices);
    m.faces.resize(faces.shape(0));
    const std::uint32_t* f = faces.data();
    for (std::size_t i = 0; i < m.faces.size(); ++i) {
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t v = f[3 * i + static_cast<std::size_t>(k)];
            if (v >= m.vertices.size()) {
                throw std::invalid_argument("face " + std::to_string(i) +
                                            " refers to a vertex that does not exist");
            }
            m.faces[i][static_cast<std::size_t>(k)] = v;
        }
    }
    return m;
}

// Fields from a {name: array} dict: arrays of shape (count,) or (count, 3).
std::vector<Field> fields(const nb::dict& d, std::size_t count, const char* what,
                          std::vector<std::vector<double>>& storage) {
    std::vector<Field> out;
    for (auto [key, value] : d) {
        const auto name = nb::cast<std::string>(key);
        auto a = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(value);
        const std::size_t comps = a.ndim() == 1 ? 1 : a.shape(1);
        if (a.shape(0) != count || a.ndim() > 2 || (comps != 1 && comps != 3)) {
            throw std::invalid_argument(std::string(what) + " field '" + name +
                                        "' must have shape (" + std::to_string(count) + ",) or (" +
                                        std::to_string(count) + ", 3)");
        }
        storage.emplace_back(a.data(), a.data() + a.size());
        out.push_back({name, static_cast<int>(comps), storage.back()});
    }
    return out;
}

// A RuntimeWarning, at the caller's line, if any of the linear solves behind these results or
// gradients stopped short of its tolerance.
template <class T>
void warn_unconverged(std::span<const T> solved, const char* what) {
    const T* worst = nullptr;
    for (const T& s : solved) {
        if (!s.converged && (!worst || !(s.residual <= worst->residual))) {
            worst = &s;
        }
    }
    if (!worst) {
        return;
    }
    char text[320];
    std::snprintf(text, sizeof text,
                  "potflow: the %s did not converge (relative residual %.1e after %d iterations), "
                  "so its results can be far off. The usual cause is a fault in the mesh, such as "
                  "folded faces or a trailing edge closed too thin, or a wake running into a "
                  "surface.",
                  what, worst->residual, worst->iterations);
    if (PyErr_WarnEx(PyExc_RuntimeWarning, text, 1) != 0) {
        throw nb::python_error();
    }
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "potflow: fast 3D potential-flow solver (compiled core)";
    // Solvers that autograd graphs (potflow.torch, potflow.jax) or module globals still hold at
    // interpreter exit outlive this module's teardown; nanobind would report them as leaks.
    nb::set_leak_warnings(false);
    m.attr("__version__") = POTFLOW_VERSION;

    nb::class_<RepairReport>(m, "RepairReport", "What mesh repair found and changed.")
        .def_ro("welded_vertices", &RepairReport::welded_vertices)
        .def_ro("removed_faces", &RepairReport::removed_faces)
        .def_ro("flipped_faces", &RepairReport::flipped_faces)
        .def_ro("boundary_edges", &RepairReport::boundary_edges)
        .def_ro("nonmanifold_edges", &RepairReport::nonmanifold_edges)
        .def_ro("components", &RepairReport::components)
        .def_ro("closed_components", &RepairReport::closed_components)
        .def("__repr__", [](const RepairReport& r) {
            return "RepairReport(welded_vertices=" + std::to_string(r.welded_vertices) +
                   ", removed_faces=" + std::to_string(r.removed_faces) +
                   ", flipped_faces=" + std::to_string(r.flipped_faces) +
                   ", boundary_edges=" + std::to_string(r.boundary_edges) +
                   ", nonmanifold_edges=" + std::to_string(r.nonmanifold_edges) +
                   ", components=" + std::to_string(r.components) +
                   ", closed_components=" + std::to_string(r.closed_components) + ")";
        });

    nb::class_<TriMesh>(m, "Mesh",
                        "A triangle mesh. Faces are counter-clockwise seen from outside the body.")
        .def(
            "__init__",
            [](TriMesh* t, const Points& vertices, const Indices& faces) {
                new (t) TriMesh(make_mesh(vertices, faces));
            },
            "vertices"_a, "faces"_a,
            "From an (n, 3) float array of vertices and an (m, 3) integer array of faces.")
        .def_prop_ro(
            "vertices",
            [](nb::handle_t<TriMesh> self) {
                const TriMesh& t = nb::cast<const TriMesh&>(self);
                return view3(t.vertices.data(), t.vertices.size(), self);
            },
            "(n, 3) vertex positions (read-only view).")
        .def_prop_ro(
            "faces",
            [](nb::handle_t<TriMesh> self) {
                const TriMesh& t = nb::cast<const TriMesh&>(self);
                const std::size_t shape[2] = {t.faces.size(), 3};
                return nb::ndarray<nb::numpy, const std::uint32_t>(
                    reinterpret_cast<const std::uint32_t*>(t.faces.data()), 2, shape, self);
            },
            "(m, 3) vertex indices of each face (read-only view).")
        .def_prop_ro("num_vertices", &TriMesh::num_vertices)
        .def_prop_ro("num_faces", &TriMesh::num_faces)
        .def(
            "repair",
            [](TriMesh& t, double weld_tolerance, bool orient) {
                RepairOptions o;
                o.weld_tolerance = weld_tolerance;
                o.orient = orient;
                return repair(t, o);
            },
            "weld_tolerance"_a = 1e-7, "orient"_a = true,
            "Welds coincident vertices, drops degenerate and duplicate faces and orients faces "
            "outward, in place. Returns a RepairReport.")
        .def("__repr__", [](const TriMesh& t) {
            return "Mesh(" + std::to_string(t.num_vertices()) + " vertices, " +
                   std::to_string(t.num_faces()) + " faces)";
        });

    m.def("read_mesh", &read_mesh, "path"_a, "Reads a .stl (binary or ASCII) or .obj file.");
    m.def("build_info", &build_info,
          "The library's version and build: compiler, standard library, target and backends. "
          "Record it, with Stats.backend, beside results to reproduce them.");
    m.def(
        "write_vtp",
        [](const std::filesystem::path& path, const TriMesh& mesh, const nb::dict& cell_data,
           const nb::dict& point_data) {
            std::vector<std::vector<double>> storage;
            storage.reserve(cell_data.size() + point_data.size());
            const auto cells = fields(cell_data, mesh.num_faces(), "cell", storage);
            const auto points = fields(point_data, mesh.num_vertices(), "point", storage);
            write_vtp(path, mesh, cells, points);
        },
        "path"_a, "mesh"_a, "cell_data"_a = nb::dict(), "point_data"_a = nb::dict(),
        "Writes a VTK PolyData file (.vtp, for ParaView) with per-face and per-vertex fields.");

    nb::module_ sh = m.def_submodule("shapes", "Meshes of simple bodies, for tests and examples.");
    sh.def("sphere", &shapes::sphere, "radius"_a = 1.0, "subdivisions"_a = 4,
           "Icosphere with 20 * 4**subdivisions faces.");
    sh.def("ellipsoid", &shapes::ellipsoid, "a"_a, "b"_a, "c"_a, "subdivisions"_a = 4);
    sh.def("box", &shapes::box, "lx"_a, "ly"_a, "lz"_a, "n"_a = 8,
           "Box centred on the origin with n x n quads per side.");
    sh.def(
        "naca_wing",
        [](const std::string& naca, double chord, double span, int chordwise, int spanwise) {
            return shapes::naca_wing(naca.c_str(), chord, span, chordwise, spanwise);
        },
        "naca"_a = "0012", "chord"_a = 1.0, "span"_a = 6.0, "chordwise"_a = 24, "spanwise"_a = 24,
        "Rectangular wing of a 4-digit NACA section along y, chord along x, closed tips.");
    sh.def("plate", &shapes::plate, "chord"_a = 1.0, "span"_a = 6.0, "chordwise"_a = 16,
           "spanwise"_a = 32,
           "Flat rectangular plate of zero thickness (a thin sheet) in z = 0: chord along x from "
           "0, span along y centred on 0.");

    nb::class_<Plane>(m, "Plane",
                      "The plane through point at right angles to normal, as a symmetry plane.")
        .def(
            "__init__", [](Plane* p, Vec3d point, Vec3d normal) { new (p) Plane{point, normal}; },
            "point"_a = Vec3d{0, 0, 0}, "normal"_a = Vec3d{0, 0, 1})
        .def_rw("point", &Plane::point)
        .def_rw("normal", &Plane::normal)
        .def("__repr__", [](const Plane& p) {
            auto v = [](const Vec3d& a) {
                return "(" + std::to_string(a.x) + ", " + std::to_string(a.y) + ", " +
                       std::to_string(a.z) + ")";
            };
            return "Plane(point=" + v(p.point) + ", normal=" + v(p.normal) + ")";
        });

    nb::class_<Conditions>(m, "Conditions", "A flight or wind condition.")
        .def(
            "__init__",
            [](Conditions* c, Vec3d velocity, Vec3d rotation, Vec3d reference_point, double density,
               double mach) {
                new (c) Conditions{velocity, rotation, reference_point, density, mach};
            },
            "velocity"_a = Vec3d{1, 0, 0}, "rotation"_a = Vec3d{0, 0, 0},
            "reference_point"_a = Vec3d{0, 0, 0}, "density"_a = 1.225, "mach"_a = 0.0)
        .def_rw("velocity", &Conditions::velocity, "Freestream velocity.")
        .def_rw("rotation", &Conditions::rotation, "Body angular velocity, rad per unit time.")
        .def_rw("reference_point", &Conditions::reference_point,
                "Centre of rotation and of moments.")
        .def_rw("density", &Conditions::density, "For dimensional forces.")
        .def_rw("mach", &Conditions::mach,
                "Freestream Mach number, below 1: above 0, subsonic compressibility (the "
                "Prandtl-Glauert transformation in 3D, with the isentropic relation for "
                "pressure); 0, incompressible flow.")
        .def("__repr__", [](const Conditions& c) {
            auto v = [](const Vec3d& a) {
                return "(" + std::to_string(a.x) + ", " + std::to_string(a.y) + ", " +
                       std::to_string(a.z) + ")";
            };
            return "Conditions(velocity=" + v(c.velocity) + ", rotation=" + v(c.rotation) +
                   ", reference_point=" + v(c.reference_point) +
                   ", density=" + std::to_string(c.density) + ", mach=" + std::to_string(c.mach) +
                   ")";
        });

    nb::class_<Result>(m, "Result", "Surface solution for one condition, per face of solver.mesh.")
        .def_prop_ro(
            "cp",
            [](nb::handle_t<Result> self) {
                const Result& r = nb::cast<const Result&>(self);
                return view1(r.cp.data(), r.cp.size(), self);
            },
            "Pressure coefficient per face.")
        .def_prop_ro(
            "velocity",
            [](nb::handle_t<Result> self) {
                const Result& r = nb::cast<const Result&>(self);
                return view3(r.velocity.data(), r.velocity.size(), self);
            },
            "(m, 3) surface velocity per face; on a thin sheet, on the side its normal points to.")
        .def_prop_ro(
            "cp_back",
            [](nb::handle_t<Result> self) {
                const Result& r = nb::cast<const Result&>(self);
                return view1(r.cp_back.data(), r.cp_back.size(), self);
            },
            "Pressure coefficient on a thin sheet's other side (equal to cp on closed bodies); "
            "empty when the mesh has no thin sheets.")
        .def_prop_ro(
            "velocity_back",
            [](nb::handle_t<Result> self) {
                const Result& r = nb::cast<const Result&>(self);
                return view3(r.velocity_back.data(), r.velocity_back.size(), self);
            },
            "(m, 3) velocity on a thin sheet's other side (equal to velocity on closed bodies); "
            "empty when the mesh has no thin sheets.")
        .def_prop_ro(
            "potential",
            [](nb::handle_t<Result> self) {
                const Result& r = nb::cast<const Result&>(self);
                return view1(r.potential.data(), r.potential.size(), self);
            },
            "Perturbation potential per face; on a thin sheet, its jump from back to front.")
        .def_ro("force", &Result::force, "Pressure force on the body.")
        .def_ro("moment", &Result::moment, "Moment about the reference point.")
        .def_ro("dynamic_pressure", &Result::dynamic_pressure, "0.5 * density * |velocity|**2.")
        .def_ro("induced_drag", &Result::induced_drag,
                "Induced drag from the wakes' far field (the Trefftz plane): on practical meshes "
                "much nearer its converged value than the pressure force along the freestream; 0 "
                "without wakes.")
        .def_ro("supersonic_fraction", &Result::supersonic_fraction,
                "Fraction of the surface's area (both sides of thin sheets) where compressible "
                "flow is locally supersonic, which the compressibility correction does not hold "
                "for; 0 for incompressible flow.")
        .def_ro("iterations", &Result::iterations, "Linear-solver iterations.")
        .def_ro("residual", &Result::residual, "Final relative residual.")
        .def_ro("converged", &Result::converged,
                "Whether the linear solve reached its tolerance within max_iterations. If not (a "
                "RuntimeWarning says so too), the result can be far off.")
        .def_ro("conditions", &Result::conditions, "The condition solved for.");

    nb::class_<Cotangents>(
        m, "Cotangents",
        "An objective's derivatives with respect to a result's outputs, for Solver.gradient: each "
        "sized as the output it goes with (per face of solver.mesh), or left out where the "
        "objective does not use it.")
        .def(
            "__init__",
            [](Cotangents* c, const std::optional<Scalars>& cp,
               const std::optional<Scalars>& cp_back, const std::optional<Scalars>& potential,
               const std::optional<Points>& velocity, const std::optional<Points>& velocity_back,
               Vec3d force, Vec3d moment, double dynamic_pressure, double induced_drag,
               const std::optional<Points>& points, const std::optional<Points>& field) {
                new (c) Cotangents{to_scalars(cp),
                                   to_scalars(cp_back),
                                   to_scalars(potential),
                                   to_points(velocity),
                                   to_points(velocity_back),
                                   force,
                                   moment,
                                   dynamic_pressure,
                                   induced_drag,
                                   to_points(points),
                                   to_points(field)};
                if (c->points.size() != c->field.size()) {
                    throw std::invalid_argument("field needs one (3,) weight per point");
                }
            },
            nb::kw_only(), "cp"_a = nb::none(), "cp_back"_a = nb::none(),
            "potential"_a = nb::none(), "velocity"_a = nb::none(), "velocity_back"_a = nb::none(),
            "force"_a = Vec3d{}, "moment"_a = Vec3d{}, "dynamic_pressure"_a = 0.0,
            "induced_drag"_a = 0.0, "points"_a = nb::none(), "field"_a = nb::none(),
            "d(objective)/d(output) for each output the objective uses: cp, cp_back and "
            "potential (m,), velocity and velocity_back (m, 3), force and moment, "
            "dynamic_pressure, induced_drag, and field, (k, 3) weights of the flow's velocity at "
            "(k, 3) points (as velocity_at takes them).");

    nb::class_<Gradient>(
        m, "Gradient",
        "An objective's derivatives with respect to the design (the vertices of the mesh given to "
        "the Solver) and the conditions.")
        .def_prop_ro(
            "vertices",
            [](nb::handle_t<Gradient> self) {
                const Gradient& g = nb::cast<const Gradient&>(self);
                return view3(g.vertices.data(), g.vertices.size(), self);
            },
            "(n, 3) d(objective)/d(vertex), per vertex of the mesh given to the Solver (before "
            "repair, which welds, drops and reorients; read-only view).")
        .def_prop_ro(
            "points",
            [](nb::handle_t<Gradient> self) {
                const Gradient& g = nb::cast<const Gradient&>(self);
                return view3(g.points.data(), g.points.size(), self);
            },
            "(k, 3) d(objective)/d(point) for Cotangents.points.")
        .def_rw("velocity", &Gradient::velocity, "d(objective)/d(freestream velocity).")
        .def_rw("rotation", &Gradient::rotation, "d(objective)/d(rotation).")
        .def_rw("reference_point", &Gradient::reference_point,
                "d(objective)/d(reference point).")
        .def_rw("density", &Gradient::density, "d(objective)/d(density).")
        .def_rw("mach", &Gradient::mach, "d(objective)/d(Mach number).")
        .def_ro("iterations", &Gradient::iterations, "The adjoint solve's iterations.")
        .def_ro("residual", &Gradient::residual, "The adjoint solve's relative residual.")
        .def_ro("converged", &Gradient::converged,
                "Whether the adjoint solve reached its tolerance within max_iterations.");

    nb::class_<Stats>(m, "Stats",
                      "Facts about a solver's problem: all but panels, repair and oversized_area "
                      "once it has solved or prepared.")
        .def_ro("panels", &Stats::panels)
        .def_ro("wake_strips", &Stats::wake_strips)
        .def_ro("trailing_edges", &Stats::trailing_edges)
        .def_ro("sheet_panels", &Stats::sheet_panels, "Faces of thin sheets (open surfaces).")
        .def_ro("hole_edges", &Stats::hole_edges,
                "Open edges of pieces solved as closed bodies with holes.")
        .def_ro("oversized_area", &Stats::oversized_area,
                "Share of the surface's area in panels too large for the flow about them: longer "
                "than a fifth of their piece across, or than eight times the shortest panel they "
                "touch. A CAD export's tessellation is mostly such panels and gives wrong results: "
                "remesh it with a surface mesher.")
        .def_ro("backend", &Stats::backend)
        .def_ro("preconditioner", &Stats::preconditioner,
                "The preconditioner the solves have used: 'blocks', 'ILU' (where the blocks would "
                "not fit in memory; its solutions differ from theirs within the tolerance) or "
                "'none'.")
        .def_ro("repair", &Stats::repair)
        .def("__repr__", [](const Stats& s) {
            return "Stats(panels=" + std::to_string(s.panels) +
                   ", wake_strips=" + std::to_string(s.wake_strips) +
                   ", trailing_edges=" + std::to_string(s.trailing_edges) +
                   ", sheet_panels=" + std::to_string(s.sheet_panels) +
                   ", hole_edges=" + std::to_string(s.hole_edges) +
                   ", oversized_area=" + std::to_string(s.oversized_area) + ", backend='" +
                   s.backend + "', preconditioner='" + s.preconditioner + "')";
        });

    nb::class_<Solver>(m, "Solver", "A potential-flow solver for one mesh.")
        .def(
            "__init__",
            [](Solver* s, TriMesh mesh, const std::string& backend, bool wakes,
               double trailing_edge_angle, std::optional<Vec3d> wake_direction,
               std::vector<Plane> symmetry_planes, bool thin_sheets, double feature_angle,
               double far_field, std::optional<double> tree_theta,
               std::optional<double> preconditioner_radius, double tolerance, int max_iterations,
               bool repair_mesh) {
                SolverOptions o;
                o.backend = parse_backend(backend);
                o.wakes = wakes;
                o.thin_sheets = thin_sheets;
                o.trailing_edge_angle = trailing_edge_angle;
                o.wake_direction = wake_direction;
                o.symmetry_planes = std::move(symmetry_planes);
                o.feature_angle = feature_angle;
                o.far_field = far_field;
                o.tree_theta = tree_theta;
                o.preconditioner_radius = preconditioner_radius;
                o.tolerance = tolerance;
                o.max_iterations = max_iterations;
                o.repair_mesh = repair_mesh;
                nb::gil_scoped_release release;
                new (s) Solver(std::move(mesh), o);
            },
            "mesh"_a, nb::kw_only(), "backend"_a = "auto", "wakes"_a = true,
            "trailing_edge_angle"_a = 135.0, "wake_direction"_a = nb::none(),
            "symmetry_planes"_a = std::vector<Plane>{}, "thin_sheets"_a = true,
            "feature_angle"_a = 50.0, "far_field"_a = 10.0, "tree_theta"_a = nb::none(),
            "preconditioner_radius"_a = nb::none(), "tolerance"_a = 1e-6, "max_iterations"_a = 500,
            "repair"_a = true)
        .def(
            "prepare",
            [](Solver& s, Vec3d velocity) {
                nb::gil_scoped_release release;
                s.prepare(velocity);
            },
            "velocity"_a = Vec3d{1, 0, 0},
            "Finds the wakes (for a freestream in this direction) and thin sheets without solving, "
            "so that stats describes them; solving does this itself.")
        .def(
            "solve",
            [](Solver& s, Vec3d velocity, Vec3d rotation, Vec3d reference_point, double density,
               double mach) {
                const Conditions c{velocity, rotation, reference_point, density, mach};
                Result r;
                {
                    nb::gil_scoped_release release;
                    r = s.solve(c);
                }
                warn_unconverged(std::span<const Result>(&r, 1), "solve");
                return r;
            },
            "velocity"_a = Vec3d{1, 0, 0}, "rotation"_a = Vec3d{0, 0, 0},
            "reference_point"_a = Vec3d{0, 0, 0}, "density"_a = 1.225, "mach"_a = 0.0,
            "Solves for one condition (see Conditions).")
        .def(
            "solve_all",
            [](Solver& s, const std::vector<Conditions>& conditions) {
                std::vector<Result> r;
                {
                    nb::gil_scoped_release release;
                    r = s.solve_all(conditions);
                }
                warn_unconverged(std::span<const Result>(r), "solve");
                return r;
            },
            "conditions"_a,
            "Solves for many Conditions, sharing work: with fixed wakes (or none) all of them "
            "come from at most six solves.")
        .def(
            "velocity_at",
            [](Solver& s, const Points& points, const Result& result) {
                const std::vector<Vec3d> p = to_points(points);
                std::vector<Vec3d> v;
                {
                    nb::gil_scoped_release release;
                    v = s.velocity_at(p, result);
                }
                return own3(std::move(v));
            },
            "points"_a, "result"_a, "Velocity at (k, 3) points in the flow, for a result.")
        .def(
            "gradient",
            [](Solver& s, const Result& result, const Cotangents& cotangents) {
                std::vector<Gradient> g;
                {
                    nb::gil_scoped_release release;
                    g = s.gradient({&result, 1}, {&cotangents, 1});
                }
                warn_unconverged(std::span<const Gradient>(g), "adjoint solve");
                return std::move(g[0]);
            },
            "result"_a, "cotangents"_a,
            "The gradient of an objective of a result of this solver, with cotangents its "
            "derivatives with respect to the result's outputs: its derivatives with respect to "
            "the vertices and the conditions, through the solve (a discrete adjoint, which costs "
            "about what the solve did), with the discretization's choices held (repair, wakes, "
            "thin sheets, treecode lists).")
        .def(
            "gradient_all",
            [](Solver& s, const std::vector<Result>& results,
               const std::vector<Cotangents>& cotangents) {
                std::vector<Gradient> g;
                {
                    nb::gil_scoped_release release;
                    g = s.gradient(results, cotangents);
                }
                warn_unconverged(std::span<const Gradient>(g), "adjoint solve");
                return g;
            },
            "results"_a, "cotangents"_a,
            "Gradients of several objectives, one Cotangents per result (the same result may come "
            "more than once): those whose results share a problem, as solve_all's conditions do, "
            "share one adjoint solve.")
        .def(
            "moved",
            [](const Solver& s, const Points& vertices) {
                const std::vector<Vec3d> v = to_points(vertices);
                nb::gil_scoped_release release;
                return s.moved(v);
            },
            "vertices"_a,
            "A solver for this one's mesh with its vertices moved, as a design step moves them: "
            "(n, 3) positions for the vertices of the mesh given to this solver, in its order. It "
            "keeps this one's repair of the mesh, and otherwise solves and differentiates as a new "
            "solver for the moved mesh would, bit for bit: results and gradients are functions of "
            "the vertices and conditions alone, whatever designs came before. This solver and its "
            "results are left as they were.")
        .def_prop_ro("mesh", &Solver::mesh, nb::rv_policy::reference_internal,
                     "The mesh as solved (after repair); results are per face of it.")
        .def_prop_ro("stats", &Solver::stats);
}
