"""Times every step of the gallery's pipeline (examples/gallery: run.py, then render.py) on one
case of this study, on the CPU backend: what a large case costs outside potflow too.

    python pipeline.py run aircraft 11.3      # build the mesh, write it, solve, write the
                                              # surface, sample the flow on a grid, write it
    python pipeline.py render aircraft 11.3   # the gallery's pictures, from those files
    python pipeline.py table                  # every case run so far, as markdown

run and render each in a process of their own, as in the gallery. gmsh's triangulation is timed
inside the mesh builders by wrapping gmsh.model.mesh.generate. Writes output/pipeline/.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
HERE = Path(__file__).resolve().parent
GALLERY = HERE.parent / "gallery"
sys.path[:0] = [str(HERE), str(GALLERY)]
ROOT = HERE / "output" / "pipeline"
FAMILIES = ("aircraft", "crm", "wing")
SUCTION = {"aircraft": 1.5, "crm": 1.5, "wing": 1.0}
now = time.perf_counter


def _load(name: str, path: Path):
    """The gallery's run.py and render.py, under names that do not clash with this folder's."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _save(out: Path, times: dict) -> None:
    path = out / "times.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | times, indent=1))
    print(json.dumps(times), flush=True)


def _grid_bounds(family: str, v: np.ndarray, symmetric: bool):
    """The flow-field grid: the gallery's own for the aircraft, and for the others a box of the
    same number of points (5.6 million) around the body."""
    if family == "aircraft":
        return (-2.0, 22.0), (-8.5, 8.5), (-3.0, 4.0), 0.08
    lo, hi = v.min(0), v.max(0)
    d = float((hi - lo).max())
    x = (lo[0] - 0.2 * d, hi[0] + 0.4 * d)
    y = (0.0 if symmetric else lo[1] - 0.1 * d, hi[1] + 0.1 * d)
    z = (lo[2] - 0.2 * d, hi[2] + 0.2 * d)
    volume = (x[1] - x[0]) * (y[1] - y[0]) * (z[1] - z[0])
    return x, y, z, (volume / 5.6e6) ** (1 / 3)


def run(family: str, level: str) -> None:
    import gmsh

    import cases
    import geometries
    import potflow

    gallery = _load("gallery_run", GALLERY / "run.py")
    out = ROOT / f"{family}-{level}" / family
    out.mkdir(parents=True, exist_ok=True)
    T = dict(case=f"{family}-{level}")

    generate, gen = gmsh.model.mesh.generate, dict(start=None, end=None, seconds=0.0)

    def timed_generate(dim=3):
        t = now()
        gen["start"] = gen["start"] or t
        generate(dim)
        gen["end"] = now()
        gen["seconds"] += gen["end"] - t

    gmsh.model.mesh.generate = timed_generate
    t0 = now()
    case = cases.build(family, level)
    t1 = now()
    if gen["start"] is None:
        T["build_mesh"] = t1 - t0
    else:
        T.update(gmsh_shape=gen["start"] - t0, gmsh_triangulate=gen["seconds"],
                 after_triangulate=t1 - gen["end"])
    v = np.ascontiguousarray(case.vertices, dtype=float)
    f = np.ascontiguousarray(case.faces, dtype=np.uint32)

    t = now()
    geometries.write_stl(out / "mesh.stl", v, f)
    T["write_stl"] = now() - t

    options = dict(case.solver)
    options["symmetry_planes"] = [potflow.Plane(tuple(p), tuple(n))
                                  for p, n in options.get("symmetry_planes", [])]
    if "wake_direction" in options:
        options["wake_direction"] = tuple(options["wake_direction"])
    velocity = tuple(case.conditions[0]["velocity"])
    mach = case.conditions[0].get("mach", 0.0)

    t = now()
    solver = potflow.Solver(potflow.Mesh(v, f), backend="cpu", **options)
    T["repair"] = now() - t
    t = now()
    solver.prepare(velocity)
    T["wakes"] = now() - t
    t = now()
    result = solver.solve(velocity=velocity, mach=mach)
    T["solve"] = now() - t

    t = now()
    potflow.write_vtp(out / "surface.vtp", solver.mesh,
                      cell_data={"cp": result.cp, "velocity": result.velocity,
                                 "potential": result.potential})
    T["write_vtp"] = now() - t

    # The gallery's _sample, step by step
    sv, sf = np.asarray(solver.mesh.vertices), np.asarray(solver.mesh.faces)
    grid = gallery._grid(_grid_bounds(family, sv, bool(options["symmetry_planes"])))
    t = now()
    inside = gallery._inside(grid, sv, sf)
    T["field_inside"] = now() - t
    t = now()
    points = np.asarray(grid.points)[~inside]
    T["field_numpy"] = now() - t
    t = now()
    outside = np.asarray(solver.velocity_at(points, result))
    T["field_velocity"] = now() - t
    t = now()
    vel = np.zeros((grid.n_points, 3))
    vel[~inside] = outside
    speed = np.linalg.norm(vel, axis=1)
    grid.point_data["velocity"] = vel.astype(np.float32)
    grid.point_data["speed"] = speed.astype(np.float32)
    grid.point_data["cp"] = np.where(inside, np.nan, 1 - speed**2).astype(np.float32)
    grid.point_data["inside"] = inside.astype(np.uint8)
    T["field_numpy"] += now() - t
    t = now()
    grid.save(out / "flow.vti")
    T["write_vti"] = now() - t

    s = solver.stats
    force, q = np.asarray(result.force), result.dynamic_pressure
    a = math.atan2(velocity[2], velocity[0])
    cl = float((-force[0] * math.sin(a) + force[2] * math.cos(a)) / (q * case.reference["area"]))
    (out / "summary.json").write_text(json.dumps(dict(
        case=family, panels=int(s.panels), backend=s.backend, iterations=int(result.iterations),
        wind=list(velocity), CL=cl, seconds=dict(solve=T["repair"] + T["wakes"] + T["solve"]))))
    T.update(panels=int(s.panels), iterations=int(result.iterations), CL=cl,
             preconditioner=s.preconditioner, flow_points=int(grid.n_points),
             mb={p: (out / p).stat().st_size / 2**20
                 for p in ("mesh.stl", "surface.vtp", "flow.vti")},
             run_peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    _save(out, T)


def render(family: str, level: str) -> None:
    R = _load("gallery_render", GALLERY / "render.py")
    R.OUT = ROOT / f"{family}-{level}"
    T = dict(render_read=0.0, render_vtk=0.0)

    def timed(fn, key):
        def wrapper(*a, **k):
            t = now()
            r = fn(*a, **k)
            T[key] += now() - t
            return r
        return wrapper

    R._surface, R._flow = timed(R._surface, "render_read"), timed(R._flow, "render_read")
    for name in ("_plotter", "_add_body", "_shoot"):  # VTK: set up, shade and draw the scene
        setattr(R, name, timed(getattr(R, name), "render_vtk"))
    R._subtitle = lambda s, extra="": (  # the gallery's subtitle names its machine
        f"{s['panels']:,} panels  ·  {s['iterations']} GMRES iterations" +
        (f"  ·  {extra}" if extra else ""))

    t0 = now()
    if family == "aircraft":
        R.aircraft()
    else:  # the aircraft's pictures, for a body the gallery has no camera for
        s, surf, flow = R._summary(family), R._surface(family), R._flow(family)
        out = R.OUT / family
        lo, hi = np.array(surf.bounds[::2]), np.array(surf.bounds[1::2])
        c, d = (lo + hi) / 2, float((hi - lo).max())
        side = 1.0 if family == "crm" else -1.0  # the CRM is a half model: see its outside
        for name, up in (("cp", 1.0), ("cp_below", -1.0)):
            pl = R._plotter((2600, 1700))
            R._add_body(pl, surf, cp_suction=SUCTION[family])
            img = R._shoot(pl, dict(position=tuple(c + d * np.array([-0.87, side * 1.02,
                                                                       up * 0.8])),
                                    focus=tuple(c), zoom=1.25))
            R._figure(img, out / f"{name}.png", family, R._subtitle(s), SUCTION[family])
        b = flow.bounds
        seeds = np.linspace(b[4] + 0.05 * (b[5] - b[4]), b[5] - 0.05 * (b[5] - b[4]), 29) + 1e-3
        R._plane(flow, surf, out / "flow.png", family, R._subtitle(s), SUCTION[family], seeds,
                 b[0] + 0.02 * (b[1] - b[0]))
    T["render_total"] = now() - t0
    T["render_mpl"] = T["render_total"] - T["render_read"] - T["render_vtk"]
    T["render_peak_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    _save(R.OUT / family, T)


# Rows of the table: step, program, the times that make it up, and its group in the shares.
ROWS = [
    ("Build or import the shapes, fuse them", "gmsh (OpenCASCADE)", ["gmsh_shape"], "mesh"),
    ("Triangulate", "gmsh", ["gmsh_triangulate"], "mesh"),
    ("Collect the triangles", "gmsh, NumPy", ["after_triangulate"], "mesh"),
    ("Build the wing mesh", "potflow", ["build_mesh"], "mesh"),
    ("Write the mesh file (STL)", "NumPy", ["write_stl"], "files"),
    ("Repair, build wakes", "potflow", ["repair", "wakes"], "potflow"),
    ("Solve", "potflow", ["solve"], "potflow"),
    ("Write the surface file", "potflow", ["write_vtp"], "potflow"),
    ("Flow field: find the points inside the body", "NumPy", ["field_inside", "field_numpy"],
     "files"),
    ("Flow field: velocities", "potflow", ["field_velocity"], "potflow"),
    ("Write the flow-field file", "PyVista (VTK)", ["write_vti"], "files"),
    ("Read the files back", "PyVista (VTK)", ["render_read"], "files"),
    ("Render the 3D views", "PyVista (VTK)", ["render_vtk"], "files"),
    ("Lay out the figures", "Matplotlib", ["render_mpl"], "files"),
]
GROUPS = [("mesh", "Meshing"), ("potflow", "potflow"), ("files", "Files and pictures")]


def _seconds(x: float | None) -> str:
    if x is None:
        return "—"
    return "<0.1" if x < 0.05 else f"{x:.1f}" if x < 10 else f"{x:,.0f}"


def _panels(n: int) -> str:
    return f"{n / 1e3:.0f}k" if n < 1e6 else f"{n / 1e6:.1f}M"


def table() -> str:
    runs = [json.loads(p.read_text()) for p in ROOT.glob("*/*/times.json")]
    runs.sort(key=lambda r: (FAMILIES.index(r["case"].split("-")[0]), r["panels"]))
    names = {"aircraft": "Aircraft", "crm": "CRM", "wing": "Wing"}
    head = [f"{names[r['case'].split('-')[0]]}, {_panels(r['panels'])}" for r in runs]
    lines = ["| Step | Program | " + " | ".join(head) + " |",
             "|---|---|" + "--:|" * len(runs)]
    totals = [dict.fromkeys([g for g, _ in GROUPS], 0.0) for _ in runs]
    for step, program, keys, group in ROWS:
        cells = []
        for r, total in zip(runs, totals):
            parts = [r[k] for k in keys if k in r]
            cells.append(_seconds(sum(parts) if parts else None))
            total[group] += sum(parts)
        lines.append(f"| {step} | {program} | " + " | ".join(cells) + " |")
    lines.append("| **Total** | | " + " | ".join(
        f"**{_seconds(sum(t.values()))}**" for t in totals) + " |")
    for group, label in GROUPS:
        lines.append(f"| {label} | | " + " | ".join(
            f"{t[group] / sum(t.values()):.0%}" for t in totals) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        print(table())
    else:
        {"run": run, "render": render}[sys.argv[1]](sys.argv[2], sys.argv[3])
