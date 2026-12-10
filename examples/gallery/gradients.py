"""Where the shape decides the lift: the gradient of each case's lift coefficient CL with respect to
every vertex of its mesh, from one adjoint solve.

    python gradients.py              # every case
    python gradients.py aircraft     # some of them
    python gradients.py --draw       # only the pictures, from the files written before

Writes, under output/<case>/: gradient.vtp (per vertex: dCL_dx, the derivative of CL with respect
to the vertex's position; dCL_dx_area, its length per unit area; dCL_dn, its outward part per unit
area; dCL_dx_treecode, dCL_dx at the solver's default settings) and gradient.json (CL, times, and
a check of the gradient against finite differences), and draws gradient.png (and for the aircraft
gradient_section.png, across its wing against thin-airfoil theory).

The pictures' gradients integrate every panel pair exactly: the treecode's gradient takes its
clusters' centres as fixed, though they follow the vertices, so where the gradient is small its
error can be as large (compare dCL_dx_treecode).

Per unit area: a vertex's derivative divided by a third of its faces' area, so that moving the
surface by d(x) changes CL by about the integral of this times d, whatever the panels' sizes.

Bodies on the ground are solved alone above a symmetry plane at z = 0, which mirrors them, so that
CL is the lift of the body itself. (Built together with their mirror image, as run.py builds them,
their mesh's lift is zero by symmetry, and so is its gradient for every symmetric change.)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap, LogNorm

import potflow
import render
import run

OUT = Path(__file__).resolve().parent / "output"


def _build(case: dict):
    if case["ground"]:
        return case["build"](mirrored=False)
    return case["build"]()


def _solver(case: dict, vertices, faces, **options) -> potflow.Solver:
    planes = [potflow.Plane(point=(0, 0, 0), normal=(0, 0, 1))] if case["ground"] else []
    return potflow.Solver(potflow.Mesh(vertices, faces), wakes=case["wakes"],
                          wake_direction=case.get("wake_direction"), symmetry_planes=planes,
                          **options)


def _surface(vertices, faces, ground: bool):
    """The faces the flow sees (those on the ground dropped), and per vertex a third of their area
    and their area-weighted normal."""
    if ground:
        faces = faces[np.abs(vertices[faces][:, :, 2]).max(axis=1) > 1e-9 * np.ptp(vertices)]
    t = vertices[faces]
    area = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2
    a, n = np.zeros(len(vertices)), np.zeros_like(vertices)
    for k in range(3):
        np.add.at(a, faces[:, k], np.linalg.norm(area, axis=1) / 3)
        np.add.at(n, faces[:, k], area)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    return faces, area, a, n


def _plan_area(area) -> float:
    """The area the body shades from above: its upward-facing area projected on the ground."""
    return float(np.maximum(area[:, 2], 0).sum())


def _cl(result, s: float) -> float:
    return potflow.coefficients(result, s)["CL"]


def _deformation(vertices, ground: bool, seed: int = 1) -> np.ndarray:
    """A smooth random displacement, one wave per axis across the body, at most 1 long; vertical
    motion fades to zero at the ground, which its vertices must stay on."""
    rng = np.random.default_rng(seed)
    lo, hi = vertices.min(0), vertices.max(0)
    size = float(np.linalg.norm(hi - lo))
    x = (vertices - lo) / size
    d = np.stack([np.sin(2 * math.pi * x @ rng.normal(size=3) + rng.uniform(0, 2 * math.pi))
                  for _ in range(3)], axis=1)
    if ground:
        d[:, 2] *= vertices[:, 2] / hi[2]
    return d


def _exact(case, vertices, faces) -> potflow.Solver:
    """Every panel pair integrated exactly, GMRES converged far below its usual tolerance."""
    return _solver(case, vertices, faces, tree_theta=0.0, far_field=1e9, tolerance=1e-10,
                   max_iterations=2000)


def _check(case, solver, vertices, g, s, d, steps=(4e-3, 2e-3)) -> dict:
    """The derivative of CL along the deformation d from the exact solver's gradient g, against
    fourth-order central differences of its CL. (Through the treecode, near and far choices
    change as vertices move, which puts steps in CL that differences would see.) Steps are
    fractions of the body's size; GPUs compute in single precision, so smaller ones see its
    rounding."""
    size = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    differences = []
    for step in steps:
        h = step * size
        cl = {k: _cl(solver.moved(vertices + k * h * d).solve(velocity=case["wind"]), s)
              for k in (-2, -1, 1, 2)}
        differences.append((8 * (cl[1] - cl[-1]) - (cl[2] - cl[-2])) / (12 * h))
    return {"adjoint": float(np.sum(g * d)), "steps": list(steps),
            "finite_differences": differences}


def _gradient(solver, result, s) -> np.ndarray:
    return np.asarray(potflow.coefficient_gradients(solver, result, s, which=("CL",))["CL"]
                      .vertices)


def compute(name: str) -> dict:
    case = run.CASES[name]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    vertices, faces = _build(case)
    kept, area, a, n = _surface(vertices, faces, case["ground"])
    s = case.get("reference_area") or _plan_area(area)

    times = {}
    for label, make in (("default", _solver), ("exact", _exact)):
        for _ in range(2):  # the second run's times: the first compiles the GPU's kernels
            t0 = time.perf_counter()
            solver = make(case, vertices, faces)
            result = solver.solve(velocity=case["wind"])
            t1 = time.perf_counter()
            g = _gradient(solver, result, s)
            t2 = time.perf_counter()
        times[label] = {"solve": t1 - t0, "gradient": t2 - t1, "solver": solver,
                        "result": result, "g": g}
    fast, exact = times["default"], times["exact"]
    g = exact["g"]
    used = a > 0
    per_area = np.where(used, np.linalg.norm(g, axis=1) / np.where(used, a, 1), 0.0)
    outward = np.where(used, np.einsum("ij,ij->i", g, n) / np.where(used, a, 1), 0.0)

    surface = pv.PolyData(vertices, np.c_[np.full(len(kept), 3), kept].ravel())
    surface.point_data["dCL_dx"] = g
    surface.point_data["dCL_dx_area"] = per_area
    surface.point_data["dCL_dn"] = outward
    surface.point_data["dCL_dx_treecode"] = fast["g"]
    surface.save(out / "gradient.vtp")

    stats = fast["solver"].stats
    d = _deformation(vertices, case["ground"])
    summary = {
        "case": name, "panels": int(stats.panels), "wake_strips": int(stats.wake_strips),
        "vertices": int(used.sum()), "backend": stats.backend, "ground": case["ground"],
        "reference_area": s, "CL": _cl(fast["result"], s), "CL_exact": _cl(exact["result"], s),
        "iterations": int(fast["result"].iterations),
        "seconds": {k: {"solve": v["solve"], "gradient": v["gradient"]} for k, v in times.items()},
        "per_area_percentiles": dict(zip(
            ("1", "10", "50", "90", "99", "99.9", "max"),
            map(float, np.percentile(per_area[used], [1, 10, 50, 90, 99, 99.9, 100])))),
        # CL does not change when the body moves as a whole (along the ground, for those on it),
        # so its gradient sums to zero over the vertices.
        "sum": {"exact": g.sum(0).tolist(), "treecode": fast["g"].sum(0).tolist()},
        # The treecode's gradient's derivative along the check's deformation.
        "check": {**_check(case, exact["solver"], vertices, g, s, d),
                  "treecode": float(np.sum(fast["g"] * d))},
    }
    (out / "gradient.json").write_text(json.dumps(summary, indent=2))
    c = summary["check"]
    print(f"{name:11s} {summary['panels']:7d} panels  CL {summary['CL']:+.4f}  "
          f"solve {fast['solve']:5.2f} s  gradient {fast['gradient']:5.2f} s  (exact "
          f"{exact['solve']:5.2f} s, {exact['gradient']:5.2f} s)  along d: {c['adjoint']:+.6e}"
          f" (treecode {c['treecode']:+.6e}), differences "
          f"{', '.join(f'{v:+.6e}' for v in c['finite_differences'])}", flush=True)
    return summary


# --- pictures --------------------------------------------------------------------------------------

# One hue, light to dark: the sensitivity's size, on a log scale. (Blue and red mean Cp in the
# gallery.)
VIOLET = LinearSegmentedColormap.from_list("sensitivity", [
    "#f4f2f7", "#e2daf0", "#c9b8e6", "#ac93d8", "#8e6dc6", "#7049ad", "#53308e", "#381b69",
    "#1f0d40"])

# Per case: window, camera, the ground drawn under the body, title and note.
VIEWS = {
    "sphere": dict(
        size=(2200, 1600), camera=dict(position=(0.0, -5.5, 1.6), focus=(0, 0, 0), zoom=0.85),
        title="Sphere: the gradient of lift shows the mesh",
        note="Without a wake, potential flow gives no lift whatever the shape (d'Alembert), so the "
             "true gradient is zero: what remains is the panels' pattern."),
    "aircraft": dict(
        size=(2600, 1700),
        camera=dict(position=(-5.5, -13.5, 10.5), focus=(6.3, 0.3, -0.4), zoom=1.25),
        title="Light aircraft: where moving the surface changes the lift",
        note="Strongest along the wings' and tailplane's trailing edges; the fuselage barely "
             "matters."),
    "quadcopter": dict(
        size=(2400, 1600), camera=dict(position=(-0.55, -0.55, 0.42), focus=(0, 0, -0.01),
                                       zoom=1.1),
        title="Quadcopter: the gradient of lift shows the mesh",
        note="Without a wake, potential flow gives no lift whatever the shape (d'Alembert), so the "
             "true gradient is zero: what remains is the panels' pattern."),
    "ahmed": dict(
        size=(2400, 1500), ground=((-0.3, 1.4), (-0.4, 0.4)),
        camera=dict(position=(-0.9, -1.45, 0.85), focus=(0.5, 0.0, 0.17), zoom=1.05),
        title="Ahmed body: where moving the surface changes its lift on the ground",
        note="Strongest around the nose and along the roof's edges."),
    "buildings": dict(
        size=(2600, 1700), ground=((-200, 230), (-150, 160)),
        camera=dict(position=(-360, -450, 360), focus=(0, 0, 55), zoom=1.0),
        title="City block: where moving the surface changes the wind's uplift",
        note="Strongest along the roofs' edges, where the wind's suction peaks."),
    "box": dict(
        size=(2200, 1500), ground=((-1.6, 2.2), (-1.3, 1.3)),
        camera=dict(position=(-2.8, -3.4, 2.6), focus=(0.1, 0.0, 0.35), zoom=1.1),
        title="1 m cube on the floor: where moving the surface changes its uplift",
        note="Strongest along the roof's edges, where the wind's suction peaks."),
    "table": dict(
        size=(2400, 1500), ground=((-1.3, 1.9), (-0.95, 0.95)),
        camera=dict(position=(-2.4, -2.6, 1.8), focus=(0.0, 0.0, 0.42), zoom=1.1),
        title="Table: where moving the surface changes its lift",
        note="Strongest along the top's edges, the windward one most; the legs barely matter."),
}


def _log_bar(lo: float, hi: float):
    def bar(fig, rect):
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=LogNorm(lo, hi), cmap=VIOLET),
                          cax=fig.add_axes(rect), orientation="horizontal", extend="both")
        cb.set_label("|dCL/dx| per unit area (1/m³): CL's change per metre a patch of surface "
                     "moves, per square metre of it", fontsize=9.5, color=render.INK_2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=9.5)
    return bar


def draw(name: str) -> None:
    s = json.loads((OUT / name / "gradient.json").read_text())
    surface = pv.read(OUT / name / "gradient.vtp")
    view = VIEWS[name]
    value = np.asarray(surface.point_data["dCL_dx_area"])
    lo, hi = np.percentile(value[value > 0], [20, 99.5])
    surface.point_data["c"] = np.clip(np.log10(np.maximum(value, 1e-300) / lo)
                                      / np.log10(hi / lo), 0, 1)
    pl = render._plotter(view["size"])
    if "ground" in view:
        render._add_ground(pl, *view["ground"])
    pl.add_mesh(surface, scalars="c", cmap=VIOLET, clim=(0, 1), show_scalar_bar=False,
                smooth_shading=True, split_sharp_edges=True, ambient=0.45, diffuse=0.6)
    img = render._shoot(pl, view["camera"])
    where = "alone above the ground, a symmetry plane  ·  " if s["ground"] else ""
    cl = f"{s['CL_exact']:+.3f}" if abs(s["CL_exact"]) >= 5e-4 else "0.000"
    subtitle = (f"{s['panels']:,} panels  ·  {where}CL {cl}  ·  gradient from "
                f"one adjoint solve, every panel pair integrated exactly")
    render._figure(img, OUT / name / "gradient.png", view["title"], subtitle, None, view["note"],
                   bar=_log_bar(lo, hi))


def section(y0: float = 3.25, band: float = 0.05) -> None:
    """The aircraft's outward sensitivity across its wings at y = +-y0 against thin-airfoil
    theory's for a change of camber: pushing the upper surface out by dn at x raises the camber
    line by dn/2, which raises the section's lift coefficient by 2 / (c^2 sqrt(u) (1 - u)^1.5)
    times that per unit chord (u = x/c), and CL by c / S times the section's."""
    surface = pv.read(OUT / "aircraft" / "gradient.vtp")
    case = run.CASES["aircraft"]
    x = np.asarray(surface.points)
    _, _, a, n = _surface(x, np.asarray(surface.regular_faces), False)
    dn = np.asarray(surface.point_data["dCL_dn"])
    # The wing as geometries.aircraft builds it: chord 2 m at the root, 0.8 m at 6.5 m, leading
    # edge swept back 15 degrees from x = 4.2 m.
    c = 2.0 - 1.2 * y0 / 6.5
    u = (x[:, 0] - 4.2 - y0 * math.tan(math.radians(15))) / c
    on = (np.abs(np.abs(x[:, 1]) - y0) < band) & (a > 0) & (u > -0.01) & (u < 1.01)
    upper = on & (n[:, 2] > 0)
    lower = on & (n[:, 2] <= 0)
    t = np.linspace(0.004, 0.996, 500)
    theory = 1 / (case["reference_area"] * c * np.sqrt(t) * (1 - t) ** 1.5)

    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=200)
    ax.plot(t, theory, color=render.INK, lw=1.4, ls=(0, (5, 3)), zorder=2)
    ax.plot(u[upper], dn[upper], "o", ms=4.5, color="#d95f1c", mec="white", mew=0.6, zorder=3)
    ax.plot(u[lower], -dn[lower], "s", ms=4, color="#6d44ab", mec="white", mew=0.6, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 200)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Distance from the leading edge, x/c")
    ax.set_ylabel("dCL/dn per unit area (1/m³)")
    ax.grid(color=render.GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.text(0.22, 0.42, "upper surface: pushed out, CL rises", color="#d95f1c", fontsize=10)
    ax.text(0.25, 0.075, "lower surface: pushed out, CL falls (sign flipped)", color="#6d44ab",
            fontsize=10)
    ax.text(0.71, 0.16, "dashed: thin-airfoil theory,\nno fitting", color=render.INK,
            fontsize=10)
    ax.set_title(f"Light aircraft: the gradient across the wing at y = ±{y0} m, against theory",
                 loc="left", fontsize=13, color=render.INK, weight="bold")
    fig.tight_layout()
    path = OUT / "aircraft" / "gradient_section.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path.relative_to(OUT.parent), flush=True)


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "--draw"] or list(run.CASES)
    for name in names:
        if "--draw" not in sys.argv:
            compute(name)
        draw(name)
        if name == "aircraft":
            section()
