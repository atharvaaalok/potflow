"""The gallery's aircraft as a CAD program exports it, solved against gmsh's mesh of it.

CAD programs write STL by tessellating each face of the model with as few triangles as its
curvature allows: fans of needles across flat faces, strips the length of the fuselage, a trailing
edge in a few segments. This builds the aircraft as run.py does, writes it to STEP, tessellates
that with OpenCASCADE (the kernel behind many CAD programs' STL export) at two settings, solves
each, and draws the coarser beside gmsh's panels.

    pip install cadquery-ocp    # OpenCASCADE for Python, besides requirements.txt
    python run.py aircraft      # gmsh's mesh and its solution, for comparison
    python cad_export.py        # output/aircraft_cad/: STLs, surfaces, summary.json, cad.png
"""
from __future__ import annotations

import json
import math

import gmsh
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.StlAPI import StlAPI_Writer
from OCP.STEPControl import STEPControl_Reader

import geometries as geo
import potflow
import render
import run

OUT = run.OUT / "aircraft_cad"
# Chordal deviation as a fraction of the model's diagonal, and angular deviation (radians): about
# a CAD program's "fine" and "standard" STL settings.
SETTINGS = {"fine": (5e-4, 0.1), "standard": (2e-3, 0.3)}


def step(path):
    """Builds the aircraft and writes its solid to STEP instead of meshing it."""
    def write(*args, **kwargs):
        geo.occ.synchronize()
        gmsh.write(str(path))
        gmsh.finalize()
    mesh, geo._mesh = geo._mesh, write
    try:
        geo.aircraft()
    finally:
        geo._mesh = mesh


def tessellate(step_path, settings):
    """STL files of the STEP model, one per setting, as OpenCASCADE's BRepMesh makes them."""
    reader = STEPControl_Reader()
    reader.ReadFile(str(step_path))
    reader.TransferRoots()
    shape = reader.OneShape()
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    lo, hi = box.CornerMin(), box.CornerMax()
    diagonal = math.dist((lo.X(), lo.Y(), lo.Z()), (hi.X(), hi.Y(), hi.Z()))
    paths = {}
    for name, (deviation, angle) in settings.items():
        BRepTools.Clean_s(shape)  # else the finer tessellation is kept
        BRepMesh_IncrementalMesh(shape, deviation * diagonal, False, angle, True)
        paths[name] = OUT / f"{name}.stl"
        StlAPI_Writer().Write(shape, str(paths[name]))
    return paths


def solve(mesh, case):
    solver = potflow.Solver(mesh, wakes=case["wakes"], wake_direction=case["wake_direction"])
    result = solver.solve(velocity=case["wind"])
    f, a = np.asarray(result.force), math.radians(4.0)
    lift = -f[0] * math.sin(a) + f[2] * math.cos(a)
    cl = lift / (result.dynamic_pressure * case["reference_area"])
    st = solver.stats
    return solver, result, dict(panels=st.panels, trailing_edges=st.trailing_edges,
                                oversized_area=st.oversized_area, CL=cl,
                                cp_min=float(np.min(result.cp)), iterations=result.iterations)


def view(path, edges):
    """The aircraft from above and behind the left wing, coloured by each panel's Cp."""
    s = pv.read(path)
    s.cell_data["c"] = render._cp_scalars(s.cell_data["cp"], 1.5)
    pl = render._plotter((2200, 1500))
    pl.add_mesh(s, scalars="c", cmap=render.CP_MAP, clim=(0, 1), show_scalar_bar=False,
                show_edges=edges, edge_color="#3c3c3c", line_width=0.6, ambient=0.45, diffuse=0.6)
    return render._shoot(pl, dict(position=(16.0, -15.5, 12.0), focus=(6.0, -0.8, 0.3), zoom=1.15))


def figure(cad, gmsh_mesh, summary):
    fig = plt.figure(figsize=(12, 5.6), dpi=200)
    for i, (img, (title, s)) in enumerate(zip((cad, gmsh_mesh), summary)):
        ax = fig.add_axes((0.01 + 0.5 * i, 0.17, 0.48, 0.66))
        ax.imshow(img)
        ax.axis("off")
        fig.text(0.02 + 0.5 * i, 0.9, title, fontsize=13, weight="bold", va="top")
        fig.text(0.02 + 0.5 * i, 0.845,
                 f"{s['panels']:,} panels  ·  {s['trailing_edges']:,} trailing edges  ·  "
                 f"CL {s['CL']:.2f}  ·  oversized {100 * s['oversized_area']:.0f}%",
                 fontsize=10, color=render.INK_2, va="top")
    fig.text(0.02, 0.985, "The same aircraft at 4°, as a CAD program exports it and as a mesher "
             "makes it", fontsize=15, weight="bold", va="top")
    render._cp_bar(fig, (0.28, 0.07, 0.44, 0.03), 1.5)
    fig.savefig(OUT / "cad.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    case = run.CASES["aircraft"]
    step(OUT / "aircraft.step")
    summary = {}
    for name, path in tessellate(OUT / "aircraft.step", SETTINGS).items():
        solver, result, summary[name] = solve(potflow.read_mesh(path), case)
        potflow.write_vtp(OUT / f"{name}.vtp", solver.mesh, cell_data={"cp": result.cp})
    _, _, summary["gmsh"] = solve(potflow.read_mesh(run.OUT / "aircraft" / "mesh.stl"), case)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, s in summary.items():
        print(f"{name:9s} {s['panels']:7,d} panels  {s['trailing_edges']:5,d} trailing edges  "
              f"CL {s['CL']:6.2f}  Cp min {s['cp_min']:10.4g}  "
              f"oversized {100 * s['oversized_area']:3.0f}%")
    figure(view(OUT / "standard.vtp", edges=True),
           view(run.OUT / "aircraft" / "surface.vtp", edges=False),
           [("Exported from CAD (standard STL settings)", summary["standard"]),
            ("Meshed by gmsh, as run.py does", summary["gmsh"])])
    print("wrote", (OUT / "cad.png").relative_to(run.OUT.parent))
