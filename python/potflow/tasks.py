"""Whole tasks with plain inputs and JSON-ready outputs, shared by the CLI and the MCP server.

Axes are the mesh's. At zero angles the freestream blows along +x; the angle of attack alpha tilts
it toward +z and the sideslip beta toward +y:

    velocity = speed * (cos(alpha) cos(beta), sin(beta), sin(alpha) cos(beta))
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np

from . import Conditions, Mesh, Plane, Solver, coefficients, read_mesh, write_vtp

Vec = Sequence[float]
MeshLike = Union[str, Path, Mesh]


def freestream(speed: float, alpha_deg: float = 0.0, beta_deg: float = 0.0) -> tuple:
    a, b = math.radians(alpha_deg), math.radians(beta_deg)
    return (speed * math.cos(a) * math.cos(b), speed * math.sin(b), speed * math.sin(a) * math.cos(b))


def plane(spec: str) -> Plane:
    """An axis-aligned symmetry plane from text: "y" or "y=0" (a half model's centre plane),
    "z=-0.4" (the ground under a body)."""
    axis, _, offset = spec.replace(" ", "").lower().partition("=")
    if axis not in ("x", "y", "z"):
        raise ValueError(f"symmetry plane {spec!r}: expected x, y or z, then optionally =offset")
    i = "xyz".index(axis)
    point, normal = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    point[i], normal[i] = float(offset) if offset else 0.0, 1.0
    return Plane(point=tuple(point), normal=tuple(normal))


# Accuracy presets: the treecode's theta for each (None: the solver's default, 0.4 where the
# treecode pays off). "high" makes its error about nine times smaller (a thin wing's lift within
# 0.04% of exact panel integrals, from 0.36%) for about 40-55% more time.
ACCURACY = {"standard": None, "high": 0.25}


def _tree_theta(accuracy: str) -> Optional[float]:
    if accuracy not in ACCURACY:
        raise ValueError(f"accuracy {accuracy!r}: expected one of {', '.join(ACCURACY)}")
    return ACCURACY[accuracy]


def _load(mesh: MeshLike) -> Mesh:
    return mesh if isinstance(mesh, Mesh) else read_mesh(Path(mesh).expanduser())


def _repair_dict(r) -> dict:
    keys = ("welded_vertices", "removed_faces", "flipped_faces", "boundary_edges",
            "nonmanifold_edges", "components", "closed_components")
    return {k: getattr(r, k) for k in keys}


# More of the surface than this in oversized panels (Stats.oversized_area): warn. Meshers' meshes
# have none; a few at a coarse wing's tips stay below it.
_OVERSIZED_WARNING = 0.05


def _warnings(solver: Solver, lifting_expected: bool) -> list:
    st = solver.stats
    w = []
    if st.oversized_area > _OVERSIZED_WARNING:
        w.append(f"{100 * st.oversized_area:.0f}% of the surface is in panels too large for the "
                 "flow about them (longer than a fifth of their body, or than 8 times the "
                 "smallest panel they touch). Results will be off: by several percent on an "
                 "evenly coarse mesh, grossly on a CAD export's tessellation (a wing's lift by a "
                 "factor of two or more). Remesh the surface with a mesher (gmsh, say) into "
                 "panels that grade smoothly, fine where the shape changes quickly.")
    if st.hole_edges:
        w.append(f"The mesh has {st.hole_edges} open edges on pieces solved as closed bodies with "
                 "holes (too little of them is open to be thin sheets): pressures near the holes "
                 "are unreliable.")
    if st.repair.nonmanifold_edges:
        w.append(f"The mesh has {st.repair.nonmanifold_edges} non-manifold edges (more than two "
                 "faces on an edge): results near them are unreliable.")
    if lifting_expected and st.trailing_edges == 0:
        w.append("No trailing edges were found, so the body produces no lift (no wake). If it "
                 "should lift, check the freestream direction or lower trailing_edge_angle.")
    return w


# Supersonic over more than this fraction of the surface: warn. Singular spots (where a wing's flat
# tip meets its trailing edge, a thin sheet's leading edge) stay below it.
_SUPERSONIC_WARNING = 1e-3


def _flow_warnings(results) -> list:
    worst = max(results, key=lambda r: r.supersonic_fraction)
    if worst.supersonic_fraction <= _SUPERSONIC_WARNING:
        return []
    return [f"The flow is locally supersonic over {100 * worst.supersonic_fraction:.1f}% of the "
            f"surface at Mach {worst.conditions.mach:g}: the compressibility correction (linear, "
            "subsonic) does not hold there, so pressures and forces are unreliable."]


def _vec(v) -> list:
    return [float(x) for x in v]


def info(mesh: MeshLike, trailing_edge_angle: float = 135.0, speed: float = 1.0,
         alpha_deg: float = 0.0, beta_deg: float = 0.0, thin_sheets: bool = True,
         symmetry: Sequence[str] = ()) -> dict:
    """Mesh facts after repair, thin sheets, and the trailing edges that shed wakes for a
    freestream; with symmetry planes, of the mesh mirrored across them."""
    m = _load(mesh)
    solver = Solver(m, trailing_edge_angle=trailing_edge_angle, thin_sheets=thin_sheets,
                    symmetry_planes=[plane(s) for s in symmetry])
    solver.prepare(freestream(1.0, alpha_deg, beta_deg))
    verts = np.asarray(solver.mesh.vertices)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    st = solver.stats
    return {
        "vertices": solver.mesh.num_vertices,
        "faces": solver.mesh.num_faces,
        "bounding_box": {"min": _vec(lo), "max": _vec(hi), "size": _vec(hi - lo)},
        "trailing_edges": st.trailing_edges,
        "sheet_panels": st.sheet_panels,
        "hole_edges": st.hole_edges,
        "oversized_area": st.oversized_area,
        "repair": _repair_dict(st.repair),
        "warnings": _warnings(solver, lifting_expected=False),
    }


def _summary(solver: Solver, result, reference_area, reference_length) -> dict:
    cp = np.asarray(result.cp)
    out = {
        "velocity": _vec(result.conditions.velocity),
        "rotation": _vec(result.conditions.rotation),
        "force": _vec(result.force),
        "moment": _vec(result.moment),
        "dynamic_pressure": result.dynamic_pressure,
        **({"mach": result.conditions.mach, "supersonic_fraction": result.supersonic_fraction}
           if result.conditions.mach > 0 else {}),
        "cp": {"min": float(cp.min()), "max": float(cp.max())},
        "iterations": result.iterations,
        "residual": result.residual,
    }
    if reference_area:
        out["coefficients"] = coefficients(result, reference_area, reference_length)
    return out


def solve(mesh: MeshLike, speed: float = 1.0, alpha_deg: float = 0.0, beta_deg: float = 0.0,
          velocity: Optional[Vec] = None, rotation: Vec = (0.0, 0.0, 0.0),
          reference_point: Vec = (0.0, 0.0, 0.0), density: float = 1.225, mach: float = 0.0,
          reference_area: Optional[float] = None, reference_length: float = 1.0,
          backend: str = "auto", wakes: bool = True, trailing_edge_angle: float = 135.0,
          thin_sheets: bool = True, symmetry: Sequence[str] = (),
          output: Optional[Union[str, Path]] = None, accuracy: str = "standard") -> dict:
    """Solves one condition and summarises it; optionally writes the surface fields to .vtp
    (on thin sheets also cp_back and velocity_back, their other side's). mach > 0 corrects for
    subsonic compressibility; symmetry planes (see plane()) mirror the flow, as for a half model
    or the ground; accuracy is a key of ACCURACY."""
    theta = _tree_theta(accuracy)
    t0 = time.perf_counter()
    m = _load(mesh)
    t1 = time.perf_counter()
    solver = Solver(m, backend=backend, wakes=wakes, trailing_edge_angle=trailing_edge_angle,
                    thin_sheets=thin_sheets, symmetry_planes=[plane(s) for s in symmetry],
                    tree_theta=theta)
    v = tuple(velocity) if velocity is not None else freestream(speed, alpha_deg, beta_deg)
    result = solver.solve(velocity=v, rotation=tuple(rotation),
                          reference_point=tuple(reference_point), density=density, mach=mach)
    t2 = time.perf_counter()
    st = solver.stats
    out = {
        "panels": st.panels,
        "trailing_edges": st.trailing_edges,
        "sheet_panels": st.sheet_panels,
        "backend": st.backend,
        **_summary(solver, result, reference_area, reference_length),
        "seconds": {"read": t1 - t0, "solve": t2 - t1},
        "warnings": _warnings(solver, lifting_expected=False) + _flow_warnings([result]),
    }
    if output is not None:
        path = Path(output).expanduser()
        cells = {"cp": result.cp, "velocity": result.velocity, "potential": result.potential}
        if st.sheet_panels:
            cells.update(cp_back=result.cp_back, velocity_back=result.velocity_back)
        write_vtp(path, solver.mesh, cell_data=cells)
        out["output"] = str(path)
    return out


def sweep(mesh: MeshLike, alphas_deg: Iterable[float], betas_deg: Iterable[float] = (0.0,),
          speed: float = 1.0, density: float = 1.225, mach: float = 0.0,
          reference_area: Optional[float] = None, reference_length: float = 1.0,
          reference_point: Vec = (0.0, 0.0, 0.0), backend: str = "auto", wakes: bool = True,
          trailing_edge_angle: float = 135.0, thin_sheets: bool = True,
          symmetry: Sequence[str] = (), fixed_wake: bool = False,
          accuracy: str = "standard") -> dict:
    """Solves every (alpha, beta) pair.

    With fixed_wake the wakes stream along +x for every condition (and the compressibility
    correction stretches along it), so the whole sweep costs at most three solves; otherwise each
    direction is solved with wakes along its own freestream.
    """
    theta = _tree_theta(accuracy)
    t0 = time.perf_counter()
    m = _load(mesh)
    solver = Solver(m, backend=backend, wakes=wakes, trailing_edge_angle=trailing_edge_angle,
                    thin_sheets=thin_sheets, symmetry_planes=[plane(s) for s in symmetry],
                    wake_direction=(1.0, 0.0, 0.0) if fixed_wake else None, tree_theta=theta)
    pairs = [(a, b) for b in betas_deg for a in alphas_deg]
    conds = [Conditions(velocity=freestream(speed, a, b), reference_point=tuple(reference_point),
                        density=density, mach=mach) for a, b in pairs]
    results = solver.solve_all(conds)
    rows = []
    for (a, b), r in zip(pairs, results):
        rows.append({"alpha_deg": a, "beta_deg": b,
                     **_summary(solver, r, reference_area, reference_length)})
    st = solver.stats
    return {
        "panels": st.panels,
        "trailing_edges": st.trailing_edges,
        "sheet_panels": st.sheet_panels,
        "backend": st.backend,
        "rows": rows,
        "seconds": time.perf_counter() - t0,
        "warnings": _warnings(solver, lifting_expected=False) + _flow_warnings(results),
    }
