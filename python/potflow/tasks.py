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

from . import (
    Conditions,
    Mesh,
    Plane,
    Solver,
    build_info,
    coefficient_gradients,
    coefficients,
    read_mesh,
    write_vtp,
)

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


def _convergence_warnings(solved, what: str = "solve") -> list:
    """For results, or gradients (whose solve is the adjoint)."""
    short = [s for s in solved if not s.converged]
    if not short:
        return []
    worst = max(short, key=lambda s: s.residual)
    return [f"The {what} did not converge (relative residual {worst.residual:.1e} after "
            f"{worst.iterations} iterations): do not use its results, which can be far off. The "
            "usual cause is a fault in the mesh, such as folded faces or a trailing edge closed "
            "too thin, or a wake running into a surface."]


def _flow_warnings(results) -> list:
    w = _convergence_warnings(results)
    worst = max(results, key=lambda r: r.supersonic_fraction)
    if worst.supersonic_fraction <= _SUPERSONIC_WARNING:
        return w
    w.append(f"The flow is locally supersonic over {100 * worst.supersonic_fraction:.1f}% of the "
             f"surface at Mach {worst.conditions.mach:g}: the compressibility correction (linear, "
             "subsonic) does not hold there, so pressures and forces are unreliable.")
    return w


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
        "converged": result.converged,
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
        "preconditioner": st.preconditioner,
        "build": build_info(),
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
        "preconditioner": st.preconditioner,
        "build": build_info(),
        "rows": rows,
        "seconds": time.perf_counter() - t0,
        "warnings": _warnings(solver, lifting_expected=False) + _flow_warnings(results),
    }


COEFFICIENTS = ("CL", "CD", "CDi", "CFx", "CFy", "CFz", "CMx", "CMy", "CMz")


def _angles(v) -> tuple:
    """Speed, alpha and beta (radians) of a freestream velocity, as freestream() takes them."""
    v = np.asarray(v, dtype=float)
    speed = float(np.linalg.norm(v))
    return speed, math.atan2(v[2], v[0]), math.asin(max(-1.0, min(1.0, v[1] / speed)))


def _normal_sensitivity(mesh: Mesh, g: np.ndarray) -> tuple:
    """Per vertex, the objective's change per unit of outward displacement per unit area:
    (g_v . n_v) / A_v, with n_v its faces' area-weighted normal and A_v a third of their area,
    so that moving the surface by d(x) along its normals changes the objective by about the
    integral of this times d. Unlike g, it does not shrink as the mesh is refined. Zero at
    vertices of no face. Also whether each vertex is on smooth surface: its faces' area vectors
    sum to at least half their areas (sharp edges' and corners' normals cancel)."""
    x = np.asarray(mesh.vertices, dtype=float)
    f = np.asarray(mesh.faces, dtype=np.int64)
    area = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]) / 6.0
    n, a = np.zeros_like(x), np.zeros(len(x))
    for k in range(3):
        np.add.at(n, f[:, k], area)
        np.add.at(a, f[:, k], np.linalg.norm(area, axis=1))
    size = np.linalg.norm(n, axis=1)
    out = np.zeros(len(x))
    used = (size > 0) & (a > 0)
    out[used] = np.einsum("ij,ij->i", g[used], n[used]) / (size[used] * a[used])
    return out, used & (size >= 0.5 * a)


def sensitivity(mesh: MeshLike, of: Sequence[str] = ("CL",), speed: float = 1.0,
                alpha_deg: float = 0.0, beta_deg: float = 0.0, velocity: Optional[Vec] = None,
                rotation: Vec = (0.0, 0.0, 0.0), reference_point: Vec = (0.0, 0.0, 0.0),
                density: float = 1.225, mach: float = 0.0,
                reference_area: Optional[float] = None, reference_length: float = 1.0,
                backend: str = "auto", wakes: bool = True, trailing_edge_angle: float = 135.0,
                thin_sheets: bool = True, symmetry: Sequence[str] = (),
                output: Optional[Union[str, Path]] = None, accuracy: str = "standard") -> dict:
    """Solves one condition, then the derivatives of force and moment coefficients (names in
    COEFFICIENTS) with respect to the conditions and the shape, all through one adjoint solve.

    Per coefficient: its derivatives per degree of alpha and beta, per unit of Mach number, of
    rotation (rad per unit time: damping derivatives) and of the reference point; and where on the
    surface (sharp edges aside) moving it outward raises or lowers the coefficient most, per unit
    area (see _normal_sensitivity). Lift's sensitivity to the shape is singular at sharp trailing
    edges (as (1 - x/c)^-1.5 in thin-airfoil theory), so these places are near them and their
    values grow as the mesh there is refined: compare places, not sizes, across meshes. output
    writes per vertex d<name>_dx (the derivative with respect to the vertex's position) and
    d<name>_dn (the outward sensitivity per unit area) to .vtp.
    """
    if not reference_area:
        raise ValueError("sensitivity needs reference_area for the coefficients")
    names = list(dict.fromkeys(of))
    for name in names:
        if name not in COEFFICIENTS:
            raise ValueError(f"unknown coefficient {name!r}: expected one of "
                             f"{', '.join(COEFFICIENTS)}")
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
    grads = coefficient_gradients(solver, result, reference_area, reference_length, tuple(names))
    t3 = time.perf_counter()

    values = coefficients(result, reference_area, reference_length)
    s, a, b = _angles(v)
    per_degree = math.pi / 180.0
    dv_da = s * np.array([-math.sin(a) * math.cos(b), 0.0, math.cos(a) * math.cos(b)])
    dv_db = s * np.array([-math.cos(a) * math.sin(b), math.cos(b), -math.sin(a) * math.sin(b)])
    x = np.asarray(m.vertices, dtype=float)
    derivatives, points = {}, {}
    for name, g in grads.items():
        gv = np.asarray(g.vertices, dtype=float)
        dn, smooth = _normal_sensitivity(m, gv)
        where = np.flatnonzero(smooth) if smooth.any() else np.arange(len(dn))
        up, down = int(where[np.argmax(dn[where])]), int(where[np.argmin(dn[where])])
        dvel = np.asarray(g.velocity, dtype=float)
        derivatives[name] = {
            "alpha_deg": float(dvel @ dv_da) * per_degree,
            "beta_deg": float(dvel @ dv_db) * per_degree,
            "mach": g.mach,
            "rotation": _vec(g.rotation),
            "reference_point": _vec(g.reference_point),
            "shape": {
                "raise_most": {"vertex": up, "position": _vec(x[up]), "per_area": float(dn[up])},
                "lower_most": {"vertex": down, "position": _vec(x[down]),
                               "per_area": float(dn[down])},
            },
        }
        points[f"d{name}_dx"] = gv
        points[f"d{name}_dn"] = dn
    first = next(iter(grads.values()))
    st = solver.stats
    out = {
        "panels": st.panels,
        "trailing_edges": st.trailing_edges,
        "sheet_panels": st.sheet_panels,
        "backend": st.backend,
        "preconditioner": st.preconditioner,
        "build": build_info(),
        "coefficients": {n: (values[n] if n in ("CL", "CD", "CDi") else
                             values["CF" if n[1] == "F" else "CM"]["xyz".index(n[-1])])
                         for n in names},
        "derivatives": derivatives,
        "adjoint": {"iterations": first.iterations, "residual": first.residual,
                    "converged": first.converged},
        "seconds": {"read": t1 - t0, "solve": t2 - t1, "gradient": t3 - t2},
        "warnings": (_warnings(solver, lifting_expected=False) + _flow_warnings([result])
                     + _convergence_warnings([first], "adjoint solve")),
    }
    if output is not None:
        path = Path(output).expanduser()
        write_vtp(path, m, point_data=points)
        out["output"] = str(path)
    return out
