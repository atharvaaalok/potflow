"""potflow: fast 3D potential-flow solver.

Surface pressure, velocity and forces on anything you can mesh, from wings and drones to cars,
buildings and furniture::

    import potflow

    mesh = potflow.read_mesh("wing.stl")
    solver = potflow.Solver(mesh)
    result = solver.solve(velocity=(30.0, 0.0, 2.0))
    print(result.force, result.cp.min())
    potflow.write_vtp("wing.vtp", solver.mesh, cell_data={"cp": result.cp})

Units are those of the mesh and the velocity; forces use `density` (default 1.225, air in kg/m^3).
"""

from __future__ import annotations

import numpy as np

from ._core import (
    Conditions,
    Cotangents,
    Gradient,
    Mesh,
    Plane,
    RepairReport,
    Result,
    Solver,
    Stats,
    __version__,
    build_info,
    read_mesh,
    shapes,
    write_vtp,
)
from . import ffd

__all__ = [
    "Conditions",
    "Cotangents",
    "Gradient",
    "Mesh",
    "Plane",
    "RepairReport",
    "Result",
    "Solver",
    "Stats",
    "__version__",
    "build_info",
    "coefficient_gradients",
    "coefficients",
    "ffd",
    "read_mesh",
    "shapes",
    "write_vtp",
]


def coefficients(result: Result, reference_area: float, reference_length: float = 1.0) -> dict:
    """Force and moment coefficients of a result.

    CF = F / (q S) and CM = M / (q S L) in the mesh axes, with q the dynamic pressure, S the
    reference area and L the reference length. Also lift and drag (CL, CD) with drag along the
    freestream and lift perpendicular to it in the plane of the freestream and the mesh's z axis,
    and the induced drag from the wakes' far field, CDi (the Trefftz plane's: on lifting bodies a
    better measure of drag than CD, whose pressure integral converges slowly with the mesh).
    """
    q = result.dynamic_pressure
    if q <= 0:
        raise ValueError("coefficients need a non-zero freestream velocity")
    qs = q * reference_area
    fx, fy, fz = (f / qs for f in result.force)
    mx, my, mz = (m / (qs * reference_length) for m in result.moment)
    vx, vy, vz = result.conditions.velocity
    speed = (vx * vx + vy * vy + vz * vz) ** 0.5
    d = (vx / speed, vy / speed, vz / speed)
    cd = fx * d[0] + fy * d[1] + fz * d[2]
    # Lift: the force normal to the freestream, along z with the freestream part removed.
    lx, ly, lz = -d[2] * d[0], -d[2] * d[1], 1.0 - d[2] * d[2]
    ln = (lx * lx + ly * ly + lz * lz) ** 0.5
    cl = (fx * lx + fy * ly + fz * lz) / ln if ln > 1e-12 else 0.0
    return {"CF": (fx, fy, fz), "CM": (mx, my, mz), "CL": cl, "CD": cd,
            "CDi": result.induced_drag / qs}


def _axes(velocity):
    """The drag axis d (along the freestream) and the lift axis l (z with its part along d removed,
    normalized), and their derivatives' transposes applied to a vector: x -> (dd/dV)^T x and
    x -> (dl/dV)^T x."""
    v = np.asarray(velocity, dtype=float)
    speed = float(np.linalg.norm(v))
    d = v / speed
    z = np.array([0.0, 0.0, 1.0])
    raw = z - d[2] * d
    size = float(np.linalg.norm(raw))
    lift = raw / size if size > 1e-12 else np.zeros(3)

    def drag_t(x):  # d d / d V = (I - d d^T) / |V|, symmetric
        return (x - d * (d @ x)) / speed

    def lift_t(x):
        if size <= 1e-12:
            return np.zeros(3)
        # dl/draw = (I - l l^T) / |raw|, draw/dd = -(d.z) I - d z^T
        y = (x - lift * (lift @ x)) / size
        return drag_t(-d[2] * y - z * (d @ y))

    return d, lift, drag_t, lift_t


def coefficient_gradients(
    solver: Solver,
    result: Result,
    reference_area: float,
    reference_length: float = 1.0,
    which: tuple[str, ...] = ("CL", "CD"),
) -> dict[str, Gradient]:
    """Gradients of a result's force and moment coefficients (see coefficients): for each name in
    `which` (CL, CD, CDi, CFx, CFy, CFz, CMx, CMy, CMz), its derivatives with respect to the
    vertices of the mesh given to the solver and to the conditions, the lift and drag axes'
    turning with the freestream included. All of them share one adjoint solve; each costs a shape
    pass more.
    """
    q = result.dynamic_pressure
    if q <= 0:
        raise ValueError("coefficients need a non-zero freestream velocity")
    qs = q * reference_area
    qsl = qs * reference_length
    force = np.asarray(result.force) / qs
    moment = np.asarray(result.moment) / qsl
    d, lift, drag_t, lift_t = _axes(result.conditions.velocity)
    unit = np.eye(3)
    plans = {}  # name: (force weight, moment weight, induced drag weight, coefficient, d/dV)
    zero = np.zeros(3)
    for name in which:
        if name == "CL":
            plans[name] = (lift / qs, zero, 0.0, force @ lift, lift_t(force))
        elif name == "CD":
            plans[name] = (d / qs, zero, 0.0, force @ d, drag_t(force))
        elif name == "CDi":
            plans[name] = (zero, zero, 1 / qs, result.induced_drag / qs, zero)
        elif name in ("CFx", "CFy", "CFz"):
            i = "xyz".index(name[-1])
            plans[name] = (unit[i] / qs, zero, 0.0, force[i], zero)
        elif name in ("CMx", "CMy", "CMz"):
            i = "xyz".index(name[-1])
            plans[name] = (zero, unit[i] / qsl, 0.0, moment[i], zero)
        else:
            raise ValueError(f"unknown coefficient {name!r}: CL, CD, CDi, CF[xyz] or CM[xyz]")
    cotangents = [
        Cotangents(force=tuple(f), moment=tuple(m), induced_drag=di, dynamic_pressure=-c / q)
        for f, m, di, c, _ in plans.values()
    ]
    grads = solver.gradient_all([result] * len(plans), cotangents)
    out = {}
    for (name, (_, _, _, _, explicit)), g in zip(plans.items(), grads):
        g.velocity = tuple(np.asarray(g.velocity) + explicit)
        out[name] = g
    return out
