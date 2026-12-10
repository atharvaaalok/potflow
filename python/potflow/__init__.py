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
    read_mesh,
    shapes,
    write_vtp,
)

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
    "coefficients",
    "read_mesh",
    "shapes",
    "write_vtp",
]


def coefficients(result: Result, reference_area: float, reference_length: float = 1.0) -> dict:
    """Force and moment coefficients of a result.

    CF = F / (q S) and CM = M / (q S L) in the mesh axes, with q the dynamic pressure, S the
    reference area and L the reference length. Also lift and drag (CL, CD) with drag along the
    freestream and lift perpendicular to it in the plane of the freestream and the mesh's z axis.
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
    return {"CF": (fx, fy, fz), "CM": (mx, my, mz), "CL": cl, "CD": cd}
