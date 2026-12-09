"""Runs the gallery's cases: meshes each body, solves for the flow, and writes the results.

    python run.py              # every case
    python run.py aircraft     # some of them

Writes, under output/<case>/: mesh.stl, surface.vtp (per panel: cp, velocity, potential; opens
in ParaView), flow.vti (velocity, speed, cp and an inside-the-body flag on a grid around the body)
and summary.json. The freestream speed is 1, so speed is relative to it and cp = 1 - speed^2. The buildings also
get ground.vti, the wind 2 m above the ground.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyvista as pv

import potflow
import geometries as geo

OUT = Path(__file__).resolve().parent / "output"


def _wind(alpha_deg: float = 0.0, yaw_deg: float = 0.0):
    """Unit freestream: alpha tilts it toward +z, yaw toward +y."""
    a, b = math.radians(alpha_deg), math.radians(yaw_deg)
    return (math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a))


def _sphere():
    m = potflow.shapes.sphere(1.0, 5)
    return np.array(m.vertices), np.array(m.faces)


# grid: ((x0, x1), (y0, y1), (z0, z1), spacing) of the flow field written to flow.vti.
CASES = {
    "sphere": dict(
        title="Sphere", build=_sphere, wind=_wind(), wakes=False, ground=False,
        grid=((-3.0, 3.5), (-2.2, 2.2), (-2.2, 2.2), 0.035)),
    "aircraft": dict(
        title="Light transport aircraft, 4 degrees angle of attack", build=geo.aircraft,
        wind=_wind(4.0), wakes=True, ground=False,
        # Wakes along the body axis: straight along the freestream, the wing's would run into
        # the tailplane (in flight, downwash carries them below it).
        wake_direction=(1.0, 0.0, 0.0),
        grid=((-2.0, 22.0), (-8.5, 8.5), (-3.0, 4.0), 0.08),
        reference_area=2 * 6.5 * (2.0 + 0.8) / 2, reference_length=1.4),
    "quadcopter": dict(
        title="Quadcopter in forward flight, pitched 10 degrees nose down", build=geo.quadcopter,
        wind=_wind(10.0), wakes=False, ground=False,
        grid=((-0.40, 0.55), (-0.36, 0.36), (-0.16, 0.18), 0.004)),
    "ahmed": dict(
        title="Ahmed body (25-degree slant) on the ground", build=geo.ahmed, wind=_wind(),
        wakes=False, ground=True, grid=((-0.45, 2.2), (-0.45, 0.45), (0.0, 0.65), 0.008)),
    "buildings": dict(
        title="City block, wind 20 degrees off the x axis", build=geo.buildings,
        wind=_wind(0.0, 20.0), wakes=False, ground=True,
        grid=((-230.0, 280.0), (-170.0, 200.0), (0.0, 240.0), 3.0)),
    "box": dict(
        title="1 m cube on the floor", build=geo.box, wind=_wind(), wakes=False, ground=True,
        grid=((-2.0, 4.0), (-2.0, 2.0), (0.0, 2.2), 0.03)),
    "table": dict(
        title="Table on the floor", build=geo.table, wind=_wind(), wakes=False, ground=True,
        grid=((-1.6, 2.8), (-1.1, 1.1), (0.0, 1.5), 0.016)),
}


# Grid points are shifted by this fraction of a cell in x and z so that they do not land on the
# faces of boxes (on a panel's edge the velocity is singular); in y they keep a plane at y = 0.
_SHIFT = 0.3183


def _grid(bounds) -> pv.ImageData:
    (x0, x1), (y0, y1), (z0, z1), h = bounds
    y0 = np.floor(y0 / h) * h
    dims = [int((b - a) / h) + 1 for a, b in ((x0, x1), (y0, y1), (z0, z1))]
    return pv.ImageData(dimensions=dims, spacing=(h, h, h),
                        origin=(x0 + _SHIFT * h, y0, z0 + _SHIFT * h))


def _inside(grid: pv.ImageData, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Grid points inside the closed surface: an odd number of its crossings lie before them
    along their grid line in x."""
    (nx, ny, nz), (x0, y0, z0), h = grid.dimensions, grid.origin, grid.spacing[0]
    t = vertices[faces]
    # Lines through (y0 + j h, z0 + k h), nudged off the panels' vertices and edges.
    dy, dz = 1.234567e-7 * h, 7.654321e-8 * h
    lo = np.ceil((t[:, :, 1:].min(1) - (y0 + dy, z0 + dz)) / h).astype(np.int64)
    hi = np.floor((t[:, :, 1:].max(1) - (y0 + dy, z0 + dz)) / h).astype(np.int64)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, (ny - 1, nz - 1))
    span = np.maximum(hi - lo + 1, 0)
    count = span[:, 0] * span[:, 1]
    tri = np.repeat(np.arange(len(t)), count)
    local = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    j = lo[tri, 0] + local // span[tri, 1]
    k = lo[tri, 1] + local % span[tri, 1]
    p = np.c_[y0 + dy + j * h, z0 + dz + k * h]
    a, b, c = t[tri, 0], t[tri, 1], t[tri, 2]

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    wa = cross(b[:, 1:] - p, c[:, 1:] - p)
    wb = cross(c[:, 1:] - p, a[:, 1:] - p)
    wc = cross(a[:, 1:] - p, b[:, 1:] - p)
    hit = ((wa >= 0) & (wb >= 0) & (wc >= 0)) | ((wa <= 0) & (wb <= 0) & (wc <= 0))
    hit &= (wa + wb + wc) != 0
    x = (wa * a[:, 0] + wb * b[:, 0] + wc * c[:, 0])[hit] / (wa + wb + wc)[hit]
    line = (j + ny * k)[hit]
    width = (nx + 2) * h  # crossings keyed by line, then by position along it
    keys = np.sort(line * width + np.clip(x - x0, -h, (nx + 1) * h) + h)
    i = np.arange(nx * ny * nz)
    point_line, point_x = i // nx, (i % nx) * h + h
    before = (np.searchsorted(keys, point_line * width + point_x)
              - np.searchsorted(keys, point_line * width))
    return (before % 2) == 1


def _sample(solver, result, grid: pv.ImageData) -> pv.ImageData:
    """Velocity, speed and pressure coefficient at the grid's points (zero velocity inside bodies,
    where the field is not the flow's)."""
    mesh = solver.mesh
    inside = _inside(grid, np.asarray(mesh.vertices), np.asarray(mesh.faces))
    v = np.zeros((grid.n_points, 3))
    v[~inside] = np.asarray(solver.velocity_at(np.asarray(grid.points)[~inside], result))
    speed = np.linalg.norm(v, axis=1)
    grid.point_data["velocity"] = v.astype(np.float32)
    grid.point_data["speed"] = speed.astype(np.float32)
    grid.point_data["cp"] = np.where(inside, np.nan, 1 - speed**2).astype(np.float32)
    grid.point_data["inside"] = inside.astype(np.uint8)
    return grid


def run(name: str) -> dict:
    case = CASES[name]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    vertices, faces = case["build"]()
    t1 = time.perf_counter()
    geo.write_stl(out / "mesh.stl", vertices, faces)

    solver = potflow.Solver(potflow.Mesh(vertices, faces), wakes=case["wakes"],
                            wake_direction=case.get("wake_direction"))
    result = solver.solve(velocity=case["wind"])
    t2 = time.perf_counter()
    potflow.write_vtp(out / "surface.vtp", solver.mesh,
                      cell_data={"cp": result.cp, "velocity": result.velocity,
                                 "potential": result.potential})

    flow = _sample(solver, result, _grid(case["grid"]))
    flow.save(out / "flow.vti")
    if name == "buildings":  # pedestrian level: 2 m above the ground, every metre
        (x0, x1), (y0, y1), _, _ = case["grid"]
        ground = pv.ImageData(dimensions=(int(x1 - x0) + 1, int(y1 - y0) + 1, 1),
                              spacing=(1.0, 1.0, 1.0), origin=(x0 + _SHIFT, y0 + _SHIFT, 2.0))
        _sample(solver, result, ground).save(out / "ground.vti")
    t3 = time.perf_counter()

    stats = solver.stats
    cp = np.asarray(result.cp)
    summary = {
        "case": name, "title": case["title"], "panels": int(stats.panels),
        "wake_strips": int(stats.wake_strips), "backend": stats.backend,
        "iterations": int(result.iterations), "wind": list(case["wind"]),
        "ground": case["ground"], "cp_min": float(cp.min()), "cp_max": float(cp.max()),
        "seconds": {"mesh": t1 - t0, "solve": t2 - t1, "flow_field": t3 - t2},
        "flow_points": int(flow.n_points),
        "force": list(result.force), "dynamic_pressure": result.dynamic_pressure,
    }
    if "reference_area" in case:
        a = math.radians(4.0)
        f, q, s = np.asarray(result.force), result.dynamic_pressure, case["reference_area"]
        summary["CL"] = float((-f[0] * math.sin(a) + f[2] * math.cos(a)) / (q * s))
        summary["reference_area"] = s
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{name:11s} {summary['panels']:7d} panels  {summary['iterations']:3d} it  "
          f"mesh {t1 - t0:5.1f} s  solve {t2 - t1:5.2f} s  flow {flow.n_points:8d} points "
          f"{t3 - t2:5.1f} s  ({stats.backend})", flush=True)
    return summary


if __name__ == "__main__":
    for name in sys.argv[1:] or list(CASES):
        run(name)
