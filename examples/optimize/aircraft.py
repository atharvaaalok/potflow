"""A whole aircraft, trimmed, for the least induced drag: wing twist and tailplane setting.

The gallery's light transport (examples/gallery: a 12 m fuselage, a 13 m swept, tapered wing with
dihedral and washout, a conventional tail; 81,558 panels) cruises at CL 0.5 with its centre of
gravity 10% of the reference chord ahead of its neutral point: statically stable, so its tailplane
must push down to trim it, and the wing must lift the more. Its pitching moment about the centre
of gravity must be zero.

The design variables are the angle of attack, the wing's twist at four stations on each side of a
free-form deformation lattice (the root's, at the fuselage, fixed; left and right alike), and the
tailplane's setting: a nose-up rotation of each half outboard of the fuselage, blended into its
root. The optimizer (SLSQP) minimizes the induced drag (the Trefftz plane's) with CL = 0.5 and
Cm = 0 about the centre of gravity as constraints. First the given aircraft is trimmed (angle of
attack and tailplane alone), then everything is free.

Each design is one solve on the GPU (Metal or CUDA, or the CPU where there is none) and one
adjoint solve for the gradients of CL, CDi and Cm together (potflow.coefficient_gradients);
each design's solver is a step from the last's (Solver.moved).

    python aircraft.py              # writes output/aircraft/summary.json and result.npz
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import potflow
from potflow.ffd import FFD

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "aircraft"
AREA, CHORD = 2 * 6.5 * (2.0 + 0.8) / 2, 1.4  # reference area and chord (the gallery's)
CL_TARGET = 0.5
NEUTRAL_POINT = 5.533  # x of the neutral point, from CL and Cm at 2 and 6 degrees
CG = (NEUTRAL_POINT - 0.10 * CHORD, 0.0, 0.0)
DEG = math.pi / 180

# The wing (gallery geometry): root leading edge at (4.2, 0, -0.35), chord 2.0 at the root and
# 0.8 at the tips (y = 6.5), 15 degrees of sweep, 4 of dihedral. The fuselage's radius is 0.9.
WING_ROOT, WING_TIP = 0.92, 6.55
WING_STATIONS = 4  # Bernstein degree along each half: stations 1 to 4 free, the root's fixed
TAIL_ROOT, TAIL_TIP = 0.56, 2.25  # the tailplane outboard of the fuselage (whose radius there
TAIL_DEGREE = 3  # is at most 0.54): rotated by the setting, blended over the root's station


def wing_axis(y):
    """The wing's quarter-chord line (x, z) at span station y."""
    y = abs(y)
    chord = 2.0 - 1.2 * y / 6.5
    return 4.2 + y * math.tan(15 * DEG) + 0.25 * chord, -0.35 + y * math.tan(4 * DEG)


def tail_axis(y):
    y = abs(y)
    chord = 1.3 - 0.7 * y / 2.2
    return 10.1 + y * math.tan(25 * DEG) + 0.25 * chord, 0.0


def aircraft_mesh():
    """The gallery's aircraft (made with gmsh, cached)."""
    cache = OUT / "mesh.npz"
    if cache.exists():
        m = np.load(cache)
        return m["vertices"], m["faces"]
    sys.path.insert(0, str(HERE.parent / "gallery"))
    import geometries

    vertices, faces = geometries.aircraft()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, vertices=vertices, faces=faces)
    return vertices, faces


class Lattice:
    """A box's lattice and its rotation modes: per mode, the control points' displacements per
    radian of nose-up rotation of their spanwise station about the axis there."""

    def __init__(self, vertices, x, y, z, degree, axis, groups):
        self.ffd = FFD(vertices, lower=(x[0], y[0], z[0]), upper=(x[1], y[1], z[1]),
                       shape=(1, degree, 1))
        pts = self.ffd.control_points()
        self.modes = np.zeros((len(groups),) + self.ffd.control_shape)
        for k, stations in enumerate(groups):
            for j in stations:
                xa, za = axis(pts[0, j, 0, 1])
                self.modes[k, :, j, :, 2] = -(pts[:, j, :, 0] - xa)
                self.modes[k, :, j, :, 0] = pts[:, j, :, 2] - za

    def move(self, angles):
        return self.ffd(np.tensordot(angles, self.modes, axes=1)) - self.ffd.vertices

    def vjp(self, g):
        return np.tensordot(self.modes, self.ffd.vjp(g), axes=([1, 2, 3, 4], [0, 1, 2, 3]))


class Aircraft:
    """x = (alpha, twist at wing stations 1..4 from the root out, tailplane setting), degrees."""

    def __init__(self, backend: str = "auto"):
        self.v0, self.faces = aircraft_mesh()
        n = WING_STATIONS
        wing_x, wing_z, tail_x, tail_z = (4.3, 6.9), (-0.7, 0.5), (10.0, 11.8), (-0.1, 0.1)
        # Lattice stations count from the box's low y: the right half's root is station 0, the
        # left half's is station n. The tailplane's free stations all take the one setting.
        self.lattices = [
            (Lattice(self.v0, wing_x, (WING_ROOT, WING_TIP), wing_z, n, wing_axis,
                     [[j] for j in range(1, n + 1)]), slice(1, n + 1)),
            (Lattice(self.v0, wing_x, (-WING_TIP, -WING_ROOT), wing_z, n, wing_axis,
                     [[n - j] for j in range(1, n + 1)]), slice(1, n + 1)),
            (Lattice(self.v0, tail_x, (TAIL_ROOT, TAIL_TIP), tail_z, TAIL_DEGREE, tail_axis,
                     [list(range(1, TAIL_DEGREE + 1))]), slice(n + 1, n + 2)),
            (Lattice(self.v0, tail_x, (-TAIL_TIP, -TAIL_ROOT), tail_z, TAIL_DEGREE, tail_axis,
                     [list(range(TAIL_DEGREE))]), slice(n + 1, n + 2)),
        ]
        self.backend = backend
        self.solver = None
        self.evaluations = 0
        self.seconds = 0.0
        self._last = None

    def vertices(self, x):
        x = np.asarray(x, dtype=float)
        v = self.v0.copy()
        for lattice, part in self.lattices:
            v += lattice.move(x[part] * DEG)
        return v

    def evaluate(self, x) -> dict:
        x = np.asarray(x, dtype=float)
        if self._last is not None and np.array_equal(self._last[0], x):
            return self._last[1]
        t0 = time.perf_counter()
        self.evaluations += 1
        v = self.vertices(x)
        if self.solver is None:
            self.solver = potflow.Solver(potflow.Mesh(v, self.faces), backend=self.backend,
                                         wake_direction=(1.0, 0.0, 0.0))
        else:
            self.solver = self.solver.moved(v)
        a = x[0] * DEG
        result = self.solver.solve(velocity=(math.cos(a), 0.0, math.sin(a)), reference_point=CG)
        c = potflow.coefficients(result, AREA, CHORD)
        grads = potflow.coefficient_gradients(self.solver, result, AREA, CHORD,
                                              which=("CL", "CDi", "CMy"))
        out = {"CL": c["CL"], "CDi": c["CDi"], "CMy": c["CM"][1], "result": result,
               "iterations": result.iterations}
        dv_dalpha = np.array([-math.sin(a), 0.0, math.cos(a)]) * DEG
        for name, g in grads.items():
            gv = np.asarray(g.vertices)
            d = np.zeros(len(x))
            d[0] = np.dot(g.velocity, dv_dalpha)
            for lattice, part in self.lattices:
                d[part] += lattice.vjp(gv) * DEG
            out["d" + name] = d
        self.seconds += time.perf_counter() - t0
        self._last = (x.copy(), out)
        return out


def spanwise_lift(aircraft: Aircraft, r: dict, alpha_deg: float, bins: np.ndarray):
    """Lift per unit span over the dynamic pressure, cl c, of the wing (with the fuselage between
    its halves) and of the tailplane, in spanwise bins, from the faces' pressures."""
    v, f = aircraft.solver.mesh.vertices, aircraft.solver.mesh.faces
    v, f = np.asarray(v), np.asarray(f)
    tri = v[f]
    area = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    c = tri.mean(axis=1)
    a = alpha_deg * DEG
    lift = -np.asarray(r["result"].cp) * (area @ np.array([-math.sin(a), 0.0, math.cos(a)]))
    # The tailplane: faces behind the wing, near z = 0, that face up or down (the fuselage's and
    # the fin's there face sideways).
    normal = area / np.linalg.norm(area, axis=1)[:, None]
    tail = (c[:, 0] > 9.6) & (np.abs(c[:, 2]) < 0.12) & (np.abs(normal[:, 1]) < 0.7)
    out = {}
    for name, mask in (("wing", c[:, 0] < 9.0), ("tail", tail)):
        band = np.digitize(c[mask, 1], bins) - 1
        ok = (band >= 0) & (band < len(bins) - 1)
        out[name] = np.bincount(band[ok], lift[mask][ok], len(bins) - 1) / np.diff(bins)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plane = Aircraft()
    n = 2 + WING_STATIONS
    print(f"{len(plane.faces)} panels; centre of gravity at x = {CG[0]:.3f}")
    constraints = [
        {"type": "eq", "fun": lambda x: plane.evaluate(x)["CL"] - CL_TARGET,
         "jac": lambda x: plane.evaluate(x)["dCL"]},
        {"type": "eq", "fun": lambda x: plane.evaluate(x)["CMy"],
         "jac": lambda x: plane.evaluate(x)["dCMy"]},
    ]
    x0 = np.zeros(n)
    x0[0] = 3.5
    cases = {}
    stages = (("trimmed", [(-10, 10)] + [(0, 0)] * WING_STATIONS + [(-10, 10)]),
              ("optimized", [(-10, 10)] + [(-8, 8)] * WING_STATIONS + [(-10, 10)]))
    bins = np.linspace(-6.6, 6.6, 67)
    arrays = {"bins": bins, "faces": plane.faces}
    for name, bounds in stages:
        first, seconds = plane.evaluations, plane.seconds
        t0 = time.perf_counter()
        history, iterates = [], [np.copy(x0)]

        def objective(x):
            r = plane.evaluate(x)
            history.append([r["CDi"], r["CL"], r["CMy"]])
            return 100 * r["CDi"]

        result = minimize(objective, x0, jac=lambda x: 100 * plane.evaluate(x)["dCDi"],
                          bounds=bounds, constraints=constraints, method="SLSQP",
                          options={"ftol": 1e-6, "maxiter": 80},
                          callback=lambda xk: iterates.append(np.copy(xk)))
        x0 = result.x
        r = plane.evaluate(result.x)
        loads = spanwise_lift(plane, r, result.x[0], bins)
        arrays[f"wing_{name}"], arrays[f"tail_{name}"] = loads["wing"], loads["tail"]
        arrays[f"cp_{name}"] = np.asarray(r["result"].cp)
        arrays[f"vertices_{name}"] = plane.vertices(result.x)
        arrays[f"iterates_{name}"] = np.array(iterates)
        cases[name] = {"x": list(result.x), "CL": r["CL"], "CDi": r["CDi"], "CMy": r["CMy"],
                       "e": r["CL"] ** 2 / (math.pi * 13.0**2 / AREA * r["CDi"]),
                       "iterations": int(result.nit), "solves": plane.evaluations - first,
                       "seconds": time.perf_counter() - t0,
                       "solver_seconds": plane.seconds - seconds,
                       "message": str(result.message), "history": history}
        print(f"{name}: alpha {result.x[0]:.3f} deg, wing twist {np.round(result.x[1:-1], 2)} "
              f"deg (root to tip, added to the washout), tailplane {result.x[-1]:+.3f} deg; "
              f"CL {r['CL']:.4f}, Cm {r['CMy']:+.1e}, CDi {r['CDi']:.6f}; {result.nit} "
              f"iterations, {plane.evaluations - first} solves with gradients, "
              f"{time.perf_counter() - t0:.1f} s ({result.message})")
    saving = 1 - cases["optimized"]["CDi"] / cases["trimmed"]["CDi"]
    print(f"induced drag {saving:.1%} below the trimmed aircraft's")
    summary = {"panels": int(len(plane.faces)), "CL": CL_TARGET, "cg": CG,
               "neutral_point": NEUTRAL_POINT, "reference": {"area": AREA, "chord": CHORD},
               "cases": cases, "saving": saving}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(OUT / "result.npz", **arrays)


if __name__ == "__main__":
    main()
