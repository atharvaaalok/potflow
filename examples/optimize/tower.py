"""A tower shaped for calmer streets: the least wind at pedestrian height over a year's winds.

A 90 m tower of 30 m x 30 m plan stands on open ground. Wind speeds up around a building's sides
and corners, and comfort criteria count the hours that the wind at 1.5 to 2 m above the street
blows above a threshold. Here the objective is the year's mean of the fourth power of the wind
speed (over the free wind's) at 72 points 2 m above the ground on a ring of radius 30 m about
the tower's axis, which weighs the windiest places most. The site's winds come from 8 directions
with the frequencies of a wind rose; a second run takes them as equally likely.

The design is the tower's plan: a free-form deformation lattice of 5 x 5 control points in plan,
moving in x and y the same way at every height (the tower stays a prism), 50 variables. Its floor
area is held, and each control point moves at most 4.5 m, which keeps the tower inside the ring.

Each design is one Solver (the ground a symmetry plane); solve_all solves the 8 winds in at most
six solves, velocity_at gives the wind at the points, and gradient_all gives the 8 objectives'
gradients from one adjoint solve, in lockstep, whose cotangents are the points' velocities'
weights (Cotangents.field). Potential flow has no separation: it gives the speed-up of the flow
around the tower, not the wake behind it or the downwash down its windward face.

    python tower.py                 # writes output/tower/summary.json and result.npz
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import potflow
from potflow.ffd import FFD

HALF, HEIGHT = 15.0, 90.0  # the tower's plan half-width and its height, in metres
SIDE, LEVELS = 20, 36  # panels along each side of the plan and up the walls
RING, POINTS, Z = 30.0, 72, 2.0  # the pedestrians' ring: radius, points, height
DEGREE = 4  # the lattice's Bernstein degree in x and in y
MOVE = 4.5  # the control points' largest move, in metres
OUT = Path(__file__).resolve().parent / "output" / "tower"

# The wind rose: frequencies of the wind from N, NE, E, SE, S, SW, W and NW (prevailing from the
# west and south-west), and the equally likely winds of the second run.
FROM = np.arange(8) * 45.0
ROSES = {"prevailing": np.array([0.06, 0.04, 0.06, 0.08, 0.12, 0.24, 0.28, 0.12]),
         "uniform": np.full(8, 1 / 8)}


def tower_mesh(half=HALF, height=HEIGHT, side=SIDE, levels=LEVELS):
    """A square prism standing on z = 0: four walls and a roof, no floor (the ground's symmetry
    plane closes it). Panels are smaller toward the corners, the ground and the roof's edge."""
    s = -half * np.cos(np.pi * np.arange(side + 1) / side)
    z = height * 0.5 * (1 - np.cos(np.pi * np.arange(levels + 1) / levels))
    points, quads = [], []

    def grid(p):  # p: (a, b, 3) vertices of a quad grid
        base = sum(len(q) for q in points)
        points.append(p.reshape(-1, 3))
        a, b = p.shape[:2]
        k = base + np.arange(a * b).reshape(a, b)
        quads.append(np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4))

    ss, zz = np.meshgrid(s, z, indexing="ij")
    for x, y in ((ss, -half + 0 * ss), (half + 0 * ss, ss), (-ss, half + 0 * ss),
                 (-half + 0 * ss, -ss)):
        grid(np.stack([x, y, zz], -1))
    sx, sy = np.meshgrid(s, s, indexing="ij")
    grid(np.stack([sx, sy, np.full_like(sx, height)], -1))
    v = np.concatenate(points)
    q = np.concatenate(quads)
    v, inverse = np.unique(np.round(v, 9), axis=0, return_inverse=True)
    q = inverse.reshape(-1)[q]
    f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    # Outward: away from a point on the axis (the prism is convex).
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = (v[f].mean(axis=1) - np.array([0.0, 0.0, height / 2]))
    flip = np.einsum("ij,ij->i", n, out) < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    return v, f.astype(np.int64)


def volume(v, f):
    """The volume under the walls and roof down to z = 0 (the floor adds nothing: its tetrahedra
    with the origin are flat), and its gradient with respect to the vertices."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
    g = np.zeros_like(v)
    np.add.at(g, f[:, 0], np.cross(b, c) / 6)
    np.add.at(g, f[:, 1], np.cross(c, a) / 6)
    np.add.at(g, f[:, 2], np.cross(a, b) / 6)
    return vol, g


def winds():
    """The free wind from each direction of the rose, of unit speed (x east, y north)."""
    t = np.radians(FROM)
    return np.stack([-np.sin(t), -np.cos(t), 0 * t], -1)


class Tower:
    def __init__(self, backend: str = "auto"):
        self.v0, self.faces = tower_mesh()
        self.ffd = FFD(self.v0, lower=(-HALF - 0.5, -HALF - 0.5, -1.0),
                       upper=(HALF + 0.5, HALF + 0.5, HEIGHT + 1.0), shape=(DEGREE, DEGREE, 1))
        t = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)
        self.points = np.stack([RING * np.cos(t), RING * np.sin(t), np.full_like(t, Z)], -1)
        self.options = dict(backend=backend, wakes=False,
                            symmetry_planes=[potflow.Plane((0, 0, 0), (0, 0, 1))])
        self.conditions = [potflow.Conditions(velocity=tuple(u)) for u in winds()]
        self.volume0 = volume(self.v0, self.faces)[0]
        self.solver = None
        self.evaluations = 0
        self._last = None

    def vertices(self, x):
        d = np.zeros(self.ffd.control_shape)
        d[:, :, :, :2] = np.asarray(x).reshape(DEGREE + 1, DEGREE + 1, 1, 2)
        return self.ffd(d)

    def speeds(self, v, points):
        """The wind speed at points (k, 3) for each direction (8, k): no gradients."""
        solver = self._solver(v)
        return np.stack([np.linalg.norm(solver.velocity_at(points, r), axis=1)
                         for r in solver.solve_all(self.conditions)])

    def _solver(self, v):
        if self.solver is None:
            self.solver = potflow.Solver(potflow.Mesh(v, self.faces), **self.options)
        else:
            self.solver = self.solver.moved(v)
        return self.solver

    def evaluate(self, x, rose) -> dict:
        """The objective for wind rose `rose` and the floor area's change, with gradients."""
        key = (tuple(np.asarray(x, dtype=float)), tuple(rose))
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        self.evaluations += 1
        v = self.vertices(x)
        solver = self._solver(v)
        results = solver.solve_all(self.conditions)
        value, cotangents, per_point = 0.0, [], np.zeros(POINTS)
        for w, r in zip(rose, results):
            u = solver.velocity_at(self.points, r)
            s2 = np.einsum("ij,ij->i", u, u)
            value += w * np.mean(s2 * s2)
            per_point += w * s2 * s2
            # d/du of w mean(|u|^4): w 4 |u|^2 u / k
            cotangents.append(potflow.Cotangents(points=self.points,
                                                 field=w * 4 * s2[:, None] * u / POINTS))
        grads = solver.gradient_all(results, cotangents)
        g = sum(np.asarray(gr.vertices) for gr in grads)
        vol, g_vol = volume(v, self.faces)
        out = {"J": value, "dJ": self._to_x(g), "area": vol / self.volume0 - 1,
               "darea": self._to_x(g_vol) / self.volume0, "per_point": per_point,
               "adjoint_iterations": grads[0].iterations}
        self._last = (key, out)
        return out

    def _to_x(self, g):
        return self.ffd.vjp(g)[:, :, :, :2].sum(axis=2).reshape(-1)


def circle_like(v, half=HALF):
    """The square prism's vertices moved radially in plan onto the circle of the same area."""
    r = half * 2 / math.sqrt(math.pi)
    p = v[:, :2]
    inf = np.max(np.abs(p), axis=1)
    two = np.linalg.norm(p, axis=1)
    scale = np.where(two > 0, r * inf / (half * np.where(two > 0, two, 1)), 0.0)
    out = v.copy()
    out[:, :2] = p * scale[:, None]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tower = Tower()
    n = 2 * (DEGREE + 1) ** 2
    summary = {"panels": int(len(tower.faces)), "variables": n, "points": POINTS,
               "directions": len(FROM), "rose": {k: list(r) for k, r in ROSES.items()}}
    arrays = {"faces": tower.faces, "square": tower.v0, "points": tower.points,
              "circle": circle_like(tower.v0)}
    # The wind at 2 m on a plan grid, for pictures.
    g = np.linspace(-45, 45, 181)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    grid = np.stack([gx, gy, np.full_like(gx, Z)], -1).reshape(-1, 3)
    for name, rose in ROSES.items():
        start = tower.evaluate(np.zeros(n), rose)
        circle = Tower()  # the circle of the same area, for comparison
        circle.v0 = arrays["circle"]
        circle.ffd = FFD(circle.v0, lower=tower.ffd.lower, upper=tower.ffd.upper,
                         shape=(DEGREE, DEGREE, 1))
        round_ = circle.evaluate(np.zeros(n), rose)
        first = tower.evaluations
        t0 = time.perf_counter()
        history, iterates = [], [np.zeros(n)]

        def fun(x):
            r = tower.evaluate(x, rose)
            history.append(r["J"])
            return r["J"] / start["J"]

        result = minimize(
            fun, np.zeros(n), jac=lambda x: tower.evaluate(x, rose)["dJ"] / start["J"],
            bounds=[(-MOVE, MOVE)] * n, method="SLSQP",
            constraints=[{"type": "eq", "fun": lambda x: tower.evaluate(x, rose)["area"],
                          "jac": lambda x: tower.evaluate(x, rose)["darea"]}],
            options={"ftol": 1e-7, "maxiter": 200},
            callback=lambda xk: iterates.append(np.copy(xk)))
        seconds = time.perf_counter() - t0
        best = tower.evaluate(result.x, rose)
        v = tower.vertices(result.x)
        arrays[f"vertices_{name}"] = v
        arrays[f"x_{name}"] = result.x
        arrays[f"iterates_{name}"] = np.array(iterates)
        inside = np.max(np.abs(grid[:, :2]), axis=1) > HALF + MOVE + 0.5
        for label, verts in (("square", tower.v0), ("circle", arrays["circle"]),
                             (f"best_{name}", v)):
            speeds = np.full((len(FROM), len(grid)), np.nan)
            speeds[:, inside] = Tower().speeds(verts, grid[inside])
            arrays[f"grid_{label}_{name}"] = speeds.reshape(len(FROM), *gx.shape)
        arrays[f"per_point_{name}"] = np.stack([start["per_point"], round_["per_point"],
                                               best["per_point"]])
        summary[name] = {
            "J_square": start["J"], "J_circle": round_["J"], "J_best": best["J"],
            "ratio_best": best["J"] / start["J"], "ratio_circle": round_["J"] / start["J"],
            "area_change": best["area"], "iterations": int(result.nit),
            "solves": tower.evaluations - first, "seconds": seconds,
            "message": str(result.message), "history": history,
            "max_speed_square": float(np.max(start["per_point"]) ** 0.25),
            "max_speed_best": float(np.max(best["per_point"]) ** 0.25)}
        print(f"{name} rose: J {start['J']:.4f} (square) -> {best['J']:.4f} "
              f"({best['J'] / start['J'] - 1:+.1%}); the circle of the same area: "
              f"{round_['J']:.4f} ({round_['J'] / start['J'] - 1:+.1%}); area off by "
              f"{best['area']:+.1e}; {result.nit} iterations, {tower.evaluations - first} designs "
              f"(8 winds each), {seconds:.1f} s ({result.message})")
    summary["grid"] = {"x": [float(g[0]), float(g[-1]), len(g)], "z": Z}
    arrays["grid_axis"] = g
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(OUT / "result.npz", **arrays)


if __name__ == "__main__":
    main()
