"""The design problem the optimizers share: a rectangular wing of aspect ratio 8 at CL 0.4,
twisted by a free-form deformation lattice to cut its induced drag.

The twist is a rotation of each spanwise section about its quarter chord, nose up, Bernstein-blended
along the span from M + 1 control stations, symmetric, with the root's station fixed (the angle of
attack sets the wing's overall incidence). The design vector is x = (alpha, theta_0, ...,
theta_{M/2 - 1}) in degrees, theta_0 at the tips.
"""

from __future__ import annotations

import math

import numpy as np

import potflow
from potflow.ffd import FFD

CHORD, SPAN = 1.0, 8.0
AREA = CHORD * SPAN
CL_TARGET = 0.4
X_AXIS = 0.25  # twist axis: the quarter chord
M = 6  # Bernstein degree along the span: M + 1 control stations
DEG = math.pi / 180


def wing_mesh() -> potflow.Mesh:
    return potflow.shapes.naca_wing("0012", CHORD, SPAN, 24, 32)


class Design:
    def __init__(self, mesh: potflow.Mesh, backend: str = "cpu"):
        self.mesh = mesh
        self.faces = np.asarray(mesh.faces)
        self.backend = backend
        self.ffd = FFD(mesh.vertices, lower=(-0.05, -SPAN / 2 - 0.05, -0.1),
                       upper=(CHORD + 0.05, SPAN / 2 + 0.05, 0.1), shape=(1, M, 1))
        # basis[k]: the control points' displacements per radian of twist at stations k and M - k
        # (dz = -theta (x - x_axis), dx = theta z: a small rotation about the axis).
        pts = self.ffd.control_points()
        basis = np.zeros((M // 2,) + self.ffd.control_shape)
        for k in range(M // 2):
            for j in (k, M - k):
                basis[k, :, j, :, 2] = -(pts[:, j, :, 0] - X_AXIS)
                basis[k, :, j, :, 0] = pts[:, j, :, 2]
        self.basis = basis
        self.evaluations = 0
        self._last = None

    def vertices(self, x) -> np.ndarray:
        return self.ffd(np.tensordot(np.asarray(x[1:]) * DEG, self.basis, axes=1))

    def evaluate(self, x) -> dict:
        """CL and CDi at design x, with their gradients with respect to x (one solve and one
        adjoint solve for both)."""
        x = np.asarray(x, dtype=float)
        if self._last is not None and np.array_equal(self._last[0], x):
            return self._last[1]
        self.evaluations += 1
        if self._last is None:
            mesh = potflow.Mesh(self.vertices(x), self.faces)
            solver = potflow.Solver(mesh, backend=self.backend)
        else:  # a design step: the adjoint solves start from the last design's solutions
            solver = self._last[1]["solver"].moved(self.vertices(x))
        a = x[0] * DEG
        result = solver.solve(velocity=(math.cos(a), 0.0, math.sin(a)))
        c = potflow.coefficients(result, AREA)
        grads = potflow.coefficient_gradients(solver, result, AREA, which=("CL", "CDi"))
        dv_dalpha = np.array([-math.sin(a), 0.0, math.cos(a)]) * DEG
        out = {"CL": c["CL"], "CDi": c["CDi"], "solver": solver, "result": result}
        for name, g in grads.items():
            control = self.ffd.vjp(g.vertices)
            d_theta = np.tensordot(self.basis, control, axes=([1, 2, 3, 4], [0, 1, 2, 3])) * DEG
            out["d" + name] = np.concatenate([[np.dot(g.velocity, dv_dalpha)], d_theta])
        self._last = (x.copy(), out)
        return out


def span_efficiency(cl: float, cdi: float) -> float:
    return cl * cl / (math.pi * SPAN * SPAN / AREA * cdi)


def loading(solver, result, alpha_deg: float):
    """The sectional lift per unit span over the dynamic pressure (cl times chord) at the mesh's
    spanwise stations, from the faces' pressures; and the elliptic loading of the same lift."""
    mesh = solver.mesh
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    area = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) / 2
    y = v[f].mean(axis=1)[:, 1]
    a = alpha_deg * DEG
    lift = -np.asarray(result.cp) * (area @ np.array([-math.sin(a), 0.0, math.cos(a)]))
    edges = np.unique(np.round(v[:, 1], 9))
    band = np.clip(np.searchsorted(edges, y) - 1, 0, len(edges) - 2)
    per_span = np.bincount(band, lift, len(edges) - 1) / np.diff(edges)
    centres = (edges[:-1] + edges[1:]) / 2
    total = lift.sum()
    elliptic = 4 * total / (math.pi * SPAN) * np.sqrt(np.clip(1 - (2 * centres / SPAN) ** 2, 0, 1))
    return centres, per_span, elliptic
