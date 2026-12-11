"""Least induced drag at a given lift and root bending moment: span for loading, with PyTorch.

An elliptically loaded wing has the least induced drag for its lift and span. A longer wing
carrying the same lift could do better, but its root bending moment, and so its structure's
weight, would grow. R. T. Jones (NACA TN 2249, 1950) asked what loading gives the least induced
drag for a given lift and a given root bending moment: one that carries less lift near the tips,
on a longer span. Lifting-line theory puts the drag 12% below the elliptic wing's at 10% more
span and 15% below at 20%, with little more to gain beyond.

Here an optimizer finds those loadings with the panel method. A rectangular wing (NACA 0012,
aspect ratio 8, 6,236 panels) is first twisted for the least induced drag at CL 0.4: nearly
elliptic loading, whose root bending moment becomes the limit. Then the wing is stretched to 1.1,
1.2 and 1.3 times its span (the chord is kept: a stretch of the lattice), and at each span the
angle of attack and the twist are optimized again, for the least induced drag at the same lift
and a root bending moment no larger.

The root bending moment is not one of the solver's outputs: it is written in PyTorch from the
faces' pressures and positions (each face's lift times its distance from the root), and autograd
takes its gradient through the solve (potflow.torch.Flow) and the lattice.

    python bending_moment.py        # writes output/bending/summary.json and result.npz
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

import potflow
from potflow.ffd import FFD
from potflow.torch import Flow

torch.set_default_dtype(torch.float64)

CHORD, SPAN = 1.0, 8.0
CHORDWISE, SPANWISE = 24, 64
CL_TARGET = 0.4
M = 10  # Bernstein degree along the span: M + 1 twist stations, symmetric, the root's fixed
X_AXIS = 0.25  # twist about the quarter chord
SPANS = (1.0, 1.1, 1.2, 1.3)
DEG = math.pi / 180
OUT = Path(__file__).resolve().parent / "output" / "bending"


def lifting_line(beta: float, terms: int = 60) -> tuple[float, np.ndarray, np.ndarray]:
    """Lifting-line theory's least induced drag at a given lift and root bending moment (that of
    the elliptic wing of span 1), for span beta: the drag over the elliptic wing's, and the
    loading (circulation over the root's) at stations eta = 2y/b. A Fourier series of odd terms,
    sum A_n sin(n theta): the drag goes as b^2 sum n A_n^2, the lift as b^2 A_1 and the root
    bending moment as b^3 sum I_n A_n, so the terms beyond the first are proportional to
    I_n / n."""
    n = np.arange(1, 2 * terms, 2)
    i = -2 * np.sin(n * np.pi / 2) / (n * n - 4.0)  # int_0^{pi/2} sin(n t) sin(2 t) dt
    a1 = 1 / beta**2
    rest = i[0] / beta**3 - a1 * i[0]
    a = np.concatenate([[a1], rest / np.sum(i[1:] ** 2 / n[1:]) * i[1:] / n[1:]])
    eta = np.linspace(0.0, 1.0, 101)
    gamma = np.sin(np.outer(np.arccos(eta), n)) @ a
    return beta**2 * float(np.sum(n * a * a)), eta, gamma / gamma[0]


class Wing:
    """The wing's design: x = (alpha, theta_0, ..., theta_{M/2 - 1}) in degrees (theta_0 at the
    tips), at span beta times SPAN."""

    def __init__(self):
        mesh = potflow.shapes.naca_wing("0012", CHORD, SPAN, CHORDWISE, SPANWISE)
        self.faces = np.asarray(mesh.faces)
        self.v0 = np.asarray(mesh.vertices)
        self.ffd = FFD(self.v0, lower=(-0.05, -SPAN / 2 - 0.01, -0.1),
                       upper=(CHORD + 0.05, SPAN / 2 + 0.01, 0.1), shape=(1, M, 1))
        pts = self.ffd.control_points()
        twist = np.zeros((M // 2,) + self.ffd.control_shape)
        for k in range(M // 2):
            for j in (k, M - k):
                twist[k, :, j, :, 2] = -(pts[:, j, :, 0] - X_AXIS)
                twist[k, :, j, :, 0] = pts[:, j, :, 2]
        stretch = np.zeros(self.ffd.control_shape)
        stretch[..., 1] = pts[..., 1]  # y -> beta y: Bernstein polynomials keep linear maps
        self.twist = torch.as_tensor(twist)
        self.stretch = torch.as_tensor(stretch)
        self.flow = Flow(self.faces, backend="cpu")
        self.fj = torch.as_tensor(self.faces.astype(np.int64))
        self.q = 0.5 * 1.225
        self.lift_target = CL_TARGET * self.q * CHORD * SPAN
        self.evaluations = 0
        self._last = None

    def vertices(self, x, beta):
        d = torch.tensordot(x[1:] * DEG, self.twist, dims=1) + (beta - 1) * self.stretch
        return self.ffd(d)

    def evaluate(self, x, beta) -> dict:
        """Induced drag, lift and root bending moment at design x, with their gradients."""
        key = (beta, tuple(np.asarray(x, dtype=float)))
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        self.evaluations += 1
        x = torch.tensor(np.asarray(x, dtype=float), requires_grad=True)
        v = self.vertices(x, beta)
        a = x[0] * DEG
        zero = torch.zeros(())
        out = self.flow(v, velocity=torch.stack([torch.cos(a), zero, torch.sin(a)]))
        assert out.cp.shape[0] == len(self.faces)  # repair kept the faces
        lift_dir = torch.stack([-torch.sin(a), zero, torch.cos(a)])
        tri = v[self.fj]
        area = 0.5 * torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        centroid = tri.mean(dim=1)
        face_lift = -out.cp * out.dynamic_pressure * (area @ lift_dir)
        right = centroid[:, 1] > 0
        values = {"Di": out.induced_drag, "L": out.force @ lift_dir,
                  "Mroot": torch.sum(face_lift[right] * centroid[right, 1])}
        result = {"cp": out.cp.detach().numpy(), "vertices": v.detach().numpy()}
        names = list(values)
        for k, name in enumerate(names):
            (g,) = torch.autograd.grad(values[name], x, retain_graph=k + 1 < len(names))
            result[name] = float(values[name].detach())
            result["d" + name] = g.numpy()
        self._last = (key, result)
        return result


def sectional_lift(vertices, faces, cp, alpha_deg, q, span):
    """Lift per unit span at the mesh's spanwise stations (y / semispan, from the root out),
    from the faces' pressures, averaged over the two halves."""
    tri = vertices[faces]
    area = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    y = tri.mean(axis=1)[:, 1]
    a = alpha_deg * DEG
    lift = -cp * q * (area @ np.array([-math.sin(a), 0.0, math.cos(a)]))
    edges = np.unique(np.round(vertices[:, 1], 9))
    band = np.clip(np.searchsorted(edges, y) - 1, 0, len(edges) - 2)
    per_span = np.bincount(band, lift, len(edges) - 1) / np.diff(edges)
    centres = (edges[:-1] + edges[1:]) / 2
    half = centres > 0
    eta = centres[half] / (span / 2)
    return eta, (per_span[half] + per_span[~half][::-1]) / 2


def optimize(wing: Wing, beta: float, x0, moment_limit):
    constraints = [{"type": "eq",
                    "fun": lambda x: wing.evaluate(x, beta)["L"] / wing.lift_target - 1,
                    "jac": lambda x: wing.evaluate(x, beta)["dL"] / wing.lift_target}]
    if moment_limit is not None:
        constraints.append({"type": "ineq",
                            "fun": lambda x: 1 - wing.evaluate(x, beta)["Mroot"] / moment_limit,
                            "jac": lambda x: -wing.evaluate(x, beta)["dMroot"] / moment_limit})
    scale = 1 / wing.evaluate(x0, beta)["Di"]
    start = wing.evaluations
    t0 = time.perf_counter()
    iterates = [np.copy(x0)]
    result = minimize(lambda x: scale * wing.evaluate(x, beta)["Di"], x0,
                      jac=lambda x: scale * wing.evaluate(x, beta)["dDi"],
                      constraints=constraints, method="SLSQP",
                      options={"ftol": 1e-6, "maxiter": 60},
                      callback=lambda xk: iterates.append(np.copy(xk)))
    result.iterates = np.array(iterates)
    return result, wing.evaluations - start, time.perf_counter() - t0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wing = Wing()
    x = np.zeros(1 + M // 2)
    x[0] = 4.0 * CL_TARGET / (wing.evaluate([4.0] + [0.0] * (M // 2), 1.0)["L"]
                              / (wing.q * CHORD * SPAN))
    untwisted = wing.evaluate(x, 1.0)
    cases, arrays = [], {}
    limit = None
    for beta in SPANS:
        result, solves, seconds = optimize(wing, beta, x, limit)
        x = result.x
        r = wing.evaluate(x, beta)
        if limit is None:  # the elliptic reference: its moment is the limit from here on
            limit, d_ell = r["Mroot"], r["Di"]
        theory, eta_t, gamma_t = lifting_line(beta)
        eta, lift = sectional_lift(r["vertices"], wing.faces, r["cp"], x[0], wing.q,
                                   beta * SPAN)
        cases.append({
            "span": beta, "alpha": x[0], "twist_tip_to_root": [*x[1:], 0.0],
            "Di": r["Di"], "drag_ratio": r["Di"] / d_ell, "theory_drag_ratio": theory,
            "L_error": r["L"] / wing.lift_target - 1, "Mroot_ratio": r["Mroot"] / limit,
            "iterations": int(result.nit), "solves": solves, "seconds": seconds,
            "message": str(result.message)})
        arrays[f"eta_{beta}"], arrays[f"lift_{beta}"] = eta, lift / lift[0]
        arrays[f"eta_theory_{beta}"], arrays[f"gamma_theory_{beta}"] = eta_t, gamma_t
        arrays[f"vertices_{beta}"], arrays[f"cp_{beta}"] = r["vertices"], r["cp"]
        arrays[f"iterates_{beta}"] = result.iterates
        print(f"span x{beta:.1f}: induced drag {r['Di'] / d_ell:.4f} of the elliptic wing's "
              f"(lifting line {theory:.4f}), root moment {r['Mroot'] / limit:.4f} of its, "
              f"lift off by {r['L'] / wing.lift_target - 1:+.1e}; {result.nit} iterations, "
              f"{solves} solves with gradients, {seconds:.1f} s")
        print("  alpha {:.3f} deg, twist tip to root {} deg".format(
            x[0], " ".join(f"{t:+.2f}" for t in x[1:])))
    summary = {"panels": int(len(wing.faces)), "CL": CL_TARGET,
               "untwisted": {"Di": untwisted["Di"], "drag_ratio": untwisted["Di"] / d_ell},
               "cases": cases}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(OUT / "result.npz", faces=wing.faces, **arrays)


if __name__ == "__main__":
    main()
