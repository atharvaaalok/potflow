"""Inverse design: recover a wing's airfoil from the pressures on it, with JAX.

A rectangular wing of aspect ratio 8 with NACA 2412 sections at 3 degrees gives the target: the
pressure coefficient on each of its faces. The design starts from a symmetric NACA 0012 wing with
the same panels and changes its section until its pressures match, by L-BFGS-B on

    J = sum_f A_f (cp_f - cp_target_f)^2 / sum_f A_f,

whose gradient JAX takes through the solve (potflow.jax.Flow) and a free-form deformation lattice:
control points across the chord, 9 above and 9 below, each moving up or down the same way along
the whole span. Pressures cannot tell where the wing is (moving it up or down changes none of
them), so the two at the trailing edge stay put: 16 variables. No geometry of the target enters;
the check at the end compares the recovered section's camber and thickness with NACA 2412's.
(The target's pressures come from the same solver on the same panels, so a perfect match exists
if the lattice can make the 2412 section; it nearly can.)

    python inverse_design.py        # writes output/inverse/history.json and result.npz
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import potflow
from potflow.ffd import FFD
from potflow.jax import Flow

jax.config.update("jax_enable_x64", True)

CHORD, SPAN, ALPHA = 1.0, 8.0, 3.0
CHORDWISE, SPANWISE = 48, 24
DEGREE = 8  # Bernstein degree across the chord: 9 control stations
STEP = 0.01  # the variables' unit, in chords: L-BFGS-B's first step has unit length
OUT = Path(__file__).resolve().parent / "output" / "inverse"


def velocity():
    a = math.radians(ALPHA)
    return jnp.array([math.cos(a), 0.0, math.sin(a)])


def face_areas(vertices, faces):
    v = vertices[faces]
    return 0.5 * jnp.linalg.norm(jnp.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)


def camber_thickness(vertices, x):
    """Camber and thickness at chord stations x of the mid-span section (the vertices at y = 0),
    whose upper and lower points share their x (the lattice moves them up or down only)."""
    v = np.asarray(vertices)
    mid = v[np.abs(v[:, 1]) < 1e-9]
    keys = np.round(mid[:, 0], 9)
    xs = np.unique(keys)
    zu = np.array([mid[keys == k, 2].max() for k in xs])
    zl = np.array([mid[keys == k, 2].min() for k in xs])
    zu, zl = np.interp(x, xs, zu), np.interp(x, xs, zl)
    return (zu + zl) / 2, zu - zl


def lattice(v0) -> FFD:
    """The design's lattice: DEGREE + 1 control stations across the chord."""
    return FFD(v0, lower=(-0.02, -SPAN / 2 - 0.01, -0.1),
               upper=(CHORD + 0.02, SPAN / 2 + 0.01, 0.1), shape=(DEGREE, 1, 1))


def deform(ffd: FFD, x):
    """The vertices for x: (DEGREE, 2) vertical moves of the lower and upper control rows but the
    trailing edge's, the same at both span ends (so along the whole span)."""
    x = jnp.concatenate([x, jnp.zeros((1, 2))])
    dz = jnp.broadcast_to(x[:, None, :], (DEGREE + 1, 2, 2))
    return ffd(jnp.zeros(ffd.control_shape).at[..., 2].set(dz))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    target_mesh = potflow.shapes.naca_wing("2412", CHORD, SPAN, CHORDWISE, SPANWISE)
    start_mesh = potflow.shapes.naca_wing("0012", CHORD, SPAN, CHORDWISE, SPANWISE)
    faces = np.asarray(start_mesh.faces)
    assert np.array_equal(faces, np.asarray(target_mesh.faces))

    # The target: the 2412 wing's pressures, face by face.
    target = potflow.Solver(target_mesh).solve(velocity=tuple(np.asarray(velocity())))
    cp_target = jnp.asarray(np.asarray(target.cp))

    v0 = np.asarray(start_mesh.vertices)
    ffd = lattice(v0)
    flow = Flow(start_mesh)
    fj = jnp.asarray(faces)

    def loss(x):
        v = deform(ffd, STEP * x.reshape(DEGREE, 2))
        out = flow(v, velocity=velocity())
        a = face_areas(v, fj)
        return jnp.sum(a * (out.cp - cp_target) ** 2) / jnp.sum(a)

    value_and_grad = jax.jit(jax.value_and_grad(loss))
    history = []
    t0 = time.perf_counter()

    def fun(x):
        value, grad = value_and_grad(jnp.asarray(x))
        history.append({"loss": float(value), "seconds": time.perf_counter() - t0})
        return float(value), np.asarray(grad, dtype=float)

    x0 = np.zeros(2 * DEGREE)
    start_loss = fun(x0)[0]
    history.clear()
    t0 = time.perf_counter()
    iterates = [x0.copy()]
    result = minimize(fun, x0, jac=True, method="L-BFGS-B",
                      options={"maxiter": 200, "ftol": 1e-14, "gtol": 1e-12},
                      callback=lambda xk: iterates.append(np.copy(xk)))
    seconds = time.perf_counter() - t0
    x = STEP * result.x.reshape(DEGREE, 2)
    v = np.asarray(deform(ffd, jnp.asarray(x)))
    final = potflow.Solver(potflow.Mesh(v, faces)).solve(velocity=tuple(np.asarray(velocity())))

    stations = np.linspace(0.02, 0.98, 49)
    camber_t, thick_t = camber_thickness(np.asarray(target_mesh.vertices), stations)
    camber_0, thick_0 = camber_thickness(v0, stations)
    camber_x, thick_x = camber_thickness(v, stations)
    summary = {
        "panels": int(len(faces)), "variables": int(x.size), "alpha": ALPHA,
        "loss": {"start": start_loss, "final": float(result.fun)},
        "evaluations": int(result.nfev), "iterations": int(result.nit),
        "seconds": seconds, "message": str(result.message),
        "camber_error_max": float(np.max(np.abs(camber_x - camber_t))),
        "thickness_error_max": float(np.max(np.abs(thick_x - thick_t))),
        "camber_max": {"target": float(camber_t.max()), "recovered": float(camber_x.max()),
                       "at_target": float(stations[np.argmax(camber_t)]),
                       "at_recovered": float(stations[np.argmax(camber_x)])},
        "history": history,
    }
    (OUT / "history.json").write_text(json.dumps(summary, indent=2))
    np.savez(OUT / "result.npz", stations=stations, camber_target=camber_t,
             thickness_target=thick_t, camber_start=camber_0, thickness_start=thick_0,
             camber=camber_x, thickness=thick_x, vertices=v, faces=faces,
             cp_target=np.asarray(target.cp), cp_start=np.asarray(
                 potflow.Solver(start_mesh).solve(velocity=tuple(np.asarray(velocity()))).cp),
             cp_final=np.asarray(final.cp), target_vertices=np.asarray(target_mesh.vertices),
             start_vertices=v0, iterates=STEP * np.array(iterates))
    print(f"{len(faces)} panels, {x.size} variables: loss {start_loss:.3e} -> {result.fun:.3e} "
          f"in {result.nit} iterations, {result.nfev} solves with gradients, {seconds:.1f} s "
          f"({result.message})")
    print(f"max camber {camber_x.max():.4f} at x {stations[np.argmax(camber_x)]:.2f} "
          f"(target {camber_t.max():.4f} at {stations[np.argmax(camber_t)]:.2f}); "
          f"camber error {summary['camber_error_max']:.2e}, thickness error "
          f"{summary['thickness_error_max']:.2e} of the chord")


if __name__ == "__main__":
    main()
