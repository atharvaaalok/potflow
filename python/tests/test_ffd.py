"""Free-form deformation (potflow.ffd): its map, its transpose, and gradients through it."""

import numpy as np
import pytest

import potflow
from potflow.ffd import FFD


def lattice(vertices):
    return FFD(vertices, lower=(-0.1, -2.1, -0.3), upper=(1.1, 2.1, 0.3), shape=(3, 4, 1))


def test_rest_translation_and_affine_moves():
    v = np.random.default_rng(1).uniform((-0.5, -3, -0.5), (1.5, 3, 0.5), (400, 3))
    ffd = lattice(v)
    assert ffd.inside.any() and not ffd.inside.all()
    d = np.zeros(ffd.control_shape)
    assert np.array_equal(ffd(d), v)
    # Bernstein polynomials sum to one and reproduce linear functions.
    d[...] = (0.1, -0.2, 0.3)
    moved = ffd(d)
    assert np.allclose(moved[ffd.inside], v[ffd.inside] + (0.1, -0.2, 0.3))
    assert np.array_equal(moved[~ffd.inside], v[~ffd.inside])
    a = np.array([[0.1, 0.0, 0.2], [0.0, -0.1, 0.0], [0.3, 0.05, 0.0]])
    d = ffd.control_points() @ a.T
    assert np.allclose(ffd(d)[ffd.inside], v[ffd.inside] @ (np.eye(3) + a).T)


def test_vjp_is_the_transpose():
    rng = np.random.default_rng(2)
    v = rng.uniform((-0.1, -2, -0.2), (1.1, 2, 0.2), (300, 3))
    ffd = lattice(v)
    d = rng.standard_normal(ffd.control_shape)
    g = rng.standard_normal(v.shape)
    assert np.sum((ffd(d) - v) * g) == pytest.approx(np.sum(d * ffd.vjp(g)), rel=1e-12)


def test_design_gradient_through_the_lattice():
    mesh = potflow.shapes.naca_wing("0012", 1.0, 4.0, 12, 8)
    mesh.repair()
    ffd = lattice(mesh.vertices)
    opts = dict(backend="reference", tolerance=1e-12)

    def lift(d):
        s = potflow.Solver(potflow.Mesh(ffd(d), mesh.faces), **opts)
        r = s.solve(velocity=(1.0, 0.0, 0.05))
        return s, r, potflow.coefficients(r, 4.0)["CL"]

    d0 = np.zeros(ffd.control_shape)
    s, r, _ = lift(d0)
    g = ffd.vjp(potflow.coefficient_gradients(s, r, 4.0, which=("CL",))["CL"].vertices)
    # Twist-like: control points' heights proportional to x, more towards one tip.
    pts = ffd.control_points()
    move = np.zeros(ffd.control_shape)
    move[..., 2] = 0.05 * (pts[..., 0] - 0.5) * (pts[..., 1] + 2.1)
    h = 1e-5
    fd = (lift(h * move)[2] - lift(-h * move)[2]) / (2 * h)
    assert np.sum(g * move) == pytest.approx(fd, rel=1e-6)
