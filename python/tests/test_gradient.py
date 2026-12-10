"""Gradients through the solve (Solver.gradient), against finite differences."""

import numpy as np
import pytest

import potflow


def wing():
    # Welded first: random moves would otherwise part vertices that repair welds.
    mesh = potflow.shapes.naca_wing("2412", 1.0, 4.0, 12, 8)
    mesh.repair()
    return mesh


def objective(solver, result, ct_cp, point):
    """J = lift-ish force + weighted Cp + the flow's vertical velocity at a point."""
    v = solver.velocity_at(point, result)
    return result.force[2] + float(ct_cp @ result.cp) + v[0, 2]


def test_gradient_matches_finite_differences():
    mesh = wing()
    opts = dict(backend="reference", tolerance=1e-12)
    solver = potflow.Solver(mesh, **opts)
    velocity = np.array([1.0, 0.0, 0.1])
    r = solver.solve(velocity=velocity)
    centroids = solver.mesh.vertices[solver.mesh.faces].mean(axis=1)
    ct_cp = 0.01 * np.cos(2 * centroids[:, 0])
    point = np.array([[0.5, 0.3, 0.4]])
    ct = potflow.Cotangents(
        force=(0, 0, 1), cp=ct_cp, points=point, field=np.array([[0.0, 0.0, 1.0]])
    )
    g = solver.gradient(r, ct)
    assert g.vertices.shape == (mesh.num_vertices, 3)
    assert g.iterations > 0 and g.residual < 1e-10

    def value(vertices, vel):
        s = potflow.Solver(potflow.Mesh(vertices, mesh.faces), **opts)
        return objective(s, s.solve(velocity=vel), ct_cp, point)

    rng = np.random.default_rng(3)
    move = rng.standard_normal(mesh.vertices.shape)
    h = 1e-6  # random moves of panels about 0.1 across: h^2 errors are 1e-5 relative at 1e-5
    up, down = mesh.vertices + h * move, mesh.vertices - h * move
    fd = (value(up, velocity) - value(down, velocity)) / (2 * h)
    assert np.sum(g.vertices * move) == pytest.approx(fd, rel=2e-6)
    h = 1e-5
    for axis in range(3):
        e = np.eye(3)[axis] * h
        fd = (value(mesh.vertices, velocity + e) - value(mesh.vertices, velocity - e)) / (2 * h)
        assert g.velocity[axis] == pytest.approx(fd, rel=1e-6, abs=1e-8)


def test_gradient_all_shares_the_adjoint_solve():
    solver = potflow.Solver(wing(), backend="cpu")
    r = solver.solve(velocity=(1.0, 0.0, 0.08))
    lift = potflow.Cotangents(force=(0, 0, 1))
    pitch = potflow.Cotangents(moment=(0, 1, 0))
    both = solver.gradient_all([r, r], [lift, pitch])
    for g, ct in zip(both, (lift, pitch)):
        alone = solver.gradient(r, ct)
        scale = np.abs(g.vertices).max()
        assert np.allclose(g.vertices, alone.vertices, rtol=1e-4, atol=1e-6 * scale)


def test_gradient_checks_its_cotangents():
    solver = potflow.Solver(wing(), backend="cpu")
    r = solver.solve()
    with pytest.raises(ValueError):
        solver.gradient(r, potflow.Cotangents(cp=np.ones(3)))
    with pytest.raises(ValueError):
        potflow.Cotangents(points=np.zeros((2, 3)), field=np.zeros((1, 3)))


def test_coefficient_gradients_match_finite_differences():
    mesh = wing()
    opts = dict(backend="reference", tolerance=1e-12)
    area, length = 4.0, 1.0
    velocity = np.array([20.0, 1.0, 2.0])
    solver = potflow.Solver(mesh, **opts)
    r = solver.solve(velocity=velocity, density=1.1)
    which = ("CL", "CD", "CDi", "CMy", "CFy")
    grads = potflow.coefficient_gradients(solver, r, area, length, which=which)

    def values(vertices, vel, density=1.1):
        s = potflow.Solver(potflow.Mesh(vertices, mesh.faces), **opts)
        c = potflow.coefficients(s.solve(velocity=vel, density=density), area, length)
        return {"CL": c["CL"], "CD": c["CD"], "CDi": c["CDi"], "CMy": c["CM"][1],
                "CFy": c["CF"][1]}

    rng = np.random.default_rng(5)
    move = rng.standard_normal(mesh.vertices.shape)
    h = 1e-6
    up = values(mesh.vertices + h * move, velocity)
    down = values(mesh.vertices - h * move, velocity)
    for name in which:
        fd = (up[name] - down[name]) / (2 * h)
        assert np.sum(grads[name].vertices * move) == pytest.approx(fd, rel=2e-6, abs=1e-9)
    h = 1e-4
    for axis in range(3):
        e = np.eye(3)[axis] * h
        up, down = values(mesh.vertices, velocity + e), values(mesh.vertices, velocity - e)
        for name in which:
            fd = (up[name] - down[name]) / (2 * h)
            assert grads[name].velocity[axis] == pytest.approx(fd, rel=1e-5, abs=1e-9)
    up = values(mesh.vertices, velocity, 1.1 + 1e-4)
    down = values(mesh.vertices, velocity, 1.1 - 1e-4)
    for name in which:
        assert grads[name].density == pytest.approx((up[name] - down[name]) / 2e-4, abs=1e-8)
