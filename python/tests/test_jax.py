"""potflow.jax: gradients through the solve under jax.grad, jit, jacrev and vmap."""

import numpy as np
import pytest

import potflow

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from potflow.jax import Flow  # noqa: E402


def wing():
    mesh = potflow.shapes.naca_wing("2412", 1.0, 4.0, 12, 8)
    mesh.repair()
    return mesh


OPTIONS = dict(backend="reference", tolerance=1e-12)
POINTS = np.array([[0.5, 0.3, 0.4], [-0.5, 1.0, -0.2]])


def objective(out):
    return (
        out.force[2] / out.dynamic_pressure
        + 0.01 * (out.cp**2).sum()
        + 0.05 * (out.velocity[:, 0] * out.potential).sum()
        + out.moment[1] ** 2
        + out.field[:, 2].sum()
        + 30 * (out.induced_drag / out.dynamic_pressure) ** 2
    )


def test_grad_matches_finite_differences_and_jit():
    mesh = wing()
    flow = Flow(mesh, **OPTIONS)

    def j(vertices, velocity, rotation, points):
        return objective(flow(vertices, velocity, rotation, points=points))

    args = [jnp.asarray(mesh.vertices), jnp.array([1.0, 0.02, 0.1]), jnp.array([0.0, 0.05, 0.0]),
            jnp.asarray(POINTS)]
    grads = jax.grad(j, argnums=(0, 1, 2, 3))(*args)
    jitted = jax.jit(jax.grad(j, argnums=(0, 1, 2, 3)))(*args)
    for a, b in zip(grads, jitted):  # the jitted adjoint solves start from the first's solution
        assert np.allclose(a, b, rtol=1e-9, atol=1e-10 * float(jnp.max(jnp.abs(a))))
    rng = np.random.default_rng(5)
    for i, (h, rel) in enumerate([(1e-6, 2e-6), (1e-5, 1e-6), (1e-5, 1e-6), (1e-5, 1e-6)]):
        move = rng.standard_normal(args[i].shape)
        up, down = list(args), list(args)
        up[i], down[i] = args[i] + h * move, args[i] - h * move
        fd = (float(j(*up)) - float(j(*down))) / (2 * h)
        assert float(np.sum(grads[i] * move)) == pytest.approx(fd, rel=rel, abs=1e-9)


def test_jacobian_rows_share_a_solve_and_match_numpy():
    mesh = wing()
    flow = Flow(mesh, **OPTIONS)
    area = 4.0

    def coefficients(vertices):
        out = flow(vertices, velocity=jnp.array([1.0, 0.0, 0.08]))
        q = out.dynamic_pressure * area
        return jnp.stack([out.force[2] / q, out.force[0] / q, out.moment[1] / q])

    jac = jax.jacrev(coefficients)(jnp.asarray(mesh.vertices))
    solver = potflow.Solver(potflow.Mesh(mesh.vertices, mesh.faces), **OPTIONS)
    result = solver.solve(velocity=(1.0, 0.0, 0.08))
    g = potflow.coefficient_gradients(solver, result, area, which=("CFz", "CFx", "CMy"))
    for row, name in zip(jac, ("CFz", "CFx", "CMy")):
        assert np.allclose(row, g[name].vertices, rtol=1e-9, atol=1e-12)


def test_vmap_and_a_backward_after_its_solve_left_the_table():
    mesh = wing()
    flow = Flow(mesh, keep=1, **OPTIONS)
    v = jnp.asarray(mesh.vertices)

    def lift(vertices, alpha):
        return flow(vertices, velocity=jnp.stack([1.0, 0.0, alpha])).force[2]

    # Each adjoint solve starts from the last one's solution (Solver.moved): the same gradient
    # repeated agrees to the solves' tolerance (1e-12 here), not to the last bit.
    alphas = jnp.array([0.02, 0.05, 0.1])
    lifts = jax.vmap(lift, in_axes=(None, 0))(v, alphas)
    assert np.allclose(lifts, [float(lift(v, a)) for a in alphas], rtol=1e-12)
    grads = jax.vmap(jax.grad(lift), in_axes=(None, 0))(v, alphas)
    atol = 1e-10 * float(jnp.max(jnp.abs(grads)))
    for g, a in zip(grads, alphas):
        assert np.allclose(g, jax.grad(lift)(v, a), rtol=1e-9, atol=atol)
    # Two solves forward, the first's backward last: it solves again.
    _, back0 = jax.vjp(lambda x: lift(x, 0.05), v)
    _, back1 = jax.vjp(lambda x: lift(x, 0.1), v)
    assert len(flow._solves) == 1
    assert np.allclose(back0(1.0)[0], grads[1], rtol=1e-9, atol=atol)
    assert np.allclose(back1(1.0)[0], grads[2], rtol=1e-9, atol=atol)


def test_float32_shapes():
    mesh = wing()
    flow = Flow(mesh, backend="cpu")
    jax.config.update("jax_enable_x64", False)
    try:
        v = jnp.asarray(mesh.vertices, dtype=jnp.float32)
        out = flow(v, velocity=(1.0, 0.0, 0.1))
        assert out.cp.dtype == jnp.float32 and out.cp.shape == (flow.faces_solved,)
        assert out.cp_back.shape == (0,) and out.field.shape == (0, 3)
        g = jax.grad(lambda x: flow(x, velocity=(1.0, 0.0, 0.1)).force[2])(v)
        assert g.dtype == jnp.float32 and g.shape == v.shape
    finally:
        jax.config.update("jax_enable_x64", True)
