"""potflow.torch: gradients through the solve by autograd, against finite differences."""

import numpy as np
import pytest

import potflow

torch = pytest.importorskip("torch")
from potflow.torch import Flow  # noqa: E402


def wing():
    mesh = potflow.shapes.naca_wing("2412", 1.0, 4.0, 12, 8)
    mesh.repair()
    return mesh


def objective(out):
    # Nonlinear in the outputs, so that every cotangent the backward pass builds matters.
    return (
        out.force[2] / out.dynamic_pressure
        + 0.01 * (out.cp**2).sum()
        + 0.05 * (out.velocity[:, 0] * out.potential).sum()
        + out.moment[1] ** 2
        + out.field[:, 2].sum()
        + 30 * (out.induced_drag / out.dynamic_pressure) ** 2
    )


def test_autograd_matches_finite_differences():
    mesh = wing()
    flow = Flow(mesh.faces, backend="reference", tolerance=1e-12)
    vertices = torch.tensor(mesh.vertices, dtype=torch.float64, requires_grad=True)
    velocity = torch.tensor([1.0, 0.02, 0.1], dtype=torch.float64, requires_grad=True)
    rotation = torch.tensor([0.0, 0.05, 0.0], dtype=torch.float64, requires_grad=True)
    points = torch.tensor([[0.5, 0.3, 0.4], [-0.5, 1.0, -0.2]], dtype=torch.float64,
                          requires_grad=True)
    j = objective(flow(vertices, velocity, rotation, points=points))
    j.backward()
    assert flow.solver is not None and vertices.grad.shape == vertices.shape

    def value(v, vel, rot, pts):
        with torch.no_grad():
            return float(objective(flow(v, vel, rot, points=pts)))

    rng = np.random.default_rng(4)
    args = [vertices.detach(), velocity.detach(), rotation.detach(), points.detach()]
    grads = [vertices.grad, velocity.grad, rotation.grad, points.grad]
    for i, (h, rel) in enumerate([(1e-6, 2e-6), (1e-5, 1e-6), (1e-5, 1e-6), (1e-5, 1e-6)]):
        move = torch.as_tensor(rng.standard_normal(args[i].shape), dtype=torch.float64)
        up, down = list(args), list(args)
        up[i], down[i] = args[i] + h * move, args[i] - h * move
        fd = (value(*up) - value(*down)) / (2 * h)
        assert float((grads[i] * move).sum()) == pytest.approx(fd, rel=rel, abs=1e-9)


def test_float32_and_no_points():
    mesh = wing()
    flow = Flow(mesh.faces, backend="cpu")
    vertices = torch.tensor(mesh.vertices, dtype=torch.float32, requires_grad=True)
    out = flow(vertices, velocity=(1.0, 0.0, 0.1))
    assert out.cp.dtype == torch.float32 and out.field.shape == (0, 3)
    assert out.cp_back.shape == (0,)
    out.force[2].backward()
    assert vertices.grad.dtype == torch.float32
    g = flow.solver.gradient(flow.result, potflow.Cotangents(force=(0, 0, 1)))
    assert np.allclose(vertices.grad.numpy(), g.vertices, rtol=1e-4, atol=1e-6)
