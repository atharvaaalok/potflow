"""PyTorch: the solve as a differentiable function of the vertices and the conditions.

Flow(faces, **solver_options) solves the flow about a mesh of those faces for vertices and
conditions given as tensors, and returns its outputs as tensors; their gradients come back
through the solve by Solver.gradient (a discrete adjoint), so any objective built from them in
PyTorch differentiates with respect to the vertices, the conditions and the field points::

    import torch
    from potflow.torch import Flow

    flow = Flow(mesh.faces, backend="cpu")
    vertices = torch.tensor(mesh.vertices, requires_grad=True)
    out = flow(vertices, velocity=torch.tensor([30.0, 0.0, 2.0]))
    cl = out.force[2] / (out.dynamic_pressure * area)
    cl.backward()                     # vertices.grad: dCL/d(vertex)

Each call makes a Solver for its vertices (flow.solver, flow.result: the last call's). Per-face
outputs follow the faces of flow.solver.mesh, the mesh as solved, which repair may change
(repair=False keeps the faces given). Computed in double precision on the CPU side; outputs
take the vertices' dtype and device.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from . import _core

__all__ = ["Flow", "Outputs"]


class Outputs(NamedTuple):
    """A solve's outputs, per face of the mesh as solved (flow.solver.mesh)."""

    cp: torch.Tensor  # (m,)
    velocity: torch.Tensor  # (m, 3) surface velocity
    potential: torch.Tensor  # (m,)
    cp_back: torch.Tensor  # (m,) on thin sheets' other side; (0,) without thin sheets
    velocity_back: torch.Tensor  # (m, 3); (0, 3) without thin sheets
    force: torch.Tensor  # (3,)
    moment: torch.Tensor  # (3,) about the reference point
    dynamic_pressure: torch.Tensor  # ()
    induced_drag: torch.Tensor  # (): from the wakes' far field (the Trefftz plane)
    field: torch.Tensor  # (k, 3): the flow's velocity at the points given; (0, 3) without


def _numpy(t, shape=None):
    a = t.detach().to("cpu", torch.float64).numpy()
    return a if shape is None else a.reshape(shape)


class _Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flow, vertices, velocity, rotation, reference_point, density, mach, points):
        solver = flow._solver(_numpy(vertices, (-1, 3)))
        conditions = dict(
            velocity=tuple(_numpy(velocity, 3)),
            rotation=tuple(_numpy(rotation, 3)),
            reference_point=tuple(_numpy(reference_point, 3)),
            density=float(_numpy(density)),
            mach=float(_numpy(mach)),
        )
        result = solver.solve(**conditions)
        p = _numpy(points, (-1, 3))
        field = solver.velocity_at(p, result) if len(p) else np.zeros((0, 3))
        flow.solver, flow.result = solver, result
        ctx.solver, ctx.result, ctx.points = solver, result, p
        inputs = (vertices, velocity, rotation, reference_point, density, mach, points)
        ctx.like = [(t.shape, t.dtype, t.device) for t in inputs]
        ctx.set_materialize_grads(False)

        def out(a, shape=None):
            a = np.array(a, dtype=float)
            if shape is not None:
                a = a.reshape(shape)
            return torch.as_tensor(a, dtype=vertices.dtype, device=vertices.device)

        return (
            out(result.cp),
            out(result.velocity, (-1, 3)),
            out(result.potential),
            out(result.cp_back),
            out(result.velocity_back, (-1, 3)),
            out(result.force),
            out(result.moment),
            out(result.dynamic_pressure),
            out(result.induced_drag),
            out(field, (-1, 3)),
        )

    @staticmethod
    def backward(ctx, cp, velocity, potential, cp_back, velocity_back, force, moment, q, di,
                 field):
        def arr(t, shape=None):
            return None if t is None or t.numel() == 0 else _numpy(t, shape)

        def vec(t):
            return (0.0, 0.0, 0.0) if t is None else tuple(_numpy(t, 3))

        w = arr(field, (-1, 3))
        ct = _core.Cotangents(
            cp=arr(cp),
            cp_back=arr(cp_back),
            potential=arr(potential),
            velocity=arr(velocity, (-1, 3)),
            velocity_back=arr(velocity_back, (-1, 3)),
            force=vec(force),
            moment=vec(moment),
            dynamic_pressure=0.0 if q is None else float(_numpy(q)),
            induced_drag=0.0 if di is None else float(_numpy(di)),
            points=ctx.points if w is not None else None,
            field=w,
        )
        g = ctx.solver.gradient(ctx.result, ct)
        g_points = np.array(g.points) if w is not None else np.zeros(ctx.points.shape)
        values = (g.vertices, g.velocity, g.rotation, g.reference_point, g.density, g.mach,
                  g_points)
        grads = [None]
        for need, value, (shape, dtype, device) in zip(ctx.needs_input_grad[1:], values, ctx.like):
            a = np.array(value, dtype=float).reshape(shape)
            grads.append(torch.as_tensor(a, dtype=dtype, device=device) if need else None)
        return tuple(grads)


class Flow:
    """A differentiable solve for a mesh's faces: call it with the vertices (an (n, 3) tensor)
    and the conditions (tensors or numbers), and optionally (k, 3) points to sample the flow's
    velocity at; returns Outputs. Keyword options are the Solver's (backend, wakes, ...)."""

    def __init__(self, faces, **solver_options):
        self.faces = np.asarray(faces)
        self.options = solver_options
        self.solver = None  # the last solve's Solver and Result
        self.result = None

    def _solver(self, vertices):
        # A design step from the last solve (Solver.moved): its adjoint solves start from the
        # last gradient's solutions.
        if self.solver is not None:
            try:
                return self.solver.moved(vertices)
            except ValueError:
                pass
        return _core.Solver(_core.Mesh(vertices, self.faces), **self.options)

    def __call__(
        self,
        vertices: torch.Tensor,
        velocity=(1.0, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0),
        reference_point=(0.0, 0.0, 0.0),
        density=1.225,
        mach=0.0,
        points=None,
    ) -> Outputs:
        def tensor(x, shape):
            if isinstance(x, torch.Tensor):
                return x
            a = np.zeros(shape) if x is None else np.asarray(x, dtype=float)
            return torch.as_tensor(a, dtype=vertices.dtype, device=vertices.device)

        args = (
            tensor(velocity, (3,)),
            tensor(rotation, (3,)),
            tensor(reference_point, (3,)),
            tensor(density, ()),
            tensor(mach, ()),
            tensor(points, (0, 3)),
        )
        return Outputs(*_Solve.apply(self, vertices, *args))
