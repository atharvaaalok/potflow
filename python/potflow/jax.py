"""JAX: the solve as a differentiable function of the vertices and the conditions.

Flow(mesh, **solver_options) is a function of a mesh's vertices and the conditions, usable under
jax.jit, jax.grad, jax.jacrev and jax.vmap, whose outputs' gradients come back through the solve
by Solver.gradient (a discrete adjoint)::

    import jax, jax.numpy as jnp
    from potflow.jax import Flow

    flow = Flow(mesh, backend="cpu")

    def cl(vertices):
        out = flow(vertices, velocity=jnp.array([30.0, 0.0, 2.0]))
        return out.force[2] / (out.dynamic_pressure * area)

    g = jax.grad(cl)(jnp.asarray(mesh.vertices))

The solves run on the host through jax.pure_callback, in double precision; outputs take the
vertices' dtype. The faces stay those of the mesh given, and the outputs' shapes follow from
them: per face of the mesh as solved (flow.mesh, after repair), with cp_back and velocity_back
per face when the mesh has thin sheets and empty otherwise. Between a forward pass and its
backward, the solve's Solver waits in a table of the last `keep`; a backward pass whose solve has
left it solves again. Backward passes of one solve batched together (jax.jacrev's rows) share
one adjoint solve.
"""

from __future__ import annotations

import itertools
from collections import OrderedDict
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import _core

__all__ = ["Flow", "Outputs"]

_LOCKSTEP = 16  # objectives per adjoint solve


class Outputs(NamedTuple):
    """A solve's outputs, per face of the mesh as solved (flow.mesh)."""

    cp: jax.Array  # (m,)
    velocity: jax.Array  # (m, 3) surface velocity
    potential: jax.Array  # (m,)
    cp_back: jax.Array  # (m,) on thin sheets' other side; (0,) without thin sheets
    velocity_back: jax.Array  # (m, 3); (0, 3) without thin sheets
    force: jax.Array  # (3,)
    moment: jax.Array  # (3,) about the reference point
    dynamic_pressure: jax.Array  # ()
    induced_drag: jax.Array  # (): from the wakes' far field (the Trefftz plane)
    field: jax.Array  # (k, 3): the flow's velocity at the points given; (0, 3) without


def _f64(a):
    return np.asarray(a, dtype=np.float64)


class Flow:
    """A differentiable solve for a mesh's faces: call it with the vertices (an (n, 3) array) and
    the conditions (arrays or numbers), and optionally (k, 3) points to sample the flow's
    velocity at; returns Outputs. mesh gives the faces, and the vertices that decide the outputs'
    shapes; keyword options are the Solver's (backend, wakes, ...)."""

    def __init__(self, mesh, keep: int = 8, **solver_options):
        self.faces = np.asarray(mesh.faces)
        self.options = solver_options
        self.keep = max(int(keep), 1)
        probe = _core.Solver(_core.Mesh(_f64(mesh.vertices), self.faces), **solver_options)
        probe.prepare()
        self.mesh = probe.mesh
        self.faces_solved = len(np.asarray(self.mesh.faces))
        self.sheets = probe.stats.sheet_panels > 0
        self.solver = None  # the last solve's Solver and Result
        self.result = None
        self._solves = OrderedDict()
        self._ids = itertools.count(1)
        self._apply = jax.custom_vjp(self._primal)
        self._apply.defvjp(self._forward, self._backward)

    def __call__(
        self,
        vertices,
        velocity=(1.0, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0),
        reference_point=(0.0, 0.0, 0.0),
        density=1.225,
        mach=0.0,
        points=None,
    ) -> Outputs:
        vertices = jnp.asarray(vertices)
        dtype = vertices.dtype

        def array(x, shape):
            return jnp.zeros(shape, dtype) if x is None else jnp.asarray(x, dtype).reshape(shape)

        k = 0 if points is None else int(np.prod(jnp.shape(points))) // 3
        args = (
            array(velocity, (3,)),
            array(rotation, (3,)),
            array(reference_point, (3,)),
            array(density, ()),
            array(mach, ()),
            array(points, (k, 3)),
        )
        return Outputs(*self._apply(vertices, *args))

    # The host's side.

    def _solve(self, vertices, velocity, rotation, reference_point, density, mach, points):
        # A design step from the last solve (Solver.moved): its adjoint solves start from the
        # last gradient's solutions.
        solver = None
        if self.solver is not None:
            try:
                solver = self.solver.moved(_f64(vertices))
            except ValueError:
                pass
        if solver is None:
            solver = _core.Solver(_core.Mesh(_f64(vertices), self.faces), **self.options)
        result = solver.solve(
            velocity=tuple(_f64(velocity)),
            rotation=tuple(_f64(rotation)),
            reference_point=tuple(_f64(reference_point)),
            density=float(density),
            mach=float(mach),
        )
        if len(result.cp) != self.faces_solved or (len(result.cp_back) > 0) != self.sheets:
            raise ValueError(
                "potflow.jax: the mesh as solved changed with the vertices (repair merged "
                "vertices, or thin sheets came or went); pass repair=False or move less"
            )
        p = _f64(points)
        field = np.asarray(solver.velocity_at(p, result)) if len(p) else np.zeros((0, 3))
        self.solver, self.result = solver, result
        return solver, result, field

    def _host_solve(self, store, *inputs):
        dtype = inputs[0].dtype
        solver, result, field = self._solve(*inputs)
        outputs = [
            np.asarray(result.cp, dtype),
            np.asarray(result.velocity, dtype).reshape(-1, 3),
            np.asarray(result.potential, dtype),
            np.asarray(result.cp_back, dtype),
            np.asarray(result.velocity_back, dtype).reshape(-1, 3),
            np.asarray(result.force, dtype),
            np.asarray(result.moment, dtype),
            np.asarray(result.dynamic_pressure, dtype),
            np.asarray(result.induced_drag, dtype),
            np.asarray(field, dtype).reshape(-1, 3),
        ]
        if store:
            handle = next(self._ids) % (1 << 31)
            self._solves[handle] = (solver, result)
            while len(self._solves) > self.keep:
                self._solves.popitem(last=False)
            outputs.append(np.int32(handle))
        return tuple(outputs)

    def _host_gradient(self, handle, *arrays):
        # Batched by jax.vmap's broadcast_all: every array carries the batch's leading axes,
        # handle's shape. One gradient_all per solve, at most _LOCKSTEP objectives at a time.
        inputs, cts = arrays[:7], arrays[7:]
        batch = handle.shape
        count = int(np.prod(batch, dtype=int))

        def row(a, b, rank):
            return a.reshape((count,) + a.shape[a.ndim - rank :])[b]

        ranks_in = (2, 1, 1, 1, 0, 0, 2)
        ranks_ct = (1, 2, 1, 1, 2, 1, 1, 0, 0, 2)
        flat = handle.reshape(count)
        grads = [np.zeros((count,) + a.shape[a.ndim - r :]) for a, r in zip(inputs, ranks_in)]
        for h in np.unique(flat):
            rows = np.flatnonzero(flat == h)
            entry = self._solves.get(int(h))
            if entry is None:
                first = (row(a, rows[0], r) for a, r in zip(inputs, ranks_in))
                solver, result, _ = self._solve(*first)
            else:
                self._solves.move_to_end(int(h))
                solver, result = entry
            points = row(inputs[6], rows[0], 2)
            for start in range(0, len(rows), _LOCKSTEP):
                part = rows[start : start + _LOCKSTEP]
                cotangents = [
                    self._cotangents(points, [row(c, b, r) for c, r in zip(cts, ranks_ct)])
                    for b in part
                ]
                results = solver.gradient_all([result] * len(part), cotangents)
                for b, g in zip(part, results):
                    g_points = np.asarray(g.points).reshape(-1, 3)
                    if len(g_points) == 0:
                        g_points = np.zeros(points.shape)
                    values = (g.vertices, g.velocity, g.rotation, g.reference_point, g.density,
                              g.mach, g_points)
                    for out, value in zip(grads, values):
                        out[b] = np.asarray(value, dtype=np.float64).reshape(out.shape[1:])
        return tuple(
            out.reshape(batch + out.shape[1:]).astype(a.dtype) for out, a in zip(grads, inputs)
        )

    @staticmethod
    def _cotangents(points, cts):
        def array(a):
            return _f64(a) if a.size and np.any(a) else None

        cp, velocity, potential, cp_back, velocity_back, force, moment, q, di, field = cts
        w = array(field)
        return _core.Cotangents(
            cp=array(cp),
            cp_back=array(cp_back),
            potential=array(potential),
            velocity=array(velocity),
            velocity_back=array(velocity_back),
            force=tuple(_f64(force)),
            moment=tuple(_f64(moment)),
            dynamic_pressure=float(q),
            induced_drag=float(di),
            points=_f64(points) if w is not None else None,
            field=w,
        )

    # The traced side.

    def _shapes(self, vertices, points):
        m, dtype = self.faces_solved, vertices.dtype
        b = m if self.sheets else 0
        shapes = [(m,), (m, 3), (m,), (b,), (b, 3), (3,), (3,), (), (), (points.shape[0], 3)]
        return [jax.ShapeDtypeStruct(s, dtype) for s in shapes]

    def _primal(self, *inputs):
        shapes = self._shapes(inputs[0], inputs[6])
        return tuple(
            jax.pure_callback(
                lambda *a: self._host_solve(False, *a), shapes, *inputs,
                vmap_method="sequential",
            )
        )

    def _forward(self, *inputs):
        shapes = self._shapes(inputs[0], inputs[6]) + [jax.ShapeDtypeStruct((), jnp.int32)]
        out = jax.pure_callback(
            lambda *a: self._host_solve(True, *a), shapes, *inputs, vmap_method="sequential"
        )
        return tuple(out[:-1]), (out[-1], inputs)

    def _backward(self, residuals, cts):
        handle, inputs = residuals
        shapes = [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in inputs]
        return tuple(
            jax.pure_callback(
                self._host_gradient, shapes, handle, *inputs, *cts, vmap_method="broadcast_all"
            )
        )
