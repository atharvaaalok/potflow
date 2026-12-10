"""Free-form deformation: a box of control points whose moves move the vertices inside it.

A lattice of (l + 1) x (m + 1) x (n + 1) control points spans a box; a vertex at parametric
coordinates (s, t, u) in it moves by sum_ijk B_i(s) B_j(t) B_k(u) d_ijk, with B the Bernstein
polynomials of degrees l, m, n and d the control points' displacements. The map is linear in d,
smooth, and leaves vertices outside the box where they are (the lattice's outer faces held fixed
keep the surface continuous where it leaves the box). Few control points shape a whole wing
(twist, camber, thickness, sweep), which makes them good design variables::

    ffd = potflow.ffd.FFD(mesh.vertices, lower=(-0.1, -3.1, -0.2), upper=(1.1, 3.1, 0.2),
                          shape=(4, 6, 1))
    d = np.zeros(ffd.control_shape)
    d[:, :, :, 2] = ...                      # move control points up or down
    vertices = ffd(d)                        # NumPy, PyTorch or JAX, as d is
    g_d = ffd.vjp(gradient.vertices)         # NumPy: d(objective)/d(d) from Gradient.vertices

Called with a PyTorch tensor or a JAX array, it computes with that library, so its derivatives
follow by autograd (potflow.torch, potflow.jax).
"""

from __future__ import annotations

from math import comb

import numpy as np

__all__ = ["FFD"]


def _bernstein(s: np.ndarray, degree: int) -> np.ndarray:
    """B_i(s) for i = 0..degree, one row per value of s: shape (len(s), degree + 1)."""
    i = np.arange(degree + 1)
    c = np.array([comb(degree, k) for k in i], dtype=float)
    return c * s[:, None] ** i * (1.0 - s[:, None]) ** (degree - i)


def _namespace(x):
    """The array library x belongs to (by its type's module), and its einsum and asarray."""
    module = type(x).__module__.split(".")[0]
    if module == "torch":
        import torch

        return lambda a: torch.as_tensor(a, dtype=x.dtype, device=x.device), torch.einsum
    if module in ("jax", "jaxlib"):
        import jax.numpy as jnp

        return lambda a: jnp.asarray(a, dtype=x.dtype), jnp.einsum
    return lambda a: np.asarray(a, dtype=float), np.einsum


class FFD:
    """A free-form deformation lattice over the axis-aligned box [lower, upper].

    vertices: (n, 3) positions at rest (a mesh's, usually). shape: the Bernstein degrees
    (l, m, n) along x, y and z; the lattice has (l + 1) (m + 1) (n + 1) control points.
    """

    def __init__(self, vertices, lower, upper, shape=(3, 3, 1)):
        self.vertices = np.array(vertices, dtype=float)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.shape = tuple(int(k) for k in shape)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("vertices must be an (n, 3) array")
        if np.any(self.upper <= self.lower) or len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("FFD needs upper > lower on each axis and degrees of at least 1")
        s = (self.vertices - self.lower) / (self.upper - self.lower)
        self.inside = np.all((s >= 0.0) & (s <= 1.0), axis=1)
        # Each axis's basis, zero for vertices outside the box: they do not move.
        self.basis = []
        for axis, degree in enumerate(self.shape):
            b = _bernstein(np.clip(s[:, axis], 0.0, 1.0), degree)
            b[~self.inside] = 0.0
            self.basis.append(b)

    @property
    def control_shape(self) -> tuple[int, int, int, int]:
        """The displacements' shape: (l + 1, m + 1, n + 1, 3)."""
        return (self.shape[0] + 1, self.shape[1] + 1, self.shape[2] + 1, 3)

    def control_points(self) -> np.ndarray:
        """The lattice's control points at rest, shape control_shape."""
        axes = [np.linspace(lo, hi, k + 1) for lo, hi, k in zip(self.lower, self.upper, self.shape)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    def __call__(self, displacements):
        """The vertices moved by the control points' displacements (shape control_shape), as an
        array of displacements' kind (NumPy, PyTorch or JAX)."""
        asarray, einsum = _namespace(displacements)
        if tuple(displacements.shape) != self.control_shape:
            raise ValueError(f"displacements must have shape {self.control_shape}")
        bu, bv, bw = (asarray(b) for b in self.basis)
        return asarray(self.vertices) + einsum("vi,vj,vk,ijkc->vc", bu, bv, bw, displacements)

    def vjp(self, vertex_gradient) -> np.ndarray:
        """d(objective)/d(displacements) from d(objective)/d(vertices), (n, 3) (NumPy)."""
        g = np.asarray(vertex_gradient, dtype=float)
        if g.shape != self.vertices.shape:
            raise ValueError("the vertices' gradient must have the vertices' shape")
        bu, bv, bw = self.basis
        return np.einsum("vi,vj,vk,vc->ijkc", bu, bv, bw, g)
