"""Fit the atan polynomial used by poly_atan2 in src/kernels/fastmath.hpp.

atan(a)/a is approximated by a polynomial in s = a*a on [0, 1], minimizing the maximum relative
error by iteratively reweighted least squares, then checked in float32. Run: python3 tools/fit_atan.py
"""

import numpy as np


def fit(degree, iterations=60):
    a = np.concatenate([np.cos(np.linspace(0, np.pi / 2, 20000)), np.linspace(1e-6, 1, 20001)])
    s = a * a
    f = np.arctan(a) / a
    w = np.ones_like(a)
    basis = np.vander(s, degree + 1, increasing=True)
    for _ in range(iterations):
        c, *_ = np.linalg.lstsq(basis * w[:, None], f * w, rcond=None)
        err = np.abs(basis @ c - f) / f
        w = w * (1 + 50 * err / err.max())
        w /= w.mean()
    return c, (np.abs(basis @ c - f) / f).max()


def float32_error(c):
    c32 = c.astype(np.float32)
    a = np.linspace(1e-6, 1, 2_000_001).astype(np.float32)
    s = a * a
    p = np.zeros_like(a)
    for k in reversed(range(len(c32))):
        p = p * s + c32[k]
    exact = np.arctan(a.astype(np.float64))
    return (np.abs(p * a - exact) / exact).max()


if __name__ == "__main__":
    for degree in (5, 6, 7, 8):
        c, err = fit(degree)
        print(f"degree {degree}: fit {err:.2e}, float32 {float32_error(c):.2e}")
        print("   ", ", ".join(f"{x:.9e}" for x in c))
