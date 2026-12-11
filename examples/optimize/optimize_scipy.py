"""Least induced drag at CL 0.4 by twist, with SciPy's SLSQP and potflow's gradients.

    python optimize_scipy.py            # prints the iterations; writes output/loading_scipy.png
                                        # and the iterates, output/twist/iterates.npz
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from wing import CL_TARGET, M, Design, loading, span_efficiency, wing_mesh


def main() -> None:
    design = Design(wing_mesh())
    x0 = np.zeros(1 + M // 2)
    # Start at the target lift, untwisted: CL is nearly linear in alpha.
    x0[0] = 4.0 * CL_TARGET / design.evaluate([4.0] + [0.0] * (M // 2))["CL"]
    start = design.evaluate(x0)
    print(f"untwisted: alpha {x0[0]:.3f} deg  CL {start['CL']:.4f}  CDi {start['CDi']:.6f}  "
          f"e {span_efficiency(start['CL'], start['CDi']):.4f}")

    t0 = time.perf_counter()
    scale = 1e3  # CDi in tenths of a count
    iterates = [x0.copy()]
    result = minimize(
        lambda x: scale * design.evaluate(x)["CDi"],
        x0,
        jac=lambda x: scale * design.evaluate(x)["dCDi"],
        constraints=[{"type": "eq",
                      "fun": lambda x: design.evaluate(x)["CL"] - CL_TARGET,
                      "jac": lambda x: design.evaluate(x)["dCL"]}],
        method="SLSQP",
        options={"ftol": 1e-5, "maxiter": 60},
        callback=lambda xk: iterates.append(np.copy(xk)),
    )
    seconds = time.perf_counter() - t0
    best = design.evaluate(result.x)
    print(f"optimized: alpha {result.x[0]:.3f} deg  CL {best['CL']:.4f}  CDi {best['CDi']:.6f}  "
          f"e {span_efficiency(best['CL'], best['CDi']):.4f}")
    print("twist at the control stations, tip to root (deg):",
          " ".join(f"{t:+.3f}" for t in result.x[1:]), "+0.000")
    print(f"{result.nit} iterations, {design.evaluations} solves and gradients, {seconds:.1f} s "
          f"({result.message})")
    plot(design, x0, start, result.x, best, "scipy")
    out = Path(__file__).parent / "output" / "twist"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "iterates.npz", x=np.array(iterates))  # for render.py


def plot(design, x0, start, x, best, tag: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for label, xx, r, style in (("untwisted", x0, start, "--"), ("optimized", x, best, "-")):
        y, per_span, elliptic = loading(r["solver"], r["result"], xx[0])
        ax.plot(y, per_span, style, label=label)
    ax.plot(y, elliptic, ":", color="0.4", label="elliptic, same lift")
    ax.set_xlabel("spanwise position y")
    ax.set_ylabel("sectional lift / q")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"loading_{tag}.png", dpi=150)


if __name__ == "__main__":
    main()
