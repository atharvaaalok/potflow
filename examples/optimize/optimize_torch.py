"""Least induced drag at CL 0.4 by twist, in PyTorch: the solve as a differentiable function
(potflow.torch.Flow), the lattice's map in torch, and L-BFGS on the drag at the target lift,
CDi (CL_TARGET / CL)^2, with a mild penalty on the lift's distance from its target.

The drag scaled to the target lift is flat along the ray that scales the angle of attack and the
twist together (for a symmetric section, nearly), and the penalty picks the point on it. A stiff
penalty on CDi itself would make the loss some 1e5 times as curved along the angle of attack as
along the twist, and L-BFGS's line search would stall at steps whose changes in the loss are
below the solves' tolerance.

    python optimize_torch.py            # prints the iterations; writes output/loading_torch.png
"""

from __future__ import annotations

import math
import time

import torch

from optimize_scipy import plot
from potflow.torch import Flow
from wing import AREA, CL_TARGET, DEG, Design, span_efficiency, wing_mesh

LIFT_WEIGHT = 0.1  # on (CL / CL_TARGET - 1)^2
SCALE = 1e4  # the loss in drag counts, for L-BFGS's first step and tolerances


def main() -> None:
    mesh = wing_mesh()
    design = Design(mesh)
    flow = Flow(mesh.faces, backend="cpu")
    basis = torch.tensor(design.basis)

    def coefficients(x):
        displacements = torch.tensordot(x[1:] * DEG, basis, dims=1)
        out = flow(design.ffd(displacements), velocity=torch.stack(
            [torch.cos(x[0] * DEG), torch.zeros_like(x[0]), torch.sin(x[0] * DEG)]))
        q = out.dynamic_pressure * AREA
        lift = torch.stack([-torch.sin(x[0] * DEG), torch.zeros_like(x[0]), torch.cos(x[0] * DEG)])
        return out.force @ lift / q, out.induced_drag / q

    x = torch.zeros(4, dtype=torch.float64)
    with torch.no_grad():
        x[0] = 4.0 * CL_TARGET / coefficients(torch.tensor([4.0, 0, 0, 0], dtype=torch.float64))[0]
    x0 = x.detach().clone()
    x.requires_grad_(True)
    optimizer = torch.optim.LBFGS([x], lr=1, max_iter=40, tolerance_grad=1e-4,
                                  tolerance_change=1e-6, line_search_fn="strong_wolfe")
    steps = 0

    def closure():
        nonlocal steps
        steps += 1
        optimizer.zero_grad()
        cl, cdi = coefficients(x)
        loss = SCALE * (cdi * (CL_TARGET / cl) ** 2 + LIFT_WEIGHT * (cl / CL_TARGET - 1) ** 2)
        loss.backward()
        print(f"  {steps:3d}  CL {cl.item():.5f}  CDi {cdi.item():.6f}  "
              f"e {span_efficiency(cl.item(), cdi.item()):.4f}")
        return loss

    t0 = time.perf_counter()
    optimizer.step(closure)
    seconds = time.perf_counter() - t0
    best = x.detach().numpy()
    print("twist at the control stations, tip to root (deg):",
          " ".join(f"{t:+.3f}" for t in best[1:]), "+0.000", f" alpha {best[0]:.3f} deg")
    print(f"{steps} solves and gradients, {seconds:.1f} s")
    plot(design, x0.numpy(), design.evaluate(x0.numpy()), best, design.evaluate(best), "torch")


if __name__ == "__main__":
    main()
