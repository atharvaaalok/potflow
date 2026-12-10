# Optimize: a wing's twist for least induced drag

A rectangular wing of aspect ratio 8 (NACA 0012, 3,164 panels) must lift at CL 0.4 with the least
induced drag. Lifting-line theory says how: twist it so that its spanwise loading is elliptic.
Here an optimizer finds that twist from potflow's gradients, with no theory built in.

The design variables are the angle of attack and the twist (nose-up rotation of each section
about its quarter chord) at four spanwise stations of a free-form deformation lattice
(`potflow.ffd.FFD`), Bernstein-blended along the span, symmetric, the root's fixed. Each design
is one solve, and one adjoint solve gives the gradients of both CL and CDi (the induced drag from
the Trefftz plane) with respect to every vertex, which the lattice takes back to the variables.
Each design's solver is a step from the last one's (`Solver.moved`), whose adjoint solve starts
from the last design's solution.

```sh
pip install scipy torch matplotlib    # besides potflow; or: pip install -r requirements.txt
python optimize_scipy.py              # SLSQP with CL = 0.4 as a constraint
python optimize_torch.py              # PyTorch: potflow.torch.Flow, L-BFGS (below)
```

Both reach the same design (on the M4 Max CPU backend):

| | Untwisted | Optimized |
|---|---:|---:|
| Angle of attack | 4.678° | 4.771° |
| Twist at the stations, tip to root | 0, 0, 0, 0 | -1.90°, -0.17°, +1.28°, 0 |
| CL | 0.400 | 0.400 |
| CDi | 0.006161 | 0.006024 (-2.2%) |
| Solves with gradients | | 9 (SLSQP, 0.7 s), 6 (L-BFGS, 0.5 s) |

The optimized loading lies on the ellipse of the same lift (`output/loading_scipy.png`, from the
faces' pressures): washout at the tips moves lift inboard. On finer meshes the design and its
saving converge: with 64 and 96 spanwise panels the drag falls by 2.33% and 2.37%, and the twist
is -1.97°, -0.20° and +1.33° at 96, so the untwisted wing's span efficiency is about 0.975 of the
elliptic wing's. The span efficiencies the scripts print (1.033 untwisted, 1.057 optimized) are
high because the Trefftz plane's midpoint rule overestimates them on coarse spanwise meshes, by
about 6% at 32 spanwise panels and 2% at 96 (see `docs/gradients.md`); their ratio is what the
design changes.

L-BFGS takes no constraints, so `optimize_torch.py` minimizes the drag at the target lift,
CDi (0.4 / CL)^2, plus a mild penalty on CL's distance from 0.4. The first term is flat along the
ray that scales the angle of attack and the twist together (for this symmetric section, nearly),
and the penalty picks the point on it. A stiff penalty on CDi itself, the usual way, makes the
loss some 1e5 times as curved along the angle of attack as along the twist: L-BFGS's line search
then needs steps whose changes in the loss are below the solves' tolerance, and stalls.

The drag is nearly flat in one more direction: with the root's twist held at zero, the other
stations' twist traded for angle of attack changes the loading only near the root. Started from
other angles of attack, L-BFGS ends anywhere along it, with the same drag to 1e-6 and twists
differing by up to 0.3°.

`wing.py` holds the problem both optimizers share: the mesh, the lattice and its twist modes, and
`Design.evaluate`, which returns CL, CDi and their gradients for a design. The solves run in float
on the CPU backend, which makes the objective smooth to about 1e-6: optimizer tolerances much
below that only add iterations.
