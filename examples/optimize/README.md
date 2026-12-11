# Optimize: design with potflow's gradients

Five design problems, from a wing's twist to a whole trimmed aircraft, each solved by an
off-the-shelf optimizer driven by potflow's gradients. A design's gradient costs one adjoint
solve (about one more solve), whatever the number of design variables, and every objective of
one solve shares it. Where theory knows the answer, the optimizer finds it.

| Script | Design | Variables | Objective, through | Panels | Solves | Time |
|---|---|---:|---|---:|---:|---:|
| `optimize_scipy.py`, `optimize_torch.py` | wing twist for elliptic loading | 4 | CL, CDi | 3,164 | 9 | 0.7 s |
| `inverse_design.py` | airfoil from its pressures (JAX) | 16 | Cp of every face | 4,796 | 75 | 11 s |
| `bending_moment.py` | span and twist at a given root bending moment (PyTorch) | 6 | CDi, lift, a bending moment written in PyTorch | 6,236 | 54 | 8.5 s |
| `tower.py` | a tower's plan for calmer streets, over a wind rose | 50 | the wind at 72 points, 8 directions | 6,560 | 94 | 27 s |
| `aircraft.py` | a whole aircraft's twist and tailplane, trimmed | 6 | CL, CDi, Cm | 81,558 | 32 | 28 s |

Solves are designs, each with its gradients; times are on an Apple M4 Max, the first and third on
its CPU backend, the others on its GPU (Metal).

```sh
pip install -r requirements.txt       # besides potflow: scipy, torch, jax, matplotlib, gmsh,
                                      # pyvista
python optimize_scipy.py              # each writes its results under output/
```

Then `render.py` draws each case's first and final designs and films its whole run: the scripts
save every accepted iterate, which it solves again and draws in 3D beside the run's charts.

```sh
python render.py                      # every case run so far; or some: python render.py tower
```

It writes `output/render/<case>.png` and `<case>.mp4` (films need `ffmpeg` on the PATH), with
PyVista and Matplotlib in the gallery's colours. Twists too small to see are drawn larger, and the
pictures say so.

The solves run in single precision on the fast backends, which makes objectives smooth to about
1e-6 of their size: optimizer tolerances much below that only add iterations, spent wandering in
the rounding.

## A wing's twist for least induced drag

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
`Design.evaluate`, which returns CL, CDi and their gradients for a design.

## An airfoil from its pressures (JAX)

Inverse design: a designer specifies the pressures, the optimizer finds the shape. The target is
the pressure coefficient on each face of a NACA 2412 wing (aspect ratio 8, 4,796 panels) at 3°;
the design starts from a symmetric NACA 0012 wing with the same panels. A lattice of 9 control
points above the section and 9 below moves them up and down, alike along the span (16 variables:
the two at the trailing edge stay put, since moving the whole wing up changes no pressure).
L-BFGS-B minimizes the area-weighted mean square of the faces' Cp differences, whose gradient
`jax.value_and_grad` takes through the lattice and the solve (`potflow.jax.Flow`), under
`jax.jit`.

```sh
python inverse_design.py
```

In 53 iterations (75 solves with gradients, 11 s) the mismatch falls from 1.4e-2 to 1.7e-6, an
rms Cp error of 0.0013. The recovered section has a maximum camber of 2.14% of the chord at 42%
(NACA 2412: 2.00% at 40%); its camber is within 0.0014 of the chord of the 2412's everywhere and
its thickness within 5e-5. The rest is the lattice's: its best geometric fit to the 2412 (camber
within 2.4e-4) matches the pressures a hundred times worse (1.9e-4), since the pressures near the
nose answer strongly to small changes of shape; among the lattice's shapes, the one found is
where the pressures match best. The target comes from the same solver on the same panels.

## Span for loading, at a given root bending moment (PyTorch)

An elliptically loaded wing has the least induced drag for its lift and span. A longer wing
carrying the same lift could do better, but its root bending moment, and so its structure's
weight, would grow. R. T. Jones (NACA TN 2249, 1950) asked what loading gives the least induced
drag for a given lift and a given root bending moment: one that carries less lift near the tips,
on a longer span. Lifting-line theory puts the drag 12% below the elliptic wing's at 10% more
span and 15% below at 20%, with little more to gain beyond (`lifting_line` in the script works
it out).

A rectangular wing (NACA 0012, aspect ratio 8, 6,236 panels) is first twisted for the least
induced drag at CL 0.4: its nearly elliptic loading's root bending moment is the limit. Then the
wing is stretched to 1.1, 1.2 and 1.3 times its span (the chord kept), and at each span SLSQP
optimizes the angle of attack and the twist at 5 stations again, for the least induced drag at
the same lift with a root bending moment no larger. The root bending moment is not one of the
solver's outputs: it is written in PyTorch from the faces' pressures and positions (each face's
lift times its distance from the root), and autograd takes its gradient through the solve
(`potflow.torch.Flow`) and the lattice.

```sh
python bending_moment.py
```

| Span | Induced drag, of the elliptic wing's | Lifting-line theory | Solves | Time |
|---:|---:|---:|---:|---:|
| 1.0 | 1 (the reference) | 1 | 16 | 2.5 s |
| 1.1 | 0.8827 | 0.8811 | 15 | 2.4 s |
| 1.2 | 0.8522 | 0.8488 | 15 | 2.3 s |
| 1.3 | 0.8497 | 0.8438 | 8 | 1.3 s |

Each optimum carries the same lift (to 5e-7) with the same root bending moment as the elliptic
wing, and its loading has Jones's shape to within 0.02 of the root's at every station, falling
more steeply toward the tips as the span grows. The panel method's wing is not lifting-line
theory's: its aspect ratio of 8 to 10.4, its thickness and its Trefftz-plane drag on a 64-panel
span keep the two drags within 0.7%. The drag is nearly flat along some combinations of the
stations' twist: at the elliptic wing's span, designs whose stations differ by a degree have the
same drag to a few parts in a million.

## A tower's plan for calmer streets (field points)

Wind speeds up around a tall building's sides and corners, and comfort criteria count the hours
the wind at street level blows above a threshold. A 90 m tower of 30 m x 30 m plan stands on the
ground (a symmetry plane). The objective is the year's mean of the fourth power of the wind speed
(over the free wind's) at 72 points 2 m above the ground on a ring of radius 30 m about its axis,
which weighs the windiest places most, over 8 wind directions weighted by a wind rose. The design
is the tower's plan: a lattice of 5 x 5 control points moving in x and y alike at every height
(50 variables), with the floor area held and each control point's move within 4.5 m.

Each design is one Solver; `solve_all` solves the 8 winds together (at most six solves),
`velocity_at` gives the wind at the points, and `gradient_all` gives the 8 objectives' gradients
in one lockstep adjoint solve, whose cotangents are the points' velocities' weights
(`Cotangents.field`). The floor area's gradient is closed-form.

```sh
python tower.py                       # a prevailing rose, then equally likely winds
```

| Wind rose | Square tower | Optimized | Circle of the same area | Designs | Time |
|---|---:|---:|---:|---:|---:|
| Equally likely winds | 1.4173 | 1.3218 (-6.7%) | 1.3201 (-6.9%) | 12 | 3.7 s |
| Prevailing from W and SW | 1.4162 | 1.3187 (-6.9%) | 1.3201 (-6.8%) | 82 | 23 s |

With every direction alike, the optimizer rounds the square into a circle: the optimized plan's
radius is 16.83 to 16.99 m, the circle's 16.93 m. Far from a body in plane potential flow its
disturbance is a dipole, whose strength averaged over directions is least, among the shapes of
its area, for the circle. The lattice's circle is not exact, hence its 0.13% gap. Under the prevailing
rose the plan stretches 8% along the prevailing wind (35.1 m by 32.6 m), which beats the circle
slightly. Potential flow has no separation: this is the speed-up of the flow around the tower,
not the wake behind it or the downwash down its windward face.

## A whole aircraft, trimmed (GPU)

The gallery's light transport (`examples/gallery`: a 12 m fuselage, a 13 m swept, tapered wing
with dihedral and washout and a conventional tail; 81,558 panels) cruises at CL 0.5 with its
centre of gravity 10% of the reference chord ahead of its neutral point. SLSQP minimizes the
induced drag with CL = 0.5 and Cm = 0 about the centre of gravity as constraints, over the angle
of attack, the wing's twist at four stations on each side (left and right alike; the root's, at
the fuselage, fixed) and the tailplane's setting (each half rotated outboard of the fuselage,
blended into its root): four lattices. One adjoint solve gives the gradients of CL, CDi and Cm
(`potflow.coefficient_gradients`). The script meshes the aircraft with the gallery's gmsh code
on its first run.

```sh
python aircraft.py
```

| | Trimmed | Optimized |
|---|---:|---:|
| Angle of attack | 3.648° | 2.029° |
| Wing twist added, root to tip | 0 | about +2° from 1.6 m to 5.9 m out, -0.9° at the tip |
| Tailplane setting | -1.655° | -0.739° |
| CL, Cm | 0.5000, 0 | 0.5000, 0 |
| CDi | 0.009170 | 0.008793 (-4.1%) |
| Span efficiency (Trefftz plane) | 0.935 | 0.975 |
| Solves with gradients | 6 (5.0 s) | 26 (22.9 s) |

The optimizer raises the wing's incidence on the fuselage by about 2° (a plateau of added twist
from 1.6 m out), flies the aircraft 1.6° flatter, and moves the wing's lift outboard, nearer the
ellipse. Trim follows: flying the fuselage flatter lowers its nose-up moment, and the lift moved
outboard sits aft on the swept wing, so the tailplane's small upload (1.1% of the lift) becomes a
small download (0.6%). At under 0.9 s a design on the M4 Max's GPU, an aircraft of 81,558 panels
is designed in 28 s.
