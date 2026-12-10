# Gradients: design sensitivities through the solve

potflow differentiates its outputs with respect to the mesh's vertices and the flow conditions.
Build any objective from a solve's outputs (lift, drag, a moment, a pressure distribution, the
velocity at points in the flow), give its derivatives with respect to those outputs, and
`Solver.gradient` returns its derivatives with respect to every vertex, the freestream velocity,
the body's rotation, the reference point, the density and the Mach number. The cost does not grow
with the number of design variables: a gradient takes one adjoint solve, about as long as the
solve itself, and a pass over the operators' derivatives. Objectives of the same solve share the
adjoint solve.

This is the backward pass of deep learning applied to the solver, and the discrete adjoint of CFD:
it is exact for the problem as discretized (to the solves' tolerance), so an optimizer sees the
same function it evaluates.

## From Python

The objective's derivatives with respect to the outputs are `Cotangents`; their names follow
`Result`'s:

```python
import numpy as np
import potflow

mesh = potflow.read_mesh("wing.stl")
solver = potflow.Solver(mesh)
result = solver.solve(velocity=(30.0, 0.0, 2.0))

# d(objective)/d(outputs): here the objective is the force along z, plus 0.1 sum(cp^2).
ct = potflow.Cotangents(force=(0.0, 0.0, 1.0), cp=0.2 * np.asarray(result.cp))
g = solver.gradient(result, ct)
g.vertices      # (n, 3): d(objective)/d(vertex), indexed like `mesh` (before repair)
g.velocity      # d/d(freestream velocity); also g.rotation, g.reference_point, g.density, g.mach
```

| Cotangents | Shape | The objective's derivative with respect to |
|---|---|---|
| `cp`, `potential` | (m,) | `result.cp`, `result.potential`, per face of `solver.mesh` |
| `velocity` | (m, 3) | `result.velocity` |
| `cp_back`, `velocity_back` | (m,), (m, 3) | thin sheets' other side |
| `force`, `moment` | (3,) | `result.force`, `result.moment` |
| `dynamic_pressure` | scalar | `result.dynamic_pressure` (coefficients divide by it) |
| `induced_drag` | scalar | `result.induced_drag`, from the Trefftz plane (below) |
| `points`, `field` | (k, 3), (k, 3) | the velocity at `points`, as `solver.velocity_at` gives it |

Leave out what the objective does not use. `gradient_all(results, cotangents)` takes several at
once; those of one solve (or of one `solve_all` with fixed wakes) share an adjoint solve, solved for
all of them together. `Gradient.points` is the derivative with respect to the field points.

Force and moment coefficients (CL, CD, CDi, CF and CM about each axis) have a helper, with the
turning of the lift and drag axes as the freestream turns included:

```python
grads = potflow.coefficient_gradients(solver, result, reference_area=6.0, which=("CL", "CDi"))
grads["CL"].vertices, grads["CDi"].velocity
```

### Induced drag

On lifting bodies the drag to optimize is `result.induced_drag` (CDi), not the pressure force
along the freestream (CD). Far downstream, each wake strip crosses the plane normal to the wake
(the Trefftz plane) as a segment carrying its jump in potential Gamma, and the drag is the kinetic
energy of the crossflow they leave, D = (density / 2) sum_ij Gamma_i Gamma_j K_ij, with the
crossflow's normal velocity taken at each segment's midpoint. The pressure integral converges
slowly as the mesh is refined, from the leading edges' suction peaks: a rectangular wing of
aspect ratio 8 has a span efficiency of 1.26, 1.16 and 1.07 from it at 16, 32 and 48 spanwise
panels, and 1.09, 1.02, 0.999, 0.988 and 0.979 at 16 to 96 from the Trefftz plane, which
converges at first order in the spanwise panels' size, to about 0.96. An optimizer minimizing CD
would shape the leading edges' discretization error. CDi's gradient is exact like the rest:
its strengths' part joins the potential's cotangents, and the strips' ends' and the wake
direction's are in closed form.

### Design variables: free-form deformation

Raw vertices make poor design variables (an optimizer moving each one alone roughens the surface,
see the trailing edges below). `potflow.ffd.FFD` embeds the mesh in a box of Bernstein control
points; a few of their displacements shape the whole surface smoothly (twist, camber, thickness,
sweep):

```python
from potflow.ffd import FFD

ffd = FFD(mesh.vertices, lower=(-0.1, -3.1, -0.2), upper=(1.1, 3.1, 0.2), shape=(4, 6, 1))
d = np.zeros(ffd.control_shape)                   # (5, 7, 2, 3) displacements
moved = potflow.Mesh(ffd(d), mesh.faces)
...
g_d = ffd.vjp(grads["CL"].vertices)               # dCL/d(control displacements)
```

`ffd(d)` computes with `d`'s own library, so it is differentiable in PyTorch and JAX too.
[`examples/optimize`](../examples/optimize) twists a wing this way for least induced drag at a
given lift, with SciPy's SLSQP and with PyTorch: 6-9 solves with gradients, 0.5-0.7 s on 3,164
panels, and the spanwise loading becomes elliptic.

### Design steps: `Solver.moved`

In an optimization loop, make each design's solver from the last one's:

```python
solver = solver.moved(ffd(d))                     # the given mesh's vertices, moved
result = solver.solve(velocity=(30.0, 0.0, 2.0))
grads = potflow.coefficient_gradients(solver, result, 6.0, which=("CL", "CDi"))
```

The new solver keeps the first one's repair of the mesh, so that the welds and dropped faces that
gradients hold fixed stay fixed, and its adjoint solves start from the last design's: on a
37,244-panel wing a gradient after a small step takes 11 adjoint iterations instead of 20, 1.15
times a first solve instead of 1.6. Its solves start from zero, so that results stay functions of
the design: from another design's solution GMRES stops at the same residual with several times
the error, an error that depends on where it started, which a line search would see as noise.
`potflow.torch.Flow` and `potflow.jax.Flow` step this way after their first solve.

### PyTorch and JAX

`potflow.torch.Flow` and `potflow.jax.Flow` make the solve a differentiable function of the
vertices, the conditions and the field points; autograd chains anything built from its outputs:

```python
import torch
from potflow.torch import Flow

flow = Flow(mesh.faces, backend="cpu")
vertices = torch.tensor(mesh.vertices, requires_grad=True)
out = flow(vertices, velocity=torch.tensor([30.0, 0.0, 2.0]))
cl = out.force[2] / (out.dynamic_pressure * 6.0)
cl.backward()                                     # vertices.grad
```

```python
import jax, jax.numpy as jnp
from potflow.jax import Flow

flow = Flow(mesh, backend="cpu")                  # the mesh fixes the outputs' shapes

def coefficients(vertices):
    out = flow(vertices, velocity=jnp.array([30.0, 0.0, 2.0]))
    q = out.dynamic_pressure * 6.0
    return jnp.stack([out.force[2] / q, out.force[0] / q])

jacobian = jax.jacrev(coefficients)(jnp.asarray(mesh.vertices))   # both rows: one adjoint solve
```

JAX's `Flow` works under `jit`, `grad`, `jacrev` and `vmap` through `jax.pure_callback` (the solve
runs on the host); the rows of a Jacobian share one adjoint solve. Each call after the first is a
design step from the last solve (`Solver.moved`), and the last solver is `flow.solver`. Neither
library is a dependency of potflow.

## Command line and MCP

```sh
potflow sensitivity wing.stl --of CL CDi CMy --alpha 4 --area 6 --ref 0.25 0 0 --out wing_s.vtp
```

prints each coefficient (CL, CD, CDi, CF[xyz], CM[xyz]) with its derivatives per degree of alpha and
beta, per unit Mach number, rotation (damping derivatives such as dCM/dq) and reference point, and
where an outward move of the surface raises or lowers it most. `--out` writes per vertex
`d<NAME>_dx`, the derivative with respect to the vertex's position, and `d<NAME>_dn`, the change per
unit outward move per unit area, for ParaView. The MCP server's `shape_sensitivity` tool does the
same for AI assistants.

## How it works

The forward problem is A(x) mu = b(x, c): x the vertices, c the conditions, mu the doublet
strengths (with sources sigma(x, c) from the freestream), and outputs y(x, c, mu) by finite
differences of mu on the surface, pressures and their integrals. For an objective J(y), with ybar
= dJ/dy (the cotangents):

1. The outputs in reverse: muBar = (dy/dmu)^T ybar, and the outputs' explicit derivatives with
   respect to the geometry and the conditions (the stencils' least squares, the isentropic
   pressure, the force and moment sums, the thin sheets' mean velocity).
2. One adjoint solve: A^T lambda = muBar, by GMRES to the forward's tolerance, preconditioned by
   the forward's block factors applied transposed, for all the objectives of a solve together.
3. The shape pass: xBar += lambda^T (dS/dx sigma - dA/dx mu) and the sources' and onset terms'
   derivatives, over every pair the operators couple, with the derivatives of each kernel with
   respect to both triangles' vertices and the wake strips' ends and direction.
4. Back to the vertices given: through the compressibility stretch, symmetry planes' mirroring and
   the mesh's repair.

On the CPU backend the transposed operators reuse the forward's interaction lists and decisions
(which pairs are exact, which go through the treecode), inverted once per mesh, so that A^T is the
transpose of the A the solve used, to rounding, and the passes gather rather than scatter, with no
atomics. Kernels and their derivatives run in float on SIMD lanes as the forward's do; the
derivatives of the exact integrals are in closed form, and the rarer paths (thin sheets' Neumann
rows, strips, the point forms) use forward-mode dual numbers on the lanes. With free wakes (along
the freestream), the wake direction's derivative comes from the rotation identity, interaction by
interaction: rotating every position about a point changes no term, so each strip term's derivative
with respect to the direction is the turn of its other derivatives.

Through the treecode, a cluster's terms depend on its panels' vertices through its moments and
through its centre, the middle of the panels' bounding box. The truncated expansion, the sum over
|k| <= p of a_k(x - c) m_k(c), depends on the centre c only through its truncation: its derivative
telescopes to the first order left out, the sum over |k| = p of (k_i + 1) a_(k + e_i) m_k. So on the
CPU and Metal backends the transposed far passes carry each cluster's adjoint expansion one order
further, and the centre's derivative goes half each to the box's least and greatest vertices along
each axis (the CUDA backend still holds the centres fixed). Held fixed, they left the gradient
inconsistent with the solve by the expansions' truncation: at `tree_theta` 0.7 a rigid move, which
changes no force, had a derivative of 2e-4 of the derivatives' size, against 1e-6 from rounding.

### Held fixed

The derivatives are those of the discretization with its discrete choices held: the mesh's repair
(welds, dropped faces), which edges shed wakes and where wakes join bodies (vertices moved onto a
wake's line count as fixed offsets), thin sheets, the panels with Neumann conditions near trailing
edges and the stencils, and the fast backends' treecode lists, point-form choices and which vertices
bound its clusters' boxes. A design step that changes one of these changes the function, and its
gradient there is one-sided; small, smooth steps rarely do. `Solver.moved` keeps the repair as it
was, and `potflow.jax.Flow` checks that thin sheets stay as they were.

## Accuracy

On the reference backend (dense, double precision) gradients match central finite differences of
solves to 1e-6 relative at `tolerance=1e-12`, for vertices and every condition, with free and fixed
wakes, thin sheets, symmetry planes, rotation and compressibility (the tests in
`tests/test_gradient.cpp` and `python/tests/test_gradient.py`).

The CPU backend computes in float as its solves do. For objectives of the kind optimization uses
(forces, moments, smoothly weighted pressures and velocities, field points), its gradients agree
with the reference's to 2e-4 relative for the vertices and the velocity, and the Mach number's, a
sum along the stretch whose terms cancel, to about 1%. The objective itself is smooth to about 1e-6
of its size as the design changes (the float operators' rounding and the solves' tolerance):
optimizer tolerances much finer than that only add iterations. Objectives with independent random
weights on every face have rough adjoints, and float rounding grows in their gradients as the mesh
is refined; the solves' own float accuracy bounds what any gradient of them can mean. Pass
`backend="reference"` for exact gradients on meshes up to a few thousand panels.

Lift's sensitivity to the shape is singular at a sharp trailing edge: in thin-airfoil theory a
camber change at x along the chord weighs as (1 - x/c)^-1.5, and the Kutta condition makes the
trailing edge's position set the circulation. Per unit area, the sensitivity there grows as the
mesh is refined, and raw-vertex designs develop mesh-scale wiggles at trailing edges. Smooth design
variables (free-form deformation, twist and camber modes) integrate it.

## Cost

Gradients of one objective (a force and a moment) on the M4 Max CPU backend, against the first
solve (setup included) and a repeated one, and after a design step (`Solver.moved`, the mesh
stretched by 0.1% along x): NACA 0012 wings of aspect ratio 6 at 4 degrees, spheres and flat
plates, default options ([`bench/gradient_times.cpp`](../bench/gradient_times.cpp)):

| Case | Panels | First solve, ms | Repeat solve, ms | Gradient, ms | / first solve | After a step, ms | / first solve |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sphere | 5,120 | 8 | 7 | 29 | 3.40 | 29 | 3.49 |
| Sphere | 20,480 | 26 | 21 | 56 | 2.14 | 56 | 2.12 |
| Wing | 12,476 | 59 | 50 | 98 | 1.65 | 71 | 1.20 |
| Wing | 37,244 | 302 | 278 | 484 | 1.60 | 329 | 1.09 |
| Plate | 9,216 | 75 | 72 | 107 | 1.43 | 81 | 1.08 |
| Plate | 36,864 | 559 | 531 | 725 | 1.30 | 478 | 0.86 |

The adjoint solve takes about as many iterations as the solve, and after a design step, starting
from the last one's solution, about half as many (spheres converge in 3 either way, so the shape
pass's fixed cost shows there). Further objectives of the same solve add a shape pass each, not a
solve. Memory beyond the solver's own: the inverted interaction lists (about the forward's again),
created on the first gradient, and a few vectors per objective.

On Apple GPUs (Metal) all of it runs on the GPU. The transposes and the shape pass's sources'
side gather over the inverted lists as on the CPU. The flow field's terms (thin sheets' mean
velocity, field points) walk its tree as its velocities do, a SIMD-group per 32 sorted points: the
transpose adds into the panels' sums and the clusters' adjoint expansions, which the leaves then
take as the operators' transposes' do, and the shape terms use the operators' pair kernels. With
no lists to gather over, those sums are added atomically, so unlike the rest they may differ
between runs by their rounding. (With `field_theta` 0, dense flow fields, a CPU backend takes the
flow field's terms.) On the M4 Max's GPU:

| Case | Panels | First solve, ms | Repeat solve, ms | Gradient, ms | / first solve | After a step, ms | / first solve |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sphere | 5,120 | 6 | 4 | 10 | 1.75 | 10 | 1.72 |
| Sphere | 20,480 | 9 | 4 | 17 | 1.83 | 17 | 1.83 |
| Wing | 12,476 | 24 | 15 | 34 | 1.41 | 26 | 1.08 |
| Wing | 37,244 | 56 | 34 | 66 | 1.17 | 52 | 0.92 |
| Plate | 9,216 | 25 | 19 | 35 | 1.37 | 27 | 1.06 |
| Plate | 36,864 | 83 | 66 | 105 | 1.26 | 74 | 0.89 |

On NVIDIA GPUs (CUDA) all of it runs on the GPU as well, the flow field's terms by the same walk, a
warp per 32 points. On an L40S:

| Case | Panels | First solve, ms | Repeat solve, ms | Gradient, ms | / first solve | After a step, ms | / first solve |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sphere | 5,120 | 6 | 1 | 3 | 0.57 | 3 | 0.56 |
| Sphere | 20,480 | 19 | 4 | 18 | 0.99 | 20 | 1.06 |
| Wing | 12,476 | 22 | 10 | 18 | 0.84 | 14 | 0.64 |
| Wing | 37,244 | 51 | 14 | 44 | 0.87 | 35 | 0.69 |
| Plate | 9,216 | 22 | 12 | 21 | 0.98 | 17 | 0.80 |
| Plate | 36,864 | 59 | 25 | 52 | 0.89 | 48 | 0.81 |

A first solve there is mostly setup, which a gradient reuses.
