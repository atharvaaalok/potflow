# potflow

Fast 3D potential-flow solver: surface pressure, velocity and forces on anything you can mesh, from
wings and drones to cars, buildings and furniture. One C++20 core with SIMD CPU, Apple GPU (Metal)
and NVIDIA GPU (CUDA) backends, usable from Python, the shell, C++ and AI assistants (MCP).

```python
import potflow

solver = potflow.Solver(potflow.read_mesh("wing.stl"))
result = solver.solve(velocity=(30.0, 0.0, 2.0))
print(result.force, potflow.coefficients(result, reference_area=6.0)["CL"])
potflow.write_vtp("wing.vtp", solver.mesh, cell_data={"cp": result.cp})
```

## What it computes, and what it cannot

potflow solves inviscid, irrotational flow, incompressible or subsonic, around closed surfaces with
a low-order panel method (Morino's formulation: constant source and doublet triangles, the body's
own mesh as the panels). Lifting bodies shed semi-infinite wakes from their sharp trailing edges,
found automatically, with the Kutta condition built in.

Open surfaces are thin sheets: plates, sails, membranes, a wing modelled as its camber surface.
They have zero thickness and flow on both sides. Each face has a pressure on each side
(`cp` on the side its normal points to, `cp_back` on the other), and the edges the flow leaves
across shed wakes. A sheet's force is the pressure jump across it. With no leading-edge suction in
that, a sheet's drag is not its induced drag (lift and pressures are right). A flat plate of aspect
ratio 6 has a lift slope of 4.15 per radian at 720 panels and finer; a circular wing converges to
Kinner's 1.79 at first order on an even mesh (1.83 at 25k panels). Panels clustered toward the
leading edges, as `shapes.plate` makes them, converge faster. An open piece counts as a sheet when
its openings span a tenth of its area or more; less open pieces (a body with a CAD gap) are solved
as closed bodies, with a warning. `thin_sheets=False` treats every open piece that way. Where a
sheet meets a body it is not joined to it.

Trust it for lift, induced effects, moments and pressures where the flow stays attached: wings,
propeller-free drones, streamlined bodies, windward faces. It has no viscosity, so it predicts no
friction drag and no separation: drag on bluff bodies (cars, buildings, tables) is not meaningful.

Wakes are joined to the bodies they leave: where a wing meets a fuselage, or spans between walls,
the wake meets the body along the line its plane cuts on it, back to the body's aft end, and the
pressure behind the root stays smooth. The join moves mesh vertices onto that line, so it needs
vertices near it, as any mesher's cells give, thin ones included. A CAD export's tessellation
(long needles fanned from each face's corners) has none; remesh it, as constant-strength panels
cannot resolve needles anyway.

Subsonic compressibility (`mach`, the freestream Mach number, below 1) follows linear theory: the
flow at Mach M is incompressible flow about the body stretched by 1/beta along the freestream, beta
= sqrt(1 - M^2) (Goethert's rule, the Prandtl-Glauert transformation in 3D, with zero normal mass
flux on the body as in PAN AIR), solved by the same operators at the same cost, with pressures from
the isentropic relation. On ellipsoids it matches the exact linearized solution as closely as
incompressible flow on the same panels does; a cambered wing's potential is that of Goethert's
equivalent wing to 1e-8, and a flat plate's circulation follows his similarity rule to 1e-4. A
4%-thick wing's lift slope, from its circulation, rises with Mach number as Helmbold's equation
(itself approximate) has it to within 0.5% at Mach 0.5 and 0.8% at Mach 0.7. Linear theory takes
thickness to first order, so compressibility's effect grows less on thick bodies: at Mach 0.5 a
12%-thick wing's lift slope is 1.090 times its incompressible one, where Helmbold has 1.100. Its
pressures lose a little more lift (1.071) at the leading edge's suction peak, where linear theory is
weakest. It fails where the flow turns supersonic (on a sphere from about Mach 0.6, on a wing from
its critical Mach number): results report the share of the surface where it does
(`supersonic_fraction`), and the command line and MCP tools warn above 0.1%. With `wake_direction`
set, the body is stretched along it for every freestream, so sweeps share one solve, approximately.

Symmetry planes (`symmetry_planes`, up to three at right angles) take half a model, or a quarter or
an eighth, as the whole: the solver mirrors the mesh across them, and only the mesh's own panels are
unknowns, each panel's images taking its strength, so a half model solves in about half the whole's
time (repeated solves of a 128,636-panel wing: 60 ms for its half against 117 ms on the M4 Max GPU,
0.55 s against 1.16 s on its CPU). A building or a car on the ground takes the ground as a plane,
with or without floor faces on it (faces lying on a plane are dropped), and a wing set at its
incidence above one is in ground effect. The flow must be symmetric about every
plane, the freestream along it and any rotation about its normal; the solver refuses anything else.
Results cover the faces given, and so do forces: take the half's reference area for a half model.

Constant-strength panels must be small wherever the flow changes, and should grade smoothly. A CAD
program's STL export is neither: it tessellates each face with as few triangles as the face's
curvature allows, so flat faces become fans of needles, a fuselage strips its length and a trailing
edge a few long segments. Solved as exported, the gallery's aircraft lifts at CL 0.25 or -3.4,
depending on the export's settings, against 0.55 on a mesher's panels, and its cube's pressures are
off by 1.6 RMS. Remesh such surfaces with a surface mesher (gmsh, as the gallery does). The share of
the surface in panels longer than a fifth of their body or than 8 times the smallest panel they
touch is `Stats.oversized_area`; the command line and MCP tools warn above 5%. CAD exports of the
gallery's shapes measure 11-100%, meshers' meshes of them 0%. An evenly coarse mesh counts too, with
smaller errors: a wing of aspect ratio 6 with 6 panels across its span lifts 5% high.

A solve that stops at `max_iterations` (500) short of its tolerance leaves `Result.converged` false.
Python raises a `RuntimeWarning`, and the command line and MCP tools list it among their warnings:
its forces can be far off. A sound mesh takes tens of iterations; hundreds mean a fault in it, such
as a trailing edge closed to a knife's, or a wake running into a surface.

[`examples/gallery`](examples/gallery) solves seven cases, from a sphere to an aircraft and a city
block, draws them with PyVista and Matplotlib, and shows how to open the results in ParaView.

## Install

From source (needs a C++20 compiler; wheels on PyPI will follow):

```sh
pip install ./potflow            # or: uv pip install ./potflow
pip install "./potflow[mcp]"     # with the MCP server
```

Wheels (`pipx run cibuildwheel`, or the `Wheels` workflow) cover Linux x86_64 and aarch64 and macOS,
CPython 3.10 and later. The Linux x86_64 wheels include the NVIDIA backend, which needs only the
driver (version 520 or later): machine code for Turing to Hopper GPUs, and PTX for the others. From
source on Linux the NVIDIA backend is built when `nvcc` is found (or `CUDA_PATH` points at a CUDA
toolkit).

## Command line

Everything prints JSON. Axes are the mesh's: at zero angles the freestream blows along +x; alpha
tilts it toward +z and beta toward +y.

```sh
potflow info wing.stl                                    # repairs, sheets, wakes, oversized panels
potflow solve wing.stl --speed 30 --alpha 4 --area 6 --out wing.vtp
potflow sweep wing.stl --alpha -4 0 4 8 --area 6         # a lift curve
potflow solve wing.stl --alpha 4 --area 6 --accuracy high # far field 9 times as accurate
potflow solve wing.stl --speed 200 --mach 0.6 --alpha 2 --area 6   # subsonic compressible
potflow solve half_wing.stl --symmetry y=0 --alpha 4 --area 3       # half a wing, mirrored
potflow solve building.stl --symmetry z=0 --velocity 10 4 0         # on the ground
potflow sensitivity wing.stl --of CL CDi --alpha 4 --area 6 --out s.vtp  # derivatives (adjoint)
```

## AI assistants (MCP)

`potflow mcp` serves four tools (`mesh_info`, `solve_flow`, `sweep_angles`, `shape_sensitivity`)
to any MCP client.

```sh
claude mcp add potflow -- uvx --from "potflow[mcp]" potflow mcp           # Claude Code
codex mcp add potflow -- uvx --from "potflow[mcp]" potflow mcp            # Codex
```

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "potflow": { "command": "uvx", "args": ["--from", "potflow[mcp]", "potflow", "mcp"] } } }
```

Until the package is on PyPI, replace `potflow[mcp]` with the path to this directory plus `[mcp]`.
`potflow mcp --http 127.0.0.1:8765` serves streamable HTTP for web platforms.

## Performance

Whole solves of one condition, in milliseconds: the first on a new mesh (setup included: wakes,
backend, preconditioner) and a repeated one on the same mesh. A NACA 0012 wing of aspect ratio 6 at
4 degrees and a sphere, default options, the better of two runs
([`bench/solve_times.cpp`](bench/solve_times.cpp)). Every backend preconditions with the same dense
blocks of nearby panels and solves the same discrete problem, so all four take the same iterations.

| Case | Panels | Iterations | M4 Max, CPU | M4 Max, GPU | c7i.8xlarge, CPU | L40S, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Sphere | 5,120 | 3 | 8 / 7 | 3 / 2 | 9 / 5 | 6 / 1 |
| Sphere | 20,480 | 3 | 24 / 20 | 8 / 3 | 26 / 14 | 16 / 2 |
| Sphere | 81,920 | 3 | 106 / 87 | 28 / 9 | 138 / 78 | 57 / 7 |
| Wing | 12,476 | 14 | 58 / 50 | 19 / 12 | 62 / 45 | 20 / 7 |
| Wing | 37,244 | 16 | 251 / 226 | 49 / 30 | 192 / 153 | 51 / 13 |
| Wing | 128,636 | 21 | 1,240 / 1,140 | 176 / 116 | 848 / 720 | 175 / 50 |
| Wing | 328,700 | 27 | 4,234 / 4,008 | 515 / 366 | 2,718 / 2,810 | 501 / 142 |

The Apple M4 Max has 12 performance cores (the CPU backend's threads) and 40 GPU cores. The
c7i.8xlarge has 32 vCPUs (AVX-512). The L40S ran in a g6e.xlarge, whose 4 vCPUs only do the setup
(wakes, the treecode's clusters, the preconditioner's layout): the treecode's interaction lists,
GMRES and its preconditioner run on the GPU. Most of a first solve there is that setup. On Linux,
glibc's huge pages (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1` in the environment) cut the TLB misses
of the CPU treecode's scattered reads, which tell at the largest sizes: the 328,700-panel wing's
repeat solve on the c7i then takes 2,389 ms instead of 2,810.

Panels near a target are integrated exactly, and from 10 panel radii on act as points. Distant
clusters act through a treecode (Cartesian Taylor expansions of order 4, opening angle 0.4) from
6,000 panels on every backend, so that they all solve the same discrete problem (which costs no
speed even on an L40S, whose direct sums are the fastest: with them a 20,480-panel sphere's repeat
solve takes 3.7 ms against 2.0, a 12,476-panel wing's 9.5 against 6.7), and an operator
application grows as n log n instead of n². At 128,636 panels one takes 4.4 ms on the M4 Max GPU (59 ms with
direct sums), 1.8 ms on the L40S (16.9 ms) and 22 ms on the c7i; at 801,596 panels, 12 ms on the
L40S (481 ms). A preconditioner keeps GMRES short: the 128,636-panel wing takes 116 iterations
without it. It is restricted additive Schwarz: clusters of up to 256 panels, each with the panels
within one panel size of it (up to 384 in all), as dense blocks that the GPU, or the CPU's cores,
assemble, factor and solve. Where their factors would not fit in memory, a near-field incomplete
LU takes their place.
The default backend, `auto`, picks a GPU from 5,000 panels. Sweeps with fixed wakes cost at most
three solves (six with body rotation) however many conditions they hold. The benchmarks are in
[`bench/`](bench).

Velocities at field points (`velocity_at`) go through the treecode at any mesh size: the points
sorted along a Z-curve, each group of 32 walking the tree together. A million points in a box a
body length beyond the body on every side, in milliseconds, the better of two runs
([`bench/flow_times.cpp`](bench/flow_times.cpp)); with direct sums the M4 Max GPU took 221 ms about
the 20,480-panel sphere and 1,350 ms about the 128,636-panel wing, and the L40S 102 ms and 437 ms.
The RMS error against exact integrals of every panel is 2e-6 of the freestream speed about the
wings and at most 1.4e-4 about the spheres. NVIDIA GPUs sort the points themselves.

| Case | Panels | M4 Max, CPU | M4 Max, GPU | c7i.8xlarge, CPU | L40S, GPU |
|---|---:|---:|---:|---:|---:|
| Sphere | 20,480 | 29 | 7 | 57 | 18 |
| Sphere | 81,920 | 35 | 7 | 66 | 19 |
| Sphere | 327,680 | 55 | 15 | 92 | 24 |
| Wing | 37,244 | 32 | 10 | 56 | 12 |
| Wing | 128,636 | 38 | 14 | 66 | 23 |
| Wing | 328,700 | 56 | 27 | 83 | 29 |

## Large and complex cases

One L40S solves a 21-million-panel wing in 48 s from mesh to forces, and a 6.4-million-panel
aircraft and the gradient of its lift in 42 s; memory, about 3 GB per million panels, is the
limit. Cases with many bodies (1,600 buildings, 49 wings), tight slots and NASA's Common Research
Model from its CAD solve too. The aircraft's lift settles to four digits as the mesh refines; the
Common Research Model's still rises by 1.5% at the last step, to 8.7 million panels. What does not
hold is a wake that runs into, through or along a surface, or a mesh fault such as a trailing edge
the solver does not find: the answer is wrong, and often nothing says so. Times, memory and every
case are in [`docs/scaling.md`](docs/scaling.md).

## Accuracy

Sphere against the exact solution: Cp RMS error 0.0067, 0.0029 and 0.0014 at 1,280, 5,120 and
20,480 panels, first order in panel size as expected of constant panels. A NACA 0012 wing of aspect
ratio 6 (4,220 panels) has a lift slope of 4.48 per radian; Helmbold's equation gives 4.53.

Near a thin, sharp trailing edge the two surfaces are closer than a panel's size, and zero potential
inside (the Dirichlet condition) gives both surfaces' panels nearly the same equation. The jump in
potential between them, which carries the lift, would then depend on how their triangles line up: a
NACA 2412 wing's lift differed by 10-20% between three ways of splitting its quads (along the same
diagonal on both surfaces, along crossing ones, at random). Panels within three vertex steps of a
trailing edge, along its surfaces, take zero normal velocity instead, as a vortex lattice's do,
which sets the jump directly. The lifts then differ by 3.1% at 1,628 panels, 1.5% at 19,516 and
0.8% at 154,876. That condition in turn hardly sees what the two surfaces share, so on an unlucky
mesh of a thin edge a solve could converge to nonsense; it is therefore added to the potential
inside, summed with the neighbours'. Over 24 random meshes of a 4% thick wing (2,732 panels) the
lift's standard deviation is 1.3%.

The CPU and GPU backends evaluate kernels in float and accumulate in double (or float-float). They
hold each panel's vertices relative to its centroid and each point as two floats, so their accuracy
does not depend on where the mesh is, and recompute in double the rare pairs that float cannot
resolve. Their operators agree with the double-precision reference to 2e-5 or better. Solved Cp
differs from the reference by 4e-5 RMS and at most 3e-4 on a 2,396-panel wing. On NACA 0004, 0012
and 2412 wings of 16,600 panels, whose surfaces come within 1e-5 chord of each other at the trailing
edge, the lift is within 0.12% of the reference's with direct sums. The treecode at its default
`tree_theta=0.4` adds to that on fine meshes of thin wings: the 0004 wing's lift is about 0.4% low,
and the 0012's and 2412's, swept 30 degrees or not, within 0.17%. `tree_theta=0.25` cuts that about
ninefold for about 40% more time on CPUs and 36-55% on the M4 Max GPU: a 32,396-panel 0004 wing's
lift, 0.36% low at 0.4, is 0.04% low, and a 0012 wing's 0.007% (0.04% at 0.4). The command line and
MCP tools set it with `--accuracy high` (`accuracy="high"`). `tree_theta=0` turns the treecode off,
which is slower still and, with panels beyond `far_field` radii summed as points, less accurate
(0.08% low). The far-field approximation (10 panel radii by default) changes sphere Cp by at most
7e-4. A thin sheet's condition takes the kernels' derivatives, whose approximations are less
accurate, and its operator amplifies smooth errors such as lift's, so
sheets get exact kernels out to twice the far-field radius and a treecode 0.6 times as coarse: a
20,480-panel plate's lift slope is then within 0.05% of exact integrals (0.5% without). The kernels,
their float forms and the expansions are described in [`docs/kernels.md`](docs/kernels.md).

## Gradients and design optimization

potflow differentiates its outputs with respect to the mesh's vertices and the flow conditions by a
discrete adjoint: build an objective from a solve's outputs (lift, drag, moments, pressures, the
velocity at points in the flow), and one adjoint solve, about as long as the solve, gives its
derivatives with respect to every vertex, the freestream, the rotation, the reference point, the
density and the Mach number, however many design variables there are. They are exact for the
problem as discretized: on the double-precision reference backend they match finite differences of
solves to 1e-6, and the CPU backend's agree with those to 2e-4.

```python
grads = potflow.coefficient_gradients(solver, result, reference_area=6.0, which=("CL", "CDi"))
grads["CL"].vertices                     # dCL/d(vertex), (n, 3); grads["CDi"].velocity, ...
g = solver.gradient(result, potflow.Cotangents(cp=weights))   # any objective's: dJ/d(outputs)
```

Results include the induced drag from the wakes' far field (the Trefftz plane, `induced_drag`
and CDi), the drag to optimize on lifting bodies: on practical meshes it is much nearer its
converged value than the pressure force along the freestream. `potflow.torch.Flow` and
`potflow.jax.Flow` make the solve a differentiable function for autograd (JAX under `jit`, `grad`,
`jacrev` and `vmap`), `potflow.ffd.FFD` gives smooth design variables (a lattice of control points
morphing the mesh), and `potflow sensitivity` (the MCP tool `shape_sensitivity`) reports
coefficients' derivatives and writes their surface sensitivities for ParaView.
[`examples/optimize`](examples/optimize) twists a wing for least induced drag at fixed lift with
SciPy or PyTorch, in 6-9 solves, and its loading becomes elliptic. A gradient costs 1.3-2.2 times
a first solve on the M4 Max CPU at 10,000-40,000 panels; on its GPU wings' and plates' cost
1.2-1.4 times (spheres', whose solves take 3 or 4 iterations, 1.5-1.8); on an L40S 0.7-1.0 times. A
design step (`Solver.moved`) solves and differentiates as a new solver for the moved mesh would,
bit for bit, so a design's gradient does not depend on the designs before it. The method, what it
holds fixed, its accuracy and costs are in [`docs/gradients.md`](docs/gradients.md).

## Reproducibility

With the same build on the same machine, solves, flow fields and gradients repeat bit for bit on
the CPU, reference and Metal backends, on any number of threads and whatever the solver did
before. Other platforms, compilers and instruction sets solve the same discrete problem and agree
to float rounding (lift to about 1e-6); other backends, or less memory (where the host's ILU
replaces the block preconditioner), agree within the solves' tolerance. `potflow.build_info()`,
`Stats.backend` and `Stats.preconditioner` record what a result needs to be reproduced, and the
CLI's and MCP tools' results include them. What repeats, what agrees to what, and why:
[`docs/reproducibility.md`](docs/reproducibility.md).

## C++

```cmake
add_subdirectory(potflow)
target_link_libraries(app PRIVATE potflow::core)
```

```cpp
#include "potflow/solver.hpp"
potflow::Solver solver(potflow::read_mesh("wing.stl"));
potflow::Result r = solver.solve({.velocity = {30, 0, 2}});
```

Build and test: `cmake -B build && cmake --build build && build/tests/potflow_tests`.

## Research

The survey we made before writing potflow is in [`docs/research`](docs/research): formulations and
existing panel codes, the kernels' floating-point behaviour, fast summation and preconditioning,
GPU and CPU hardware, and packaging, with every source. It says where the solver went another way,
to help anyone extending potflow or building their own.

## License

Apache-2.0. See [LICENSE](LICENSE).
