# Scaling: large and complex cases

How big a case can potflow solve, how long does it take, how much memory does it need, and does
the answer hold? Seven families of cases, each refined in steps of about four times the panels
until a machine ran out of memory: a sphere and a wing as baselines, a light aircraft, NASA's
Common Research Model from its published CAD, a high-lift wing with a slotted flap, tandem wings
and formations of up to 49 wings, and a city district of 1,600 buildings. Each ran on an NVIDIA
L40S and on a 32-vCPU c7i ([method](#method)).

**Size is not the limit; wakes are.** One L40S solves a 21-million-panel wing in 48 s from mesh to
forces, a 6.4-million-panel aircraft with its gradient in 42 s, and NASA's Common Research Model
at 8.7 million panels in 40 s. Time grows a little faster than the panels: 2.6 s per million on
the L40S, 19 on the c7i. Memory sets the ceiling, about 2.9 GB per million panels on the GPU, so
the L40S stops between 21 and 26 million panels with an error: CUDA has no smaller preconditioner
to fall back on. The c7i falls back to an incomplete LU and solves 26 million panels in 9 minutes, in 55 GB of its 62. Every case whose
wakes leave the geometry cleanly converged at every size, and the last refinement changed its
lift by 0.04% to 1.5%. The wrong answers left come from the wakes or the mesh: a wake that runs
into, through or along a surface, a trailing edge the solver did not find, or a folded face. The
solve returns finite forces and usually a small residual, and nothing says the answer is wrong.

## Time and memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="scaling/time-dark.svg">
  <img alt="Time from mesh to forces against panels, both machines, log-log" src="scaling/time-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="scaling/memory-dark.svg">
  <img alt="Peak memory against panels, with each machine's capacity" src="scaling/memory-light.svg">
</picture>

- **Memory is the preconditioner.** Its dense blocks of nearby panels take 2.1 to 4.8 KB per
  panel on the GPU and 3.2 to 6.2 KB of the c7i's RAM, from a million panels on (the CRM the
  most). The incomplete LU that replaces them takes
  2.1 KB. A sphere, which needs neither (3 iterations), takes 0.6 KB per panel on the GPU at 21
  million.
- **The ceilings.** The L40S's 45 GB held a 21-million-panel wing (43 GB) and failed at 26
  million: `CUDA memory allocation failed: out of memory`. The c7i swaps its blocks for the
  incomplete LU once they would take a quarter of its RAM (from 16 million panels here), and
  solved the 26-million-panel wing the L40S could not: 533 s from mesh to forces, in 55 GB.
- **CPU against GPU.** The c7i takes 4 to 12 times as long as the L40S on the preconditioned
  cases of a million panels or more, and twice as long on the sphere. Both solve the same discrete
  problem: their lifts agree within 0.09% on every case both solved, the 21-million-panel wing's
  with different preconditioners. On five small cases the L40S's lift is within 0.13% of the
  exact dense backend's (double precision, every panel integrated exactly).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="scaling/stages-dark.svg">
  <img alt="Where the time goes in one solve, by stage" src="scaling/stages-light.svg">
</picture>

**Where the time goes.** Above, the 3.3-million-panel aircraft, each bar one machine's time from
mesh to forces. At millions of panels a quarter to two thirds of the GPU's time is serial host
work before the GPU starts: repairing the mesh and building its wakes. On the 21-million-panel
sphere those take 18 of its 28 s. On the c7i the solve itself dominates.

**From CAD to pictures.** potflow is one step of a run. Below, every step the
[gallery](../examples/gallery) takes, timed on the c7i with potflow on its CPU
([`pipeline.py`](../examples/scaling/pipeline.py)): build the mesh, solve, write the files,
render the pictures. The 82k-panel aircraft is the gallery's own. Seconds, one run each.

| Step | Program | Aircraft, 82k | Aircraft, 6.4M | CRM, 8.8M | Wing, 21.0M |
|---|---|--:|--:|--:|--:|
| Build or import the shapes, fuse them | gmsh (OpenCASCADE) | 2.2 | 2.2 | 49 | — |
| Triangulate | gmsh | 1.0 | 73 | 179 | — |
| Collect the triangles | gmsh, NumPy | <0.1 | 2.1 | 74 | — |
| Build the wing mesh | potflow | — | — | — | 8.4 |
| Write the mesh file (STL) | NumPy | <0.1 | 1.7 | 2.4 | 4.7 |
| Repair, build wakes | potflow | <0.1 | 7.3 | 17 | 15 |
| Solve | potflow | 0.6 | 135 | 199 | 417 |
| Write the surface file | potflow | <0.1 | 1.0 | 1.4 | 3.2 |
| Flow field: find the points inside the body | NumPy | 1.0 | 2.9 | 3.8 | 6.5 |
| Flow field: velocities | potflow | 0.6 | 1.3 | 2.2 | 2.5 |
| Write the flow-field file | PyVista (VTK) | 4.0 | 3.9 | 3.8 | 4.0 |
| Read the files back | PyVista (VTK) | 1.4 | 2.9 | 3.8 | 3.6 |
| Render the 3D views | PyVista (VTK) | 0.9 | 32 | 43 | 32 |
| Lay out the figures | Matplotlib | 2.3 | 26 | 2.1 | 3.4 |
| **Total** | | **14** | **291** | **580** | **500** |
| Meshing | | 23% | 27% | 52% | 2% |
| potflow | | 9% | 49% | 38% | 87% |
| Files and pictures | | 68% | 24% | 10% | 11% |

- **gmsh needs its threads.** It runs on one core unless told otherwise. gmsh 5.0.0 triangulates
  the 6.4-million-panel aircraft in 374 s on one core and in 73 s on all 32 vCPUs, into as many
  panels; 4.15.2 took 700 s and 136 s. The gallery and `crm.py` turn them on.
- **The CRM's CAD takes longer to mesh than to solve:** 49 s to import and fuse the STEP file,
  179 s to triangulate, and 74 s for `crm.py`'s clean-up (closing the trailing edges, collapsing
  folds), against 216 s for repair, wakes and solve. It needs gmsh 4.15.2: 5.0.0 stops at one of
  its surfaces.
- **On the L40S machine meshing takes most of the time.** With potflow on the GPU and gmsh on the
  8 vCPUs, the 6.4-million-panel aircraft takes 177 s, 51% of it meshing and 12% potflow, and the
  CRM 421 s, 75% and 10%.
- **Files and pictures take about 70 s at most.** The flow-field file takes 4 s at every size:
  it holds the grid's 5.6 million points, not the panels. potflow writes the wing's 1.7 GB
  surface in 3 s. The pictures are drawn in software here, without a GPU; the aircraft's 26 s of
  figure layout is one picture that draws its 6.4 million panels as polygons in Matplotlib.

## The cases

### Aircraft: settles as it refines

![The light aircraft at 6.4 million panels](scaling/aircraft.webp)

The gallery's light aircraft (fuselage, swept wing, tail) from 38 thousand to 6.4 million
panels. Lift settles to four digits: 0.5459, 0.5503, 0.5538, 0.5555, 0.5561, 0.5563. At 6.4 million
panels the L40S takes 21 s from mesh to forces and 21 s more for the gradient of lift with
respect to every vertex, in 18 GB; the c7i 141 s and 297 s, in 23 GB.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="scaling/convergence-aircraft-dark.svg">
  <img alt="The aircraft's lift against panels, settling at 0.5563" src="scaling/convergence-aircraft-light.svg">
</picture>

### NASA Common Research Model: real CAD

![The CRM at 3.9 million panels, Mach 0 and 2°, with its wakes](scaling/crm.webp)

NASA's wing, body and horizontal tail from the DPW-4 STEP file, meshed with gmsh at 0.26, 0.99,
3.9 and 8.7 million panels. The CAD's trailing edges are blunt, bases 13 to 36 mm thick, and a
panel method needs them sharp: [`crm.py`](../examples/scaling/crm.py) closes them, both surfaces
moving alike so that the wing keeps its camber, and that closure is where the work was. At 8.7
million panels the L40S takes 40 s from mesh to forces, in 38 GB, and 32 s more for the gradient;
every size and condition converges, in 23 to 56 iterations.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="scaling/crm-dark.svg">
  <img alt="The CRM's lift against angle of attack at Mach 0.5, whole and the wing's share, with Helmbold's slope" src="scaling/crm-light.svg">
</picture>

- **The lift is still rising.** At 2° and Mach 0.5 it is 0.368, 0.386, 0.399 and 0.405 from the
  coarsest mesh to the finest, 1.5% at the last step. A line through the last two against panel
  size points to 0.418. The two machines ran the finest level on meshes built apart (8.73 and 8.79
  million panels); their lifts agree within 0.0003 at every condition.
- **The wing's share is right.** At Mach 0.5 the wing alone has a lift slope of 4.53 per radian,
  against Helmbold–Diederich's 4.76 for its planform; at Mach 0, 4.38 against 4.40.
- **The fuselage under the wing's wake carries smooth pressures,** because the wake stays joined
  to it until it leaves the body. At Mach 0 its Cp there goes no lower than −0.51; at Mach 0.5
  and 6° one panel of 18 cm², on the finest mesh, reaches −1.24.
- **Wakes along the freestream** instead of the body axis change the lift little: at Mach 0 by
  0.4% at 2° and 1.2% at 6°.

### High-lift wing: tight slots solve; a slat's wake does not

![Mid-span slice of the three-element wing at 12°](scaling/highlift.webp)

A main element and a slotted flap, with gaps of 5% down to 0.25% of chord, and from 19 thousand
to 4.7 million panels. Every gap and size converges, in 19 to 95 iterations, and lift rises as
the gap closes. Adding a slat ahead of the main element breaks it: at 4° the slat's wake runs into
the main element, GMRES stops at its 500-iteration limit with CL 7.6, and at 8° it converges to
CL 116. At 12° and 16° the wake clears the main element (above) and the lift is sensible again.

### Tandem wings and formations: a wake through a wing

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="scaling/pair-dark.svg">
  <img alt="The follower's lift against its distance below the leader's wake" src="scaling/pair-light.svg">
</picture>

A follower three chords behind a leader, its top from one chord below the leader's wake plane up
to it, and through it. Below the wake its lift falls smoothly, from 0.34 to 0.24 (0.48 alone), the
same on a mesh four times finer. Once the wake passes through it the follower's lift is 42, then
429, and the solve converges as fast as before.

![The leader's wake through the follower](scaling/pair.webp)

Formations of 25 and 49 wings (a V and a grid, up to 2.4 million panels and 6,272 wake strips)
solve in 16 to 63 iterations, the V's wings with 22% more lift on average than one alone.
Iterations grow with resolution here (23, 39, 63 for the grid), the one family where they grow
that fast.

### City district: 1,600 buildings

![Wind speed 2 m above the ground, at the district's upwind corner](scaling/city.webp)

Up to 1,600 buildings on the ground (a symmetry plane), 11.9 million panels, solve in 11 or 12
iterations at every size: 33 s on the L40S, in 35 GB. The drag is 2e-4 of the uplift,
d'Alembert's zero, as closed bodies without wakes must give. The uplift itself changes by 16%
from 3 to 12 million panels: potential flow's suction at the buildings' sharp roof edges is
singular, and real flow separates there.

## What fails, silently

| Case | What happens | What potflow reports |
|---|---|---|
| Slat ahead of the main element, 4° and 8° | The slat's wake hits the main element: CL 7.6 (500 iterations), 116 | At 4°, a warning that GMRES stopped short (`Result.converged`); at 8° nothing: converged in 51 iterations |
| Follower in the leader's wake plane | CL 42 and 429 | Nothing: converged in 20 iterations |
| An earlier closure in `crm.py`, at 8.8 million panels | Along the closed wing trailing edge the faces met at as little as 127°, under the default 135° test: some of its edges shed no wake, CL 0.382 instead of 0.389 (Mach 0.5, 2°). Today's closure passes the test | Fewer trailing edges in `Stats`, no warning |
| Another earlier closure folded the horizontal tail's tip (3.9 million panels) | CL 142 at Mach 0 and 2°; at Mach 0.5 the limit on Cp hides it (CL 0.354) | Nothing: converged in 66 iterations |
| A 10.5-million-panel wing from `shapes.naca_wing` | Its own repair welds the upper and lower surfaces at the trailing edge (gap 3.4e-7 under the weld tolerance 6.1e-7): CL 0.485 instead of 0.310 | `repair` counts 1,804 non-manifold edges, without a warning |
| 26 million panels on the L40S | Out of GPU memory | An exception: the run is lost |

The two CRM rows were measured with the solver of their day and not since. One more silent failure
was the solver's own, and is fixed: where a trailing edge is thin against its panels, its equations
were nearly singular, and a sound mesh of the CRM (0.26 million panels, Mach 0, 2°) converged to a
lift of −437. It is 0.345 now ([the rows](kernels.md)).

## Proposals

1. **Check wakes against surfaces.** After building wakes, the distance from each strip to every
   panel downstream: one tree query per strip (seconds at millions of panels in
   [`diagnostics.py`](../examples/scaling/diagnostics.py)). Warn when a wake passes within a panel
   of a surface it does not leave from.
2. **Warn about gaps in a trailing edge, and about folds.** A single edge missing from a chain of
   trailing edges, or a face that faces against its neighbours, is almost always a mesh fault: the
   first costs lift, the second makes it arbitrary.
3. **A smaller preconditioner on CUDA.** Fall back to the incomplete LU when the blocks would not
   fit, as the CPU does, instead of failing.
4. **Warn when repair changes topology.** Non-manifold edges after a weld mean the tolerance
   merged what should stay apart; `naca_wing` at fine sizes needs a tighter weld.
5. **Parallel host stages, and their timings in `Stats`.** Repair and wakes are serial and, at 21
   million panels, up to two thirds of the GPU's time to forces.

## Every run

Time from mesh to forces, peak memory (the GPU's on the L40S, RAM on the c7i), iterations
and lift of each run, made by [`report.py`](../examples/scaling/report.py) from the runs'
records. ✗ marks a solve that stopped at its 500-iteration limit.

<details>
<summary>The tables</summary>

#### Sphere

| Case | Panels | L40S s | GPU GB | c7i s | RAM GB | Iterations | CL |
|---|--:|--:|--:|--:|--:|--:|--:|
| sphere-5 | 20,480 | 0.18 | 1.1 | 0.06 | 0.2 | 3 | 0.0000 |
| sphere-7 | 327,680 | 0.50 | 1.2 | 0.70 | 0.7 | 3 | -0.0000 |
| sphere-8 | 1,310,720 | 1.63 | 1.8 | 2.91 | 2.6 | 3 | 0.0000 |
| sphere-9 | 5,242,880 | 6.87 | 3.9 | 12.8 | 9.2 | 3 | -0.0000 |
| sphere-10 | 20,971,520 | 28.5 | 12.5 | 53.7 | 39.0 | 3 | -0.0000 |

#### Wing

| Case | Panels | L40S s | GPU GB | c7i s | RAM GB | Iterations | CL |
|---|--:|--:|--:|--:|--:|--:|--:|
| wing-1 | 328,700 | 0.71 | 2.0 | 3.24 | 1.4 | 27 | 0.3135 |
| wing-2 | 1,312,762 | 2.51 | 4.6 | 14.6 | 5.2 | 30 | 0.3130 |
| wing-3 | 5,246,956 | 11.0 | 14.6 | 76.5 | 19.9 | 37 | 0.3113 |
| wing-4 | 10,489,804 | 22.0 | 23.9 | 158 | 33.1 | 38 | 0.3101 |
| wing-4.5 | 16,060,260 | 36.5 | 39.8 | 321 | 33.4 | 46 | 0.3116 |
| wing-5 | 20,967,252 | 47.7 | 43.3 | 436 | 44.2 | 49 | 0.3081 |
| wing-5.5 | 26,210,020 | out of memory | – | 533 | 54.8 | 50 | 0.3106 |

#### Light aircraft

| Case | Panels | L40S s | GPU GB | c7i s | RAM GB | Iterations | CL |
|---|--:|--:|--:|--:|--:|--:|--:|
| aircraft-0.6 | 38,004 | 0.24 | 1.2 | 0.34 | 0.3 | 26 | 0.5459 |
| aircraft-1 | 81,638 | 0.33 | 1.4 | 0.71 | 0.4 | 28 | 0.5503 |
| aircraft-2 | 255,898 | 0.68 | 1.8 | 3.20 | 1.1 | 36 | 0.5538 |
| aircraft-4 | 885,950 | 2.12 | 3.5 | 11.9 | 3.4 | 36 | 0.5555 |
| aircraft-8 | 3,272,176 | 9.30 | 9.6 | 59.9 | 12.2 | 46 | 0.5561 |
| aircraft-11.3 | 6,374,428 | 20.6 | 17.6 | 141 | 22.7 | 55 | 0.5563 |

#### NASA Common Research Model

| Case | Panels | L40S s | GPU GB | c7i s | RAM GB | Iterations | CL, Mach 0.5 |
|---|--:|--:|--:|--:|--:|--:|--:|
| crm-1 | 255,727 | 0.89 | 2.2 | 2.77 | 1.7 | 23 | 0.3678 |
| crm-2 | 986,997 | 3.39 | 5.5 | 13.5 | 6.3 | 27 | 0.3860 |
| crm-4 | 3,938,721 | 15.4 | 18.9 | 73.3 | 24.5 | 34 | 0.3992 |
| crm-6 | 8,731,788 | 39.6 | 37.5 | 207 | 57.5 | 45 | 0.4052 |

Of crm-6's 57.5 GB of RAM, 7.3 are left from meshing, which ran in the same process.

#### High-lift wing

| Case | Panels | L40S s | GPU GB | c7i s | RAM GB | Iterations | CL |
|---|--:|--:|--:|--:|--:|--:|--:|
| highlift-1 | 18,712 | 0.19 | 1.2 | 0.12 | 0.3 | 19 | 2.9689 |
| highlift-2 | 74,296 | 0.30 | 1.3 | 0.70 | 0.5 | 29 | 2.9776 |
| highlift-3 | 296,056 | 0.77 | 2.0 | 5.37 | 1.4 | 49 | 2.9818 |
| highlift-4 | 1,181,944 | 3.01 | 4.4 | 28.0 | 4.8 | 66 | 2.9819 |
| highlift-5 | 4,723,184 | 14.5 | 13.7 | 180 | 18.5 | 95 | 2.9848 |

#### Formation of wings

| Case | Panels | L40S s | GPU GB | c7i s | RAM GB | Iterations | CL |
|---|--:|--:|--:|--:|--:|--:|--:|
| formation-25-1 | 79,100 | 0.28 | 1.3 | 0.40 | 0.4 | 16 | 0.5792 |
| formation-49-1 | 155,036 | 0.44 | 1.5 | 1.58 | 0.8 | 23 | 0.4643 |
| formation-25-2 | 311,900 | 0.66 | 1.9 | 2.44 | 1.2 | 22 | 0.5853 |
| formation-49-2 | 611,324 | 1.53 | 2.9 | 10.1 | 2.6 | 39 | 0.4711 |
| formation-25-3 | 1,238,300 | 2.57 | 4.5 | 14.8 | 5.0 | 34 | 0.5897 |
| formation-49-3 | 2,427,068 | 7.20 | 8.2 | 72.4 | 10.3 | 63 | 0.4758 |

#### City district

| Case | Panels | L40S s | GPU GB | c7i s | RAM GB | Iterations | CL |
|---|--:|--:|--:|--:|--:|--:|--:|
| city-5-a | 11,544 | 0.18 | 1.1 | 0.11 | 0.3 | 12 | 0.4194 |
| city-10-b | 185,520 | 0.57 | 1.6 | 1.64 | 1.2 | 12 | 0.4160 |
| city-20-b | 744,720 | 1.91 | 3.2 | 7.49 | 3.9 | 12 | 0.3863 |
| city-40-b | 2,974,080 | 7.84 | 9.6 | 32.7 | 14.9 | 12 | 0.3686 |
| city-40-c | 11,918,592 | 33.5 | 34.7 | 137 | 40.2 | 11 | 0.4265 |

#### High-lift wing: gap sweep, and a slat

| Elements | Gap, % chord | Panels | Most iterations | CL at 4° | CL at 8° | CL at 12° | CL at 16° |
|---|--:|--:|--:|--:|--:|--:|--:|
| main, flap | 5 | 74,296 | 28 | 2.112 | 2.470 | 2.820 | 3.162 |
| main, flap | 2 | 74,296 | 29 | 2.218 | 2.580 | 2.935 | 3.280 |
| main, flap | 1 | 74,296 | 29 | 2.257 | 2.621 | 2.978 | 3.325 |
| main, flap | 0.5 | 74,296 | 30 | 2.278 | 2.643 | 3.000 | 3.349 |
| main, flap | 0.25 | 74,296 | 37 | 2.288 | 2.654 | 3.012 | 3.361 |
| slat, main, flap | 1 | 99,060 | 500 ✗ | 7.638 | 116.075 | 3.060 | 3.440 |

#### Tandem wings: wake offset sweep

| Follower's top below the wake, chords | Panels | Iterations | Leader's CL | Follower's CL |
|--:|--:|--:|--:|--:|
| -0.04 | 24,952 | 22 | 2.597 | 429.188 |
| -0.02 | 24,952 | 20 | 0.903 | 42.309 |
| 0 | 24,952 | 19 | 0.492 | 0.241 |
| 0 | 99,064 | 25 | 0.495 | 0.247 |
| 0.01 | 24,952 | 19 | 0.492 | 0.243 |
| 0.02 | 24,952 | 19 | 0.492 | 0.245 |
| 0.02 | 6,328 | 14 | 0.488 | 0.240 |
| 0.02 | 99,064 | 25 | 0.496 | 0.247 |
| 0.05 | 24,952 | 18 | 0.493 | 0.250 |
| 0.1 | 24,952 | 18 | 0.494 | 0.258 |
| 0.1 | 6,328 | 14 | 0.489 | 0.255 |
| 0.1 | 99,064 | 25 | 0.497 | 0.259 |
| 0.2 | 24,952 | 18 | 0.496 | 0.272 |
| 0.5 | 24,952 | 18 | 0.499 | 0.306 |
| 1 | 24,952 | 17 | 0.500 | 0.344 |

</details>

## Method

- **Machines** (AWS): a g6e.2xlarge (NVIDIA L40S, 46,068 MiB; 8 vCPUs, 64 GB) and a
  c7i.8xlarge (32 vCPUs, AVX-512, 64 GB), both Ubuntu, potflow at `d49f720`, Release builds.
  The CRM's runs, and its steps from CAD to pictures, are from `5f6fe04`, which cures the rows at
  thin trailing edges and closes the CRM's without losing its camber; `crm.py`'s test for folds
  has changed since, and was rerun at 1 million panels only. Rerun on the L40S with `5f6fe04`, the
  other families with trailing edges keep their speed and memory, and their lift within 0.17%
  where the wakes are clean.
- **Timed through the Python API**, one run per process: `Solver(mesh)` (repair), `prepare`
  (geometry and wakes), a first `solve` (setup and GMRES), a repeat at twice the speed (GMRES
  alone), `velocity_at` on a million points, and the gradient. Time to forces is repair, geometry
  and the first solve. Peak memory: the process's RSS, and NVML's used memory sampled every
  10 ms.
- **Outside potflow** ([`pipeline.py`](../examples/scaling/pipeline.py)): another c7i.8xlarge,
  potflow's CPU backend (the same solver as `d49f720`), the gallery's own steps and drawing code,
  one run per case. gmsh's triangulation is timed inside the mesh builders; pictures are drawn
  off screen, in software. The aircraft with gmsh 5.0.0, the CRM with 4.15.2, both on every core;
  the L40S machine's figures are from the same script with potflow on CUDA.
- **Defaults throughout**: tolerance 1e-6, at most 500 iterations, treecode θ = 0.4. A run is
  converged when it took fewer than 500 iterations and reached the tolerance.
- **Reproduce**: [`examples/scaling`](../examples/scaling) (`fetch.py`, `mesh.py`, `run.py`,
  `ladder.py`, `crm_lift.py`, `report.py`, `render.py`, `pipeline.py`).
