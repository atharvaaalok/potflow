# Gallery

Seven cases that show what potflow computes and how to look at it: a sphere (against the exact
solution), a light aircraft, a quadcopter, an Ahmed body (the standard simplified car), a city
block, a cube and a table on the floor. `run.py` meshes and solves them and writes the results;
`render.py` draws the pictures.

```sh
pip install gmsh pyvista matplotlib    # besides potflow; or: pip install -r requirements.txt
python run.py                          # all cases, under a minute on an M4 Max; or: python run.py aircraft
python render.py                       # the pictures, output/<case>/*.png
```

| Case | Panels | Shows |
|---|---:|---|
| `sphere` | 20,480 | Cp on the surface and in the centre plane; Cp against the exact solution |
| `aircraft` | 81,558 | Cp on the upper and lower surfaces at 4° (CL 0.55); the trailing vortices behind it |
| `quadcopter` | 33,968 | Cp in forward flight; streamlines through the airframe |
| `ahmed` | 50,846 | Cp; pressure and streamlines in the centre plane |
| `buildings` | 49,730 | Wind pressure on the buildings; wind speed at pedestrian height |
| `box` | 19,830 | Cp; pressure and streamlines in the centre plane |
| `table` | 36,914 | Cp; flow over and under the top |

`cad_export.py` exports the aircraft as a CAD program would write its STL (OpenCASCADE's
tessellation of the same solid, at standard and fine settings), solves both and draws the coarser
beside gmsh's mesh: CL 0.25 and -3.4 against 0.55, with 24% and 11% of the surface in oversized
panels, which `potflow` warns of above 5%. It needs `pip install cadquery-ocp` and `run.py aircraft`
first, and writes `output/aircraft_cad/`.

`gradients.py` computes, for every case, the gradient of its lift coefficient with respect to every
vertex of its mesh (one adjoint solve), checks it against finite differences along a smooth random
deformation, and draws its size per unit area on the surface (`output/<case>/gradient.png`), and
for the aircraft, its outward part across the wing against thin-airfoil theory
(`gradient_section.png`). Bodies on the ground are solved alone above a symmetry plane, so that CL
is their own lift. About four minutes on an M4 Max: the pictures integrate every panel pair exactly
(see the script's notes); `python gradients.py --draw` redraws them from the files it wrote.

## What each case writes

`output/<case>/`:

- `surface.vtp`: the body's panels with `cp`, `velocity` and `potential` per panel.
- `flow.vti`: a uniform grid around the body with `velocity`, `speed`, `cp` and `inside` (1 inside a
  body, where the velocity is set to zero) per point. The freestream speed is 1, so `speed` is the
  ratio to it and `cp = 1 - speed^2`.
- `ground.vti` (buildings only): the wind 2 m above the ground, every metre.
- `mesh.stl`, `summary.json` (panels, iterations, timings, forces).
- From `gradients.py`: `gradient.vtp` (per vertex: `dCL_dx`, `dCL_dx_area`, `dCL_dn`) and
  `gradient.json` (CL, timings, the finite-difference check).

The flow fields come from `Solver.velocity_at(points, result)`, which evaluates the solved panels
anywhere in the flow (73 billion panel-point pairs a second on the M4 Max GPU).

## Viewing results in ParaView

Every file above opens in ParaView (tested with 5.13.3) with File > Open:

- `surface.vtp`: colour by `cp`.
- `flow.vti`: Slice, or Stream Tracer with `velocity` as the vectors; Threshold on `inside` = 0 hides
  the inside of the body.

`paraview_case.py` sets up a case like the gallery's pictures, with the same colour scale and a rake
of streamlines:

```sh
POTFLOW_CASE=aircraft /Applications/ParaView-5.13.3.app/Contents/MacOS/paraview --script=paraview_case.py
POTFLOW_CASE=aircraft POTFLOW_SCREENSHOT=aircraft.png \
    /Applications/ParaView-5.13.3.app/Contents/bin/pvbatch paraview_case.py   # no window, to a PNG
```

For your own meshes, `potflow solve wing.stl --alpha 4 --out wing.vtp` writes the same surface file
from the command line; in Python, `potflow.write_vtp` writes it and `solver.velocity_at` gives the
flow anywhere (see `run.py`).

## Reading the pictures

One colour scale throughout: grey where Cp = 0 (the freestream's pressure), red up to stagnation
(Cp = 1), blue for suction, which is where the flow runs faster than the freestream. Each picture's
bar shows how far its blue arm reaches; stronger suction saturates.

What the physics leaves out:

- **No viscosity.** The flow never separates: there is no wake behind the cube, the Ahmed body's
  slant or the buildings, and pressure recovers fully at the back. Drag on these bluff bodies is
  not meaningful.
- **Sharp edges.** The velocity of potential flow is infinite at a convex sharp edge, so suction
  peaks there (the cube, the buildings' corners) and grows as the panels shrink.
- **The ground** is the mirror image of the body below z = 0: for the four cases on the floor the
  mesh is the body plus its image, and the pictures show the half above the ground.
- **Wakes** are flat sheets shed from the trailing edges along a fixed direction. The aircraft's are
  shed along its body axis: straight along the freestream, the wing's would run into the tailplane.
- **Wing roots.** The wakes of the aircraft's wing and tails meet the fuselage along the lines their
  planes cut on it, so the wing's lift carries across the fuselage and the trailing vortices leave
  from the wing tips only.
