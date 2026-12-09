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
| `aircraft` | 81,558 | Cp on the upper and lower surfaces at 4° (CL 0.39); the trailing vortices behind it |
| `quadcopter` | 33,968 | Cp in forward flight; streamlines through the airframe |
| `ahmed` | 50,846 | Cp; pressure and streamlines in the centre plane |
| `buildings` | 49,730 | Wind pressure on the buildings; wind speed at pedestrian height |
| `box` | 19,830 | Cp; pressure and streamlines in the centre plane |
| `table` | 36,914 | Cp; flow over and under the top |

## What each case writes

`output/<case>/`:

- `surface.vtp`: the body's panels with `cp`, `velocity` and `potential` per panel.
- `flow.vti`: a uniform grid around the body with `velocity`, `speed`, `cp` and `inside` (1 inside a
  body, where the velocity is set to zero) per point. The freestream speed is 1, so `speed` is the
  ratio to it and `cp = 1 - speed^2`.
- `ground.vti` (buildings only): the wind 2 m above the ground, every metre.
- `mesh.stl`, `summary.json` (panels, iterations, timings, forces).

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
- **Wing roots.** Wakes are not yet joined to the bodies they leave. Where a wing meets the fuselage,
  its wake's inner edge runs along the fuselage and puts a vortex on its surface: the dark streaks
  behind the wing and tail roots of the aircraft, and the pair of vortices beside the fuselage in
  its cross-flow picture. Elsewhere the solution is unaffected, but those panels' Cp is wrong.
