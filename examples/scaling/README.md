# Scaling study

How long large and complex cases take, how much memory they need, and whether their answers
hold. The results are in [`docs/scaling.md`](../../docs/scaling.md).

```sh
pip install gmsh pyvista scipy nvidia-ml-py   # beside potflow; nvidia-ml-py on NVIDIA GPUs only
pip install gmsh==4.15.2            # for the CRM: gmsh 5.0.0 stops at one of its surfaces
python fetch.py                     # NASA's CRM as STEP, into output/cad
python mesh.py all                  # every mesh, into output/meshes
python ladder.py cuda all           # every ladder on the GPU (cpu, metal, reference likewise)
python crm_lift.py 4 cuda           # the CRM's lift by region
python report.py                    # output/results.json, tables.md, docs/scaling/*.svg
python render.py                    # pictures, from runs made with run.py --save
python pipeline.py run aircraft 11.3     # the gallery's steps on one case, timed, on the CPU
python pipeline.py render aircraft 11.3  # its pictures, in a process of their own
python pipeline.py table                 # the table of every case timed so far
```

| File | What it does |
|---|---|
| `cases.py` | The cases: sphere, wing, aircraft, high-lift, tandem pair, formation, city, CRM |
| `crm.py` | Meshes NASA's Common Research Model from its CAD, and closes its blunt trailing edges |
| `mesh.py` | Builds each mesh once, so every backend solves the same one |
| `run.py` | One case, one size, one backend, in a process of its own: times and memory per stage |
| `ladder.py` | Each case at growing sizes until one fails |
| `diagnostics.py` | Where the wakes go and how close they pass to surfaces |
| `crm_lift.py` | The CRM's lift by region against angle of attack |
| `report.py` | The tables and charts, from the runs' records only |
| `render.py` | The pictures |
| `pipeline.py` | Every step of the gallery's pipeline, timed: meshing, solving, files, pictures |

Meshes of millions of panels take minutes and tens of GB to build. Every output goes to
`output/`, which git ignores.
