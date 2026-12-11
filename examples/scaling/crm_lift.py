"""The CRM's lift by region against angle of attack, at Mach 0 and 0.5: where its lift curve loses
slope. Writes output/regions/crm-<level>.json.

    python crm_lift.py 4 [backend]

Each condition is one solve; each panel's share of the lift is -Cp (n . lift) area / S. The
regions are boxes in the CRM's frame (metres): the wing outboard of the fuselage's side, the
horizontal tail, the fuselage behind the wing root (where the wing's wake leaves along it), and
the rest of the fuselage.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

import potflow
from diagnostics import face_geometry
from run import OUT, load_mesh

ALPHAS = (-2.0, 0.0, 2.0, 4.0, 6.0)
MACHS = (0.0, 0.5)


def regions(c) -> dict:
    x, y, z = c.T
    out = {"wing": (y > 3.05) & (x < 52), "tail": (x > 54) & (y > 1.2) & (z > 5.6),
           "afterbody": (x > 40) & (x < 54) & (y <= 3.05)}
    out["fuselage, rest"] = ~np.any(list(out.values()), axis=0)
    return out


def main(level: str, backend: str = "cuda") -> None:
    case, _ = load_mesh("crm", level)
    options = dict(case.solver)
    options["symmetry_planes"] = [potflow.Plane(tuple(p), tuple(n))
                                  for p, n in options["symmetry_planes"]]
    options["wake_direction"] = tuple(options["wake_direction"])
    solver = potflow.Solver(potflow.Mesh(case.vertices, case.faces.astype(np.uint32)),
                            backend=backend, **options)
    v, f = np.array(solver.mesh.vertices), np.array(solver.mesh.faces, dtype=np.int64)
    centroid, normal, area, _ = face_geometry(v, f)
    parts = regions(centroid)
    rows = []
    for mach in MACHS:
        for alpha in ALPHAS:
            a = math.radians(alpha)
            r = solver.solve(velocity=(math.cos(a), 0.0, math.sin(a)), mach=mach)
            cp = np.asarray(r.cp)
            lift = -(cp * area * (normal @ np.array([-math.sin(a), 0.0, math.cos(a)])))
            lift /= case.reference["area"]
            for name, m in parts.items():
                rows.append(dict(level=level, mach=mach, alpha=alpha, region=name,
                                 CL=float(lift[m].sum()), cp_min=float(cp[m].min()),
                                 panels=int(m.sum())))
            print(f"Mach {mach} alpha {alpha:+.0f}: CL {lift.sum():.4f} = " + ", ".join(
                f"{n} {lift[m].sum():+.4f}" for n, m in parts.items()), flush=True)
    path = OUT / "regions" / f"crm-{level}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(case=f"crm-{level}", backend=backend, rows=rows), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
