"""Builds the study's meshes once, so every backend solves the same ones.

    python mesh.py aircraft 1 2 4 8      # output/meshes/aircraft-1.npz, ...
    python mesh.py all                   # every level of every ladder (ladder.py's list)

Records each mesh's build time and the builder's peak memory beside it (output/meshes/*.json).
"""
from __future__ import annotations

import json
import resource
import sys
import time

from cases import build
from run import mesh_path, save_mesh


def make(family: str, level: str) -> None:
    path = mesh_path(family, level)
    if path.exists():
        return
    t = time.perf_counter()
    case = build(family, level)
    seconds = time.perf_counter() - t
    save_mesh(case, seconds, path)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10  # KB on Linux
    path.with_suffix(".json").write_text(json.dumps(dict(
        case=case.name, faces=int(len(case.faces)), vertices=int(len(case.vertices)),
        bodies=int(case.bodies.max()) + 1, seconds=seconds, peak_mb=peak)))
    print(f"{case.name:>22} {len(case.faces):>10} faces {seconds:8.1f} s", flush=True)


def main(args: list[str]) -> None:
    if args == ["all"]:
        from ladder import LADDERS, SMALL

        for family, level in [r for ladder in LADDERS.values() for r in ladder["runs"]] + SMALL:
            make(family, level)
        return
    family, levels = args[0], args[1:]
    for level in levels:
        make(family, level)


if __name__ == "__main__":
    main(sys.argv[1:])
