"""Runs one case at one level on one backend, in a process of its own, and writes what it measured.

    python run.py aircraft 4 cuda                   # output/runs/aircraft-4-cuda.json
    python run.py aircraft 4 cpu --gradient --save  # also a gradient, and the surface and field

Each stage is timed through the public API: Solver() repairs the mesh, prepare() finds the wakes
and thin sheets, the first solve sets up the backend (panel data, treecode, lists, preconditioner)
and solves, a repeat solve at twice the speed solves again, then the remaining conditions,
velocity_at on the case's plane of a million points, and optionally a gradient of CL. A sampler
thread reads the process's resident memory and the GPU's used memory every 10 ms, so each stage
has its own peak. Failures (out of memory, exceptions) are written too, with the stage they hit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

import potflow
from cases import HERE, Case, build, plane_points
from diagnostics import body_loads, summarize_clearance

OUT = HERE / "output"
PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def mesh_path(family: str, level: str) -> Path:
    return OUT / "meshes" / f"{family}-{level}.npz"


def save_mesh(case: Case, seconds: float, path: Path) -> None:
    meta = dict(family=case.family, level=case.level, solver=case.solver,
                conditions=case.conditions, reference=case.reference, field=case.field,
                info=case.info, mesh_seconds=seconds)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, vertices=case.vertices, faces=case.faces.astype(np.uint32),
             bodies=case.bodies.astype(np.int32), meta=json.dumps(meta))


def load_mesh(family: str, level: str) -> tuple[Case, float]:
    """The case's mesh as mesh.py wrote it (built here if it has not)."""
    path = mesh_path(family, level)
    if not path.exists():
        t0 = time.perf_counter()
        case = build(family, level)
        save_mesh(case, time.perf_counter() - t0, path)
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    case = Case(meta["family"], meta["level"], z["vertices"], z["faces"], z["bodies"],
                meta["solver"], meta["conditions"], meta["reference"], meta["field"],
                meta["info"])
    return case, meta["mesh_seconds"]


class Sampler(threading.Thread):
    """Peak resident memory and GPU memory per stage, sampled every 10 ms."""

    def __init__(self):
        super().__init__(daemon=True)
        self.gpu = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nv = pynvml
        except Exception:  # no NVIDIA GPU or no pynvml
            pass
        self.gpu_base = self._gpu_used()
        self.host = self.gpu_mem = 0
        self.stages = {}
        self.stop = False
        self.lock = threading.Lock()

    def _rss(self) -> int:
        try:
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * PAGE
        except OSError:  # macOS: the peak so far
            import resource

            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    def _gpu_used(self) -> int:
        if self.gpu is None:
            return 0
        return int(self._nv.nvmlDeviceGetMemoryInfo(self.gpu).used)

    def run(self):
        while not self.stop:
            rss, gpu = self._rss(), self._gpu_used()
            with self.lock:
                self.host = max(self.host, rss)
                self.gpu_mem = max(self.gpu_mem, gpu)
            time.sleep(0.01)

    def mark(self, stage: str) -> None:
        """Ends a stage: records its peaks and starts the next one's from now."""
        rss, gpu = self._rss(), self._gpu_used()
        with self.lock:
            self.stages[stage] = dict(
                host_mb=max(self.host, rss) / 2**20,
                gpu_mb=max(self.gpu_mem, gpu) / 2**20 if self.gpu is not None else None)
            self.host, self.gpu_mem = rss, gpu


def machine() -> dict:
    info = dict(host=platform.node(), cpu=platform.processor() or platform.machine(),
                cores=os.cpu_count(), build=potflow.build_info())
    try:
        with open("/proc/cpuinfo") as f:
            info["cpu"] = next(line.split(":", 1)[1].strip() for line in f
                               if line.startswith("model name"))
        with open("/proc/meminfo") as f:
            info["memory_gb"] = int(f.readline().split()[1]) / 2**20
    except (OSError, StopIteration):
        pass
    try:
        info["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        info["gpu"] = None
    try:
        info["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                                        capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    stamp = HERE.parent.parent / "COMMIT"  # a copy of the repo without .git
    if not info.get("commit") and stamp.exists():
        info["commit"] = stamp.read_text().strip()
    return info


def _conditions(c: dict) -> dict:
    return dict(velocity=tuple(c["velocity"]), mach=c.get("mach", 0.0))


def _result(r, case: Case, centroid, bodies) -> dict:
    ref = case.reference
    c = potflow.coefficients(r, ref["area"], ref["length"])
    cp = np.asarray(r.cp)
    low = int(cp.argmin())
    return dict(velocity=list(r.conditions.velocity), mach=r.conditions.mach, CL=c["CL"],
                CD=c["CD"], CDi=c["CDi"], CM=list(c["CM"]), CF=list(c["CF"]),
                cp_min=float(cp[low]), cp_min_at=centroid[low].tolist(),
                cp_min_body=int(bodies[low]), cp_max=float(cp.max()),
                cp_p01=float(np.percentile(cp, 0.1)), iterations=r.iterations,
                residual=r.residual, supersonic=r.supersonic_fraction,
                cp_sha1=hashlib.sha1(cp.tobytes()).hexdigest())


def run(family: str, level: str, backend: str, gradient: bool, save: bool,
        theta: float | None, freestream_wakes: bool = False) -> dict:
    case, mesh_seconds = load_mesh(family, level)
    out = dict(case=case.name, family=family, level=level, backend_requested=backend,
               machine=machine(), info=case.info, faces=int(len(case.faces)),
               mesh_seconds=mesh_seconds, status="running", times={}, memory={})
    sampler = Sampler()
    sampler.start()
    stage = "setup"
    times = out["times"]
    options = dict(case.solver)
    options["symmetry_planes"] = [potflow.Plane(tuple(p), tuple(n))
                                  for p, n in options.get("symmetry_planes", [])]
    if freestream_wakes:  # each condition's wakes along its own freestream
        options.pop("wake_direction", None)
    if "wake_direction" in options:
        options["wake_direction"] = tuple(options["wake_direction"])
    if theta is not None:
        options["tree_theta"] = theta
    try:
        mesh = potflow.Mesh(np.ascontiguousarray(case.vertices),
                            np.ascontiguousarray(case.faces, dtype=np.uint32))
        sampler.mark("load")

        stage = "repair"
        t = time.perf_counter()
        solver = potflow.Solver(mesh, backend=backend, **options)
        times["repair"] = time.perf_counter() - t
        sampler.mark(stage)

        c0 = _conditions(case.conditions[0])
        stage = "geometry"
        t = time.perf_counter()
        solver.prepare(c0["velocity"])
        times["geometry"] = time.perf_counter() - t
        sampler.mark(stage)
        s = solver.stats
        out["stats"] = dict(panels=s.panels, wake_strips=s.wake_strips,
                            trailing_edges=s.trailing_edges, sheet_panels=s.sheet_panels,
                            hole_edges=s.hole_edges, oversized_area=s.oversized_area,
                            repair=dict(welded=s.repair.welded_vertices,
                                        removed=s.repair.removed_faces,
                                        flipped=s.repair.flipped_faces,
                                        boundary_edges=s.repair.boundary_edges,
                                        nonmanifold_edges=s.repair.nonmanifold_edges,
                                        components=s.repair.components))

        stage = "first"
        t = time.perf_counter()
        r1 = solver.solve(**c0)
        times["first"] = time.perf_counter() - t
        sampler.mark(stage)
        out["backend"] = solver.stats.backend
        out["preconditioner"] = solver.stats.preconditioner

        stage = "repeat"
        t = time.perf_counter()
        r2 = solver.solve(velocity=tuple(2 * x for x in c0["velocity"]), mach=c0["mach"])
        times["repeat"] = time.perf_counter() - t
        sampler.mark(stage)

        stage = "field"
        points = plane_points(case.field)
        t = time.perf_counter()
        velocity = solver.velocity_at(points, r1)
        times["field"] = time.perf_counter() - t
        times["field_points"] = len(points)
        sampler.mark(stage)

        if gradient:
            stage = "gradient"
            ref = case.reference
            t = time.perf_counter()
            g = potflow.coefficient_gradients(solver, r1, ref["area"], ref["length"], ("CL",))
            times["gradient"] = time.perf_counter() - t
            sampler.mark(stage)
            gv = np.asarray(g["CL"].vertices)
            out["gradient"] = dict(iterations=g["CL"].iterations, residual=g["CL"].residual,
                                   norm=float(np.linalg.norm(gv)),
                                   sum=list(map(float, gv.sum(axis=0))))

        # The other conditions last: with wakes along the freestream each rebuilds the problem.
        sweep = []
        rest = [_conditions(c) for c in case.conditions[1:]]
        if rest:
            stage = "sweep"
            t = time.perf_counter()
            if "wake_direction" in options or not options.get("wakes", True):
                sweep = solver.solve_all([potflow.Conditions(**c) for c in rest])
            else:
                sweep = [solver.solve(**c) for c in rest]
            times["sweep"] = time.perf_counter() - t
            times["sweep_conditions"] = len(rest)
            sampler.mark(stage)

        # Checks of the solution, outside the timed stages.
        sv, sf = np.array(solver.mesh.vertices), np.array(solver.mesh.faces)
        centroid = sv[sf].mean(axis=1)
        bodies = components(sv, sf)
        out["bodies"] = int(bodies.max()) + 1
        out["results"] = [_result(r, case, centroid, bodies)
                          for r in [r1, r2, *sweep]]
        out["body_CF"] = [body_loads(sv, sf, bodies, r.cp, case.reference["area"]).tolist()
                          for r in [r1, *sweep]]
        if options.get("wakes", True):
            fixed = options.get("wake_direction")
            dirs = [fixed] if fixed else [r.conditions.velocity for r in [r1, *sweep]]
            out["clearance"] = [summarize_clearance(sv, sf, bodies, d) for d in dirs]
        if save:
            dst = OUT / "surfaces" / f"{case.name}-{backend}.npz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, vertices=sv.astype(np.float32), faces=sf,
                                cp=np.asarray(r1.cp, np.float32), bodies=bodies,
                                field=velocity.astype(np.float32),
                                points_shape=case.field["counts"],
                                velocity=np.asarray(c0["velocity"]))
        out["status"] = "ok"
    except BaseException as e:  # noqa: BLE001 - every failure is a result
        out["status"] = "error"
        out["failed_stage"] = stage
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc().splitlines()[-6:]
        sampler.mark(stage)
    finally:
        sampler.stop = True
    out["memory"] = sampler.stages
    out["peak_host_mb"] = max((m["host_mb"] for m in sampler.stages.values()), default=None)
    gpus = [m["gpu_mb"] for m in sampler.stages.values() if m["gpu_mb"] is not None]
    out["peak_gpu_mb"] = max(gpus) if gpus else None
    out["gpu_base_mb"] = sampler.gpu_base / 2**20 if sampler.gpu is not None else None
    return out


def components(v, f) -> np.ndarray:
    """Each face's connected piece (faces joined through their edges' vertices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    f = np.asarray(f, dtype=np.int64)
    a, b = f.reshape(-1), f[:, [1, 2, 0]].reshape(-1)
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(len(v), len(v)))
    _, label = connected_components(g, directed=False)
    return label[f[:, 0]].astype(np.int32)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("family")
    p.add_argument("level")
    p.add_argument("backend", choices=["cpu", "cuda", "metal", "reference", "auto"])
    p.add_argument("--gradient", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--theta", type=float)
    p.add_argument("--tag", default="")
    p.add_argument("--freestream-wakes", action="store_true",
                   help="wakes along each condition's freestream, not the case's fixed direction")
    a = p.parse_args()
    t = time.perf_counter()
    out = run(a.family, a.level, a.backend, a.gradient, a.save, a.theta, a.freestream_wakes)
    out["wall_seconds"] = time.perf_counter() - t
    out["tag"] = a.tag
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    suffix = f"-{a.tag}" if a.tag else ""
    dst = OUT / "runs" / f"{a.family}-{a.level}-{a.backend}{suffix}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(f"{out['case']:>22} {a.backend:>9} {out['status']:>6}  "
          f"{out.get('stats', {}).get('panels', 0):>9} panels  "
          + "  ".join(f"{k} {v:.2f}" for k, v in out["times"].items() if isinstance(v, float))
          + f"  host {out['peak_host_mb'] or 0:.0f} MB  gpu {out['peak_gpu_mb'] or 0:.0f} MB")
    return 0 if out["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
