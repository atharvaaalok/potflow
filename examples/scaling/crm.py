"""NASA's Common Research Model (wing, body and horizontal tail), meshed with gmsh from the STEP
file fetch.py downloads.

    pip install gmsh==4.15.2    # 5.0.0 stops: "Impossible to mesh periodic surface 10"
    python crm.py 1             # meshes it at level 1 and prints what the mesh holds

The STEP is the full-scale half model (y >= 0) in millimetres, with the nacelle and pylon of the
wind-tunnel model; meshes are in metres. Making it a closed surface takes four steps here:
  1. sew its surfaces at 5 mm, and leave out the nacelle and pylon (the DPW-4 wing-body-tail):
     OpenCASCADE's boolean fragment crashes with them in;
  2. fragment the rest, so that parts meeting share their curves, and drop two strips at the wing
     and tail roots that lie in the fuselage's openings;
  3. close the blunt trailing edges (bases 13-36 mm thick): their two long curves get the same
     nodes along the span, each pair is welded at its midpoint and the base is dropped, so that
     the solver finds sharp trailing edges and sheds wakes from them; the surfaces within BLEND
     of the weld are drawn smoothly toward it, never past its bisector, and any face still
     folded over (facing against the faces around it) is collapsed;
  4. turn the faces outward (the half model is open on its centre plane, so repair cannot).
The closed edges' faces meet at 132 to 136 degrees along the outer wing, so the case sets the
solver's trailing_edge_angle to 130 (cases.crm): at the default 135 the finest mesh loses a few.
Reference quantities are the CRM's: S = 594,720 in^2 (the half model's forces take half of it),
c = 275.8 in, moments about (1325.9, 0, 177.95) in.
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from cases import HERE

STEP = HERE / "output" / "cad" / "crm.stp"
INCH = 0.0254
REFERENCE = dict(area=594720 * INCH**2 / 2, length=275.8 * INCH,
                 point=[1325.9 * INCH, 0.0, 177.95 * INCH])

# Boxes (mm): the nacelle and pylon; the strips at the wing and tail roots.
POD = ((24000, 7500, -1e9), (37000, 12000, 4600))
BLEND = 150.0  # mm: how far upstream of a trailing edge its closing reaches
ROOT_STRIPS = (((25000, -1, 3000), (37100, 3100, 4950)), ((56700, -1, 6100), (62400, 1900, 6950)))


def _within(box, lo, hi) -> bool:
    return all(box[i] >= lo[i] for i in range(3)) and all(box[i + 3] <= hi[i] for i in range(3))


def _drop(gmsh, boxes) -> list[int]:
    out = [s for _, s in gmsh.model.getEntities(2)
           if any(_within(gmsh.model.getBoundingBox(2, s), lo, hi) for lo, hi in boxes)]
    gmsh.model.occ.remove([(2, s) for s in out], recursive=True)
    gmsh.model.occ.synchronize()
    return out


def _folded(v, f):
    """Faces that face against the faces around their corners: a fold."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    normal = np.cross(b - a, c - a)
    around = np.zeros_like(v)
    for i in range(3):
        np.add.at(around, f[:, i], normal)
    return np.flatnonzero(np.einsum("ij,ij->i", normal, around[f].sum(1)) < 0)


def _unfold(v, f):
    """Collapse each folded face's shortest edge to its midpoint, until no face is folded."""
    count = 0
    for _ in range(10):
        bad = _folded(v, f)
        if not len(bad):
            break
        count += len(bad)
        to = np.arange(len(v))
        for i in bad:
            ends = [(f[i, j], f[i, (j + 1) % 3]) for j in range(3)]
            p, q = min(ends, key=lambda e: np.linalg.norm(v[e[0]] - v[e[1]]))
            while to[p] != p:
                p = to[p]
            while to[q] != q:
                q = to[q]
            if p != q:
                v[p] = 0.5 * (v[p] + v[q])
                to[q] = p
        while np.any(to[to] != to):
            to = to[to]
        f = to[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        _, inverse, n = np.unique(np.sort(f, axis=1), axis=0, return_inverse=True,
                                  return_counts=True)
        f = f[n[inverse.reshape(-1)] == 1]
    return v, f, count


def _curves(gmsh, surface: int) -> list[int]:
    return sorted({abs(c) for _, c in gmsh.model.getBoundary([(2, surface)], oriented=False)})


def mesh(refine: float, log=None):
    """(vertices in metres, faces, bodies, reference) of the CRM at a level: about refine^2 times
    level 1's panels. Sizes follow the surfaces' curvature (20 refine points per turn), between
    4 mm / refine and 400 mm / refine; trailing edges have a node every 200 mm / refine."""
    import gmsh

    import potflow

    say = log or (lambda *a: None)
    t = time.perf_counter()
    if gmsh.isInitialized():
        gmsh.finalize()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Geometry.OCCSewFaces", 1)
    gmsh.option.setNumber("Geometry.Tolerance", 5.0)
    gmsh.model.occ.importShapes(str(STEP))
    gmsh.model.occ.synchronize()
    pod = _drop(gmsh, [POD])
    gmsh.model.occ.fragment(gmsh.model.getEntities(2), [])
    gmsh.model.occ.synchronize()
    strips = _drop(gmsh, ROOT_STRIPS)
    say(f"geometry: {len(pod)} nacelle and pylon surfaces left out, {len(strips)} root strips"
        f" dropped, {len(gmsh.model.getEntities(2))} surfaces, {time.perf_counter() - t:.0f} s")

    # The trailing edges' bases: thin strips (under 60 mm across) over a metre long.
    length = {c: gmsh.model.occ.getMass(1, c) for _, c in gmsh.model.getEntities(1)}
    bases, slivers = {}, []
    for _, s in gmsh.model.getEntities(2):
        curves = _curves(gmsh, s)
        longest = max(length[c] for c in curves)
        area = abs(gmsh.model.occ.getMass(2, s))
        if longest > 1000 and area / longest < 60:
            bases[s] = [c for c in curves if length[c] > 0.5 * longest]
            assert len(bases[s]) == 2, (s, curves)
        elif area < 1e4 and longest < 100:
            slivers.append(s)
    # Slivers touching a base (at the wing tip's trailing edge) go with it.
    base_curves = {c for s in bases for c in _curves(gmsh, s)}
    slivers = [s for s in slivers if base_curves & set(_curves(gmsh, s))]
    h_te = 200.0 / refine
    for upper, lower in bases.values():
        n = math.ceil(max(length[upper], length[lower]) / h_te) + 1
        gmsh.model.mesh.setTransfiniteCurve(upper, n)
        gmsh.model.mesh.setTransfiniteCurve(lower, n)
    for c, ell in length.items():
        if ell < 60:
            gmsh.model.mesh.setTransfiniteCurve(c, 2)

    gmsh.option.setNumber("Mesh.MeshSizeMax", 400.0 / refine)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 4.0 / refine)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", max(12, round(20 * refine)))
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.MaxNumThreads2D", 0)
    gmsh.option.setNumber("General.NumThreads", 0)
    gmsh.model.mesh.generate(2)
    say(f"meshed: {time.perf_counter() - t:.0f} s")

    tags, coords, _ = gmsh.model.mesh.getNodes()
    index = np.zeros(int(tags.max()) + 1, dtype=np.int64)
    index[tags.astype(np.int64)] = np.arange(len(tags))
    v = coords.reshape(-1, 3).copy()
    target = np.arange(len(v))
    widest = 0.0
    pairs, across, welded = [], [], []  # per base: welds' midpoints, upper less lower, nodes
    side = np.zeros(len(v))  # +1 on the surfaces above a base, -1 below; 0 unknown, 2 both
    for s, (upper, lower) in bases.items():
        for curve, sign in ((upper, 1), (lower, -1)):
            for surface in gmsh.model.getAdjacencies(1, curve)[0]:
                if surface in bases or surface in slivers:
                    continue
                on = index[gmsh.model.mesh.getNodes(2, surface, True)[0].astype(np.int64)]
                side[on] = np.where((side[on] == 0) | (side[on] == sign), sign, 2)
        u, uc, _ = gmsh.model.mesh.getNodes(1, upper, includeBoundary=True)
        w, wc, _ = gmsh.model.mesh.getNodes(1, lower, includeBoundary=True)
        u, w = index[u.astype(np.int64)], index[w.astype(np.int64)]
        assert len(u) == len(w), (s, len(u), len(w))
        uc, wc = uc.reshape(-1, 3), wc.reshape(-1, 3)
        axis = np.linalg.svd(uc - uc.mean(0), full_matrices=False)[2][0]
        ou, ow = np.argsort(uc @ axis), np.argsort(wc @ axis)
        u, uc, w, wc = u[ou], uc[ou], w[ow], wc[ow]
        widest = max(widest, float(np.linalg.norm(uc - wc, axis=1).max()))
        pairs.append(0.5 * (uc + wc))
        across.append(uc - wc)
        welded.append((u, w))
        target[w] = u
        # The base's other nodes (on its ends, and inside it) go to the nearest weld.
        rest = gmsh.model.mesh.getNodes(2, s, includeBoundary=True)[0]
        for r in np.setdiff1d(index[rest.astype(np.int64)], np.r_[u, w]):
            target[r] = u[np.argmin(np.linalg.norm(v[u] - v[r], axis=1))]
    # The surfaces close over the last BLEND mm before each weld, the move fading smoothly to
    # nothing upstream: moving the weld's nodes alone would tilt the last row of faces by as much
    # as the base is thick against their length, past the solver's 135 degree trailing-edge test
    # once faces are shorter than the base is thick, and each edge that fails it is a hole in the
    # wake.
    mid, across = np.concatenate(pairs), np.concatenate(across)
    d, k = cKDTree(mid).query(v, distance_upper_bound=BLEND)
    near = np.flatnonzero(np.isfinite(d))
    half = 0.5 * np.linalg.norm(across[k[near]], axis=1)
    unit = across[k[near]] / (2 * half)[:, None]
    height = np.einsum("ij,ij->i", v[near] - mid[k[near]], unit)  # above the weld's bisector
    up = side[near]
    unknown = np.abs(up) != 1  # elsewhere (a fuselage, a tip): the side its height says
    up[unknown] = np.sign(height[unknown])
    # Each node moves toward the bisector by half the base's thickness, but never past it: a node
    # nearer than that, on a tip between the two surfaces, would cross the ones beside it and fold
    # the tip over on itself.
    q = d[near] / BLEND
    move = (1 - 3 * q**2 + 2 * q**3) * up * np.clip(up * height, 0.0, half)
    v[near] -= move[:, None] * unit
    for p, (u, w) in zip(pairs, welded):
        v[u] = p
    # A sliver's nodes go to the weld beside it, or, further out, pair up with one another.
    welds = np.unique(target[target != np.arange(len(v))])
    for s in slivers:
        nodes = index[gmsh.model.mesh.getNodes(2, s, includeBoundary=True)[0].astype(np.int64)]
        for r in nodes:
            near = welds[np.argmin(np.linalg.norm(v[welds] - v[r], axis=1))]
            if target[r] == r and np.linalg.norm(v[near] - v[r]) < 30.0:
                target[r] = near
        for i, r in enumerate(nodes):
            for q in nodes[i + 1:]:
                if target[r] == r and target[q] == q and np.linalg.norm(v[r] - v[q]) < 20.0:
                    v[r] = 0.5 * (v[r] + v[q])
                    target[q] = r
    faces = []
    for _, s in gmsh.model.getEntities(2):
        if s not in bases and s not in slivers:
            nodes = gmsh.model.mesh.getElements(2, s)[2][0]
            faces.append(index[nodes.astype(np.int64)].reshape(-1, 3))
    gmsh.finalize()
    f = target[np.concatenate(faces)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    # Where the wing tip's two halves fanned out from the weld's two ends, they now hold the same
    # triangles twice, a fold of no thickness: both copies go.
    _, inverse, count = np.unique(np.sort(f, axis=1), axis=0, return_inverse=True,
                                  return_counts=True)
    folds = count[inverse.reshape(-1)] > 1
    f = f[~folds]
    say(f"trailing edges closed: {len(bases)} bases, {len(slivers)} slivers, node pairs at most"
        f" {widest:.1f} mm apart, {int(folds.sum())} folded faces dropped")

    m = potflow.Mesh(v / 1000.0, f.astype(np.uint32))
    report = m.repair()
    v, f = np.array(m.vertices), np.array(m.faces, dtype=np.int64)
    # Where a tip's cap meets its closed trailing edge a face or two can still fold over.
    v, f, unfolded = _unfold(v, f)
    if unfolded:
        m = potflow.Mesh(v, f.astype(np.uint32))
        report = m.repair()
        v, f = np.array(m.vertices), np.array(m.faces, dtype=np.int64)
    # Outward: the volume the faces enclose with the centre plane, from div(y e_y), is positive.
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    volume = (np.cross(b - a, c - a)[:, 1] * (a + b + c)[:, 1]).sum() / 6
    if volume < 0:
        f = f[:, ::-1].copy()
    folded = len(_folded(v, f))
    say(f"repaired: {report.nonmanifold_edges} nonmanifold edges, {report.boundary_edges} open"
        f" edges, {report.components} piece(s); volume {abs(volume):.1f} m^3"
        f"{' (faces turned outward)' if volume < 0 else ''}; {len(f)} faces; {unfolded} faces"
        f" unfolded, {folded} still folded; {time.perf_counter() - t:.0f} s")
    return v, f, np.zeros(len(f), np.int32), REFERENCE


def field_plane():
    """A crossflow plane 1.3 m behind the horizontal tail: origin, u, v, counts."""
    return (68.0, 0.0, 0.0), (0, 32.0, 0), (0, 0, 14.0), (1600, 700)


if __name__ == "__main__":
    from diagnostics import face_geometry, trailing_edges

    def say(*a):
        print(*a, flush=True)

    v, f, _, _ = mesh(float(sys.argv[1]), say)
    a, b = f.reshape(-1), f[:, [1, 2, 0]].reshape(-1)
    key = np.minimum(a, b) * (len(v) + 1) + np.maximum(a, b)
    u, c = np.unique(key, return_counts=True)
    ea, eb = u[c == 1] // (len(v) + 1), u[c == 1] % (len(v) + 1)
    off = 0.5 * (v[ea, 1] + v[eb, 1]) > 1e-6
    say("open edges off the centre plane:", int(off.sum()), np.round(v[ea[off]][:5], 4).tolist())
    ma, mb = u[c > 2] // (len(v) + 1), u[c > 2] % (len(v) + 1)
    say("edges of more than two faces:", len(ma), np.round(v[ma][:5], 4).tolist())
    e, _ = trailing_edges(v, f, (1, 0, 0))
    say("trailing edges:", len(e), "spanning y", e[:, :, 1].min().round(2) if len(e) else None,
        "to", e[:, :, 1].max().round(2) if len(e) else None)
    _, n, area, size = face_geometry(v, f)
    say("panel size (median, 99th percentile) mm:",
        np.round(1000 * np.percentile(size, [50, 99]), 1))
