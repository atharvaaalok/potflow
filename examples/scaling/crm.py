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
     the solver finds sharp trailing edges and sheds wakes from them. The surfaces beside follow
     within BLEND of the weld: both sides move alike toward each other, which keeps the camber (on
     which the lift depends) and leaves an open wedge at the edge, not a cusp the solver cannot
     resolve. Any face the closing turns over is collapsed;
  4. turn the faces outward (the half model is open on its centre plane, so repair cannot).
The closed edges' normals turn by 152 degrees or more at every level, past the solver's
trailing_edge_angle (135).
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
BLEND = 150.0  # mm: how far from a trailing edge its closing reaches
ROOT_STRIPS = (((25000, -1, 3000), (37100, 3100, 4950)), ((56700, -1, 6100), (62400, 1900, 6950)))


def _within(box, lo, hi) -> bool:
    return all(box[i] >= lo[i] for i in range(3)) and all(box[i + 3] <= hi[i] for i in range(3))


def _drop(gmsh, boxes) -> list[int]:
    out = [s for _, s in gmsh.model.getEntities(2)
           if any(_within(gmsh.model.getBoundingBox(2, s), lo, hi) for lo, hi in boxes)]
    gmsh.model.occ.remove([(2, s) for s in out], recursive=True)
    gmsh.model.occ.synchronize()
    return out


def _normals(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return np.cross(b - a, c - a)


def _merge(f, to):
    """Faces after moving each node to node to[node], and which they were: without those that
    shrink to an edge, or that end up on the same three nodes as another, a fold of no thickness
    (both copies go)."""
    while np.any(to[to] != to):
        to = to[to]
    f = to[f]
    kept = np.flatnonzero((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0]))
    merged = np.zeros(len(to), bool)
    merged[to[to != np.arange(len(to))]] = True
    at = np.flatnonzero(merged[f[kept]].any(1))  # only merging makes copies: these can be some
    _, inverse, count = np.unique(np.sort(f[kept[at]], axis=1), axis=0, return_inverse=True,
                                  return_counts=True)
    kept = np.delete(kept, at[count[inverse.reshape(-1)] > 1])
    return f[kept], kept


def _on_corner(f, n, faces):
    """Which of these faces lie at a sharp corner: the most their normals turn to a neighbour's
    across an edge is 45 to 135 degrees. A fold turns back, by 155 or more, or lies level with
    neighbours that are folded too."""
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    near = np.flatnonzero(np.isin(f, f[faces]).sum(1) >= 2)
    turn = [(n[near[np.isin(f[near], f[i]).sum(1) == 2]] @ n[i]).min() for i in faces]
    return np.abs(turn) < 0.7


def _unfold(v, f, was=None):
    """Collapses the shortest edge of each folded face to its midpoint, until none is folded: one
    that faces against the faces around its corners or, given the faces' normals before a move,
    one that the move turned over. (The first test must spare sharp corners, such as a blunt
    tip's, where a sound face can fail it: collapsing one makes the next fail, and the tail's tip
    was eaten away. Once the edges are sharp, it takes sound faces for folded.)
    Changes v; returns the faces and how many were folded."""
    count = 0
    for _ in range(20):
        n = _normals(v, f)
        if was is None:
            around = np.stack([np.bincount(f.reshape(-1), np.repeat(x, 3), len(v))
                               for x in n.T], axis=1)
            bad = np.flatnonzero(np.einsum("ij,ij->i", n, around[f].sum(1)) < 0)
            bad = bad[~_on_corner(f, n, bad)] if len(bad) else bad
        else:
            bad = np.flatnonzero(np.einsum("ij,ij->i", n, was) < 0)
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
        f, kept = _merge(f, to)
        was = None if was is None else was[kept]
    else:
        raise RuntimeError(f"{len(bad)} faces stay folded, at {v[f[bad[0]]].mean(0)} mm")
    return f, count


def _curves(gmsh, surface: int) -> list[int]:
    return sorted({abs(c) for _, c in gmsh.model.getBoundary([(2, surface)], oriented=False)})


def _triangulate(refine: float, say):
    """gmsh's nodes (mm) and triangles, the bases' left out, and what _close needs to know of them:
    per base, its upper and lower edge's nodes, in pairs along the span, and its other nodes; the
    nodes of the surfaces above the bases, and below; and each sliver's nodes."""
    import gmsh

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
            bases[s].sort(key=lambda c: -gmsh.model.occ.getCenterOfMass(1, c)[2])  # upper first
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

    def on(surface):
        return index[gmsh.model.mesh.getNodes(2, surface, True)[0].astype(np.int64)]

    strips, sides = [], ([], [])
    for s, curves in bases.items():
        edges = []
        for curve, side in zip(curves, sides):
            side += [on(a) for a in gmsh.model.getAdjacencies(1, curve)[0]
                     if a not in bases and a not in slivers]
            edges.append(index[gmsh.model.mesh.getNodes(1, curve, True)[0].astype(np.int64)])
        axis = np.linalg.svd(v[edges[0]] - v[edges[0]].mean(0), full_matrices=False)[2][0]
        u, w = (e[np.argsort(v[e] @ axis)] for e in edges)
        assert len(u) == len(w), (s, len(u), len(w))
        strips.append((u, w, np.setdiff1d(on(s), np.r_[u, w])))
    faces = [index[gmsh.model.mesh.getElements(2, s)[2][0].astype(np.int64)].reshape(-1, 3)
             for _, s in gmsh.model.getEntities(2) if s not in bases and s not in slivers]
    out = (v, np.concatenate(faces), strips, [np.unique(np.concatenate(x)) for x in sides],
           [on(s) for s in slivers])
    gmsh.finalize()
    return out


def _closing_moves(v, strips, sides):
    """How far each node goes as the bases close. Each edge's nodes go to the weld, midway to the
    other edge. A node of the surface beside it, d from the edge, goes (1 - d / BLEND)^2 of the way
    the edge does at the point nearest it. The nodes between the two sides (on a tip's cap) or
    past them (on the fuselage) go between what the nearest nodes of either side do, by their
    distances to them."""
    points, ways = ([], []), ([], [])  # along each side's edges, every 2 mm
    for u, w, _ in strips:
        mid = 0.5 * (v[u] + v[w])
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
        at = np.linspace(0.0, s[-1], math.ceil(s[-1] / 2.0) + 1)
        for e, p, way in zip((u, w), points, ways):
            p.append(np.stack([np.interp(at, s, x) for x in v[e].T], axis=1))
            way.append(np.stack([np.interp(at, s, x) for x in (mid - v[e]).T], axis=1))
    move = np.zeros_like(v)
    both = np.intersect1d(*sides)
    beside = []
    for side, p, way in zip(sides, points, ways):
        side = np.setdiff1d(side, both)
        d, k = cKDTree(np.concatenate(p)).query(
            v[side], distance_upper_bound=BLEND, workers=-1)
        near = np.isfinite(d)
        side, d, k = side[near], d[near], k[near]
        move[side] = (1 - d[:, None] / BLEND) ** 2 * np.concatenate(way)[k]
        beside.append(side)
    rest = np.setdiff1d(np.arange(len(v)), np.concatenate(beside))
    (du, ku), (dw, kw) = (cKDTree(v[b]).query(v[rest], distance_upper_bound=2 * BLEND,
                                                 workers=-1)
                          for b in beside)
    near = np.flatnonzero((np.minimum(du, dw) < BLEND) & np.isfinite(du) & np.isfinite(dw))
    rest, du, dw = rest[near], du[near, None], dw[near, None]
    move[rest] = (1 - np.minimum(du, dw) / BLEND) / (du + dw) * (
        dw * move[beside[0][ku[near]]] + du * move[beside[1][kw[near]]])
    return move


def _close(v, f, strips, sides, slivers, say):
    """Welds each base's two edges, drops the base and the slivers at its ends, and undoes folds:
    gmsh's own (on the fairing ahead of the wing's root) and any the closing makes, at a tip."""
    f, before = _unfold(v, f)
    was = _normals(v, f)
    v = v + _closing_moves(v, strips, sides)
    target = np.arange(len(v))
    for u, w, rest in strips:
        target[w] = u
        for r in rest:  # the base's other nodes (on its ends, and inside it): the nearest weld
            target[r] = u[np.argmin(np.linalg.norm(v[u] - v[r], axis=1))]
    # A sliver's nodes go to the weld beside it, or, further out, pair up with one another.
    welds = np.unique(target[target != np.arange(len(v))])
    for nodes in slivers:
        for r in nodes:
            near = welds[np.argmin(np.linalg.norm(v[welds] - v[r], axis=1))]
            if target[r] == r and np.linalg.norm(v[near] - v[r]) < 30.0:
                target[r] = near
        for i, r in enumerate(nodes):
            for q in nodes[i + 1:]:
                if target[r] == r and target[q] == q and np.linalg.norm(v[r] - v[q]) < 20.0:
                    v[r] = 0.5 * (v[r] + v[q])
                    target[q] = r
    # Where the wing tip's two halves fan out from the weld's two ends, they now hold the same
    # triangles twice.
    f, kept = _merge(f, target)
    f, after = _unfold(v, f, was[kept])
    say(f"trailing edges closed: {len(strips)} bases, {len(slivers)} slivers; folded faces"
        f" collapsed: {before} of gmsh's, {after} of the closing's")
    return v, f


def mesh(refine: float, log=None):
    """(vertices in metres, faces, bodies, reference) of the CRM at a level: about refine^2 times
    level 1's panels. Sizes follow the surfaces' curvature (20 refine points per turn), between
    4 mm / refine and 400 mm / refine; trailing edges have a node every 200 mm / refine."""
    import potflow

    say = log or (lambda *a: None)
    t = time.perf_counter()
    v, f = _close(*_triangulate(refine, say), say)
    m = potflow.Mesh(v / 1000.0, f.astype(np.uint32))
    report = m.repair()
    v, f = np.array(m.vertices), np.array(m.faces, dtype=np.int64)
    # Outward: the volume the faces enclose with the centre plane, from div(y e_y), is positive.
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    volume = (np.cross(b - a, c - a)[:, 1] * (a + b + c)[:, 1]).sum() / 6
    if volume < 0:
        f = f[:, ::-1].copy()
    say(f"repaired: {report.nonmanifold_edges} nonmanifold edges, {report.boundary_edges} open"
        f" edges, {report.components} piece(s); volume {abs(volume):.1f} m^3"
        f"{' (faces turned outward)' if volume < 0 else ''}; {len(f)} faces;"
        f" {time.perf_counter() - t:.0f} s")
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
