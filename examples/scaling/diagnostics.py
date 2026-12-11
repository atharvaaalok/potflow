"""Checks the solver does not make itself: where the wakes go, and how close they pass to surfaces.

trailing_edges finds the edges a mesh sheds wakes from with the solver's own rules
(src/core/geometry.cpp: the faces' normals at least `angle` apart, a convex edge that does not run
with the flow, both faces upstream of it). Each wake is a straight strip from its edge along the
wake direction. wake_clearance follows each strip downstream and measures the least distance from
it to the surface, in units of the panels there: a wake that runs into a tailplane, a flap or a
wing behind it comes within a panel of that surface or goes through it.
"""
from __future__ import annotations

import math

import numpy as np


def face_geometry(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    n = n / np.where(area2 > 0, area2, 1)[:, None]
    size = np.maximum.reduce([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                              np.linalg.norm(a - c, axis=1)])
    return (a + b + c) / 3, n, 0.5 * area2, size


def _edge_pairs(f):
    """Each edge shared by exactly two faces: its vertices (a, b) as the first face walks it, and
    the two faces."""
    m = len(f)
    a = f.reshape(-1)
    b = f[:, [1, 2, 0]].reshape(-1)
    face = np.repeat(np.arange(m), 3)
    key = np.minimum(a, b).astype(np.int64) * (int(f.max()) + 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    k = key[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    counts = np.diff(np.r_[starts, len(k)])
    two = starts[counts == 2]
    i1, i2 = order[two], order[two + 1]
    return a[i1], b[i1], face[i1], face[i2]


def trailing_edges(v, f, direction, angle: float = 135.0):
    """The trailing edges' end points, (k, 2, 3), in the solver's own order of rules."""
    v, f = np.asarray(v, float), np.asarray(f)
    centroid, normal, _, _ = face_geometry(v, f)
    ia, ib, f1, f2 = _edge_pairs(f)
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    n1, n2 = normal[f1], normal[f2]
    keep = np.einsum("ij,ij->i", n1, n2) <= math.cos(math.radians(angle))
    a, b = v[ia], v[ib]
    mid = 0.5 * (a + b)
    keep &= np.einsum("ij,ij->i", n1, centroid[f2] - mid) <= 0  # convex
    t = b - a
    t /= np.linalg.norm(t, axis=1)[:, None]
    td = t @ d
    keep &= np.abs(td) <= 0.95  # not a chine
    across = d[None] - t * td[:, None]
    keep &= np.einsum("ij,ij->i", centroid[f1] - mid, across) < 0
    keep &= np.einsum("ij,ij->i", centroid[f2] - mid, across) < 0
    return np.stack([a[keep], b[keep]], axis=1), f1[keep]


def wake_clearance(v, f, direction, edges, edge_faces, length: float | None = None,
                   samples: int = 48):
    """For each trailing edge: the least distance from its wake strip's centre line, beyond the
    first three panels behind the edge, to the surface (face centroids), and that distance in
    panels of the face found there. Returns (distance, in_panels, nearest face), each per edge."""
    from scipy.spatial import cKDTree

    v, f = np.asarray(v, float), np.asarray(f)
    centroid, _, _, size = face_geometry(v, f)
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    if length is None:
        length = float(np.ptp(v @ d)) * 1.5
    tree = cKDTree(centroid)
    mid = edges.mean(axis=1)
    h = size[edge_faces]
    # Steps along the wake: from 3 panels behind the edge, growing geometrically to `length`.
    s = np.geomspace(1.0, max(length / (3 * h.min()), 2.0), samples)
    t = 3 * h[:, None] * s[None, :]
    t = np.minimum(t, length)
    pts = mid[:, None, :] + t[..., None] * d[None, None, :]
    dist, face = tree.query(pts.reshape(-1, 3))
    dist = dist.reshape(t.shape)
    face = face.reshape(t.shape)
    j = dist.argmin(axis=1)
    rows = np.arange(len(edges))
    nearest = face[rows, j]
    best = dist[rows, j]
    return best, best / size[nearest], nearest


def summarize_clearance(v, f, bodies, direction, angle=135.0):
    """Counts of wakes passing within 1 and 3 panels of a surface, and the closest one, with the
    bodies they come from and pass."""
    edges, ef = trailing_edges(v, f, direction, angle)
    if len(edges) == 0:
        return dict(edges=0)
    dist, panels, nearest = wake_clearance(v, f, direction, edges, ef)
    k = int(np.argmin(panels))
    return dict(edges=int(len(edges)), within_1_panel=int((panels < 1).sum()),
                within_3_panels=int((panels < 3).sum()), min_panels=float(panels[k]),
                min_distance=float(dist[k]), from_body=int(bodies[ef[k]]),
                near_body=int(bodies[nearest[k]]))


def body_loads(v, f, bodies, cp, reference_area):
    """Per body: its pressure force coefficient (sum of -cp n dA / S)."""
    _, n, area, _ = face_geometry(np.asarray(v, float), np.asarray(f))
    force = -(np.asarray(cp)[:, None] * n * area[:, None])
    out = np.zeros((int(bodies.max()) + 1, 3))
    np.add.at(out, bodies, force)
    return out / reference_area
