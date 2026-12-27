"""The scaling study's cases: each builder makes one case at one level of refinement.

A case is a mesh with what the solver needs to solve it: options, conditions, reference
quantities, a plane of flow-field points, and which body each face belongs to. Families:

    sphere       potflow.shapes.sphere, subdivisions 7-9 (0.33M-5.2M panels)
    wing         the README's NACA 0012 wing of aspect ratio 6, 0.33M-10M panels
    aircraft     the gallery's light aircraft, every mesh size divided by the level
    highlift     slat, main element and flap, level "L" or "L-gap" (gap in % of chord)
    pair         two wings in tandem, the follower "offset" chords below the leader's wake
    formation    "25" wings in a V, or "49" in staggered rows, at a resolution "-1" to "-3"
    city         "k-r": k x k buildings on the ground, r = a, b, c from coarse to fine
    crm          NASA's Common Research Model (see crm.py), every mesh size divided by the level
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import potflow

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "gallery"))  # for geometries.py


@dataclass
class Case:
    family: str
    level: str
    vertices: np.ndarray  # (n, 3)
    faces: np.ndarray  # (m, 3)
    bodies: np.ndarray  # (m,) the body each face belongs to
    solver: dict  # Solver keyword arguments, JSON-able (planes as [point, normal])
    conditions: list  # Conditions keyword arguments; the first is the one timed
    reference: dict  # area, length, point
    field: dict  # a plane of flow-field points: origin, u, v (edge vectors), counts
    info: dict = field(default_factory=dict)  # the case's own parameters

    @property
    def name(self) -> str:
        return f"{self.family}-{self.level}"


def _wind(alpha: float = 0.0, yaw: float = 0.0, speed: float = 1.0):
    a, b = math.radians(alpha), math.radians(yaw)
    return [speed * math.cos(a) * math.cos(b), speed * math.cos(a) * math.sin(b),
            speed * math.sin(a)]


def _plane(origin, u, v, counts=(1000, 1000)):
    return dict(origin=list(map(float, origin)), u=list(map(float, u)), v=list(map(float, v)),
                counts=list(counts))


def plane_points(f: dict) -> np.ndarray:
    """The (n1 * n2, 3) points of a field plane, row by row along u."""
    n1, n2 = f["counts"]
    s = np.linspace(0, 1, n1)
    t = np.linspace(0, 1, n2)
    o, u, v = (np.asarray(f[k], dtype=float) for k in ("origin", "u", "v"))
    return (o + s[None, :, None] * u + t[:, None, None] * v).reshape(-1, 3)


def _join(parts):
    """Concatenates (vertices, faces) parts; returns vertices, faces and each face's part."""
    vs, fs, bs, base = [], [], [], 0
    for i, (v, f) in enumerate(parts):
        vs.append(np.asarray(v, dtype=float))
        fs.append(np.asarray(f, dtype=np.int64) + base)
        bs.append(np.full(len(f), i, dtype=np.int32))
        base += len(v)
    return np.concatenate(vs), np.concatenate(fs), np.concatenate(bs)


def _arrays(mesh):
    return np.array(mesh.vertices, dtype=float), np.array(mesh.faces, dtype=np.int64)


# ---- Baselines --------------------------------------------------------------------------------


def sphere(level: str) -> Case:
    v, f = _arrays(potflow.shapes.sphere(1.0, int(level)))
    return Case("sphere", level, v, f, np.zeros(len(f), np.int32), dict(wakes=False),
                [dict(velocity=_wind())], dict(area=math.pi, length=2.0, point=[0, 0, 0]),
                _plane((-3, 0.0137, -3), (6, 0, 0), (0, 0, 6)))


# Past 1024 chordwise points naca_wing's own repair (its weld tolerance, 1e-7 of the bounding
# box's diagonal) welds the upper and lower surfaces beside the trailing edge: "weld" is that wing
# (10.5M panels), kept to show it; the larger levels add span stations instead.
WING_LEVELS = {"1": (256, 320), "2": (512, 640), "3": (1024, 1280), "4": (1024, 2560),
               "4.5": (1024, 3920), "5": (1024, 5120), "5.5": (1024, 6400),
               "weld": (1448, 1810)}


def wing(level: str) -> Case:
    """The README's wing: NACA 0012, chord 1, span 6, 4 degrees, wakes along the freestream."""
    nc, ns = WING_LEVELS[level]
    v, f = _arrays(potflow.shapes.naca_wing("0012", 1.0, 6.0, nc, ns))
    return Case("wing", level, v, f, np.zeros(len(f), np.int32), dict(),
                [dict(velocity=_wind(4.0))], dict(area=6.0, length=1.0, point=[0.25, 0, 0]),
                _plane((3.0, -4.5, -2.5), (0, 9, 0), (0, 0, 5)), dict(chordwise=nc, spanwise=ns))


# ---- Aircraft -----------------------------------------------------------------------------------


def aircraft(level: str) -> Case:
    """The gallery's light aircraft at 4 degrees, wakes along its body axis (along the freestream
    they would run into the tailplane)."""
    import geometries

    v, f = geometries.aircraft(refine=float(level))
    return Case("aircraft", level, v, f, np.zeros(len(f), np.int32),
                dict(wake_direction=[1.0, 0.0, 0.0]), [dict(velocity=_wind(4.0))],
                dict(area=2 * 6.5 * (2.0 + 0.8) / 2, length=1.4, point=[4.9, 0.0, -0.35]),
                # A crossflow plane behind the tail: the wakes' rolled-up velocity.
                _plane((13.0, -8.5, -3.0), (0, 17, 0), (0, 0, 7), (1250, 800)),
                dict(refine=float(level)))


# ---- High lift: slat, main element, flap -------------------------------------------------------

# (NACA section, chord, rotation in degrees: positive turns the trailing edge down, about the
# leading edge for the flap and the trailing edge for the slat)
SLAT, MAIN, FLAP = ("6409", 0.16, -25.0), ("2412", 1.0, 0.0), ("4412", 0.30, 30.0)
HIGHLIFT_LEVELS = {"1": (48, 64), "2": (96, 128), "3": (192, 256), "4": (384, 512),
                   "5": (768, 1024)}
SPAN = 6.0


def _section(code: str, chord: float, n: int = 200):
    """naca_wing's section (src/core/shapes.cpp: cosine spacing, the closed trailing edge's
    thickness, camber without its small x shift) as a closed polygon of (2n, 2) points (x, z):
    the trailing edge, the lower surface forward, the leading edge, the upper surface aft."""
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    x = 0.5 * (1 - np.cos(np.pi * np.arange(n + 1) / n))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3
                  - 0.1036 * x**4)
    yc = slope = np.zeros_like(x)
    if m > 0 and p > 0:
        front = x < p
        yc = np.where(front, m / p**2 * (2 * p * x - x**2),
                      m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        slope = np.where(front, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    c = np.cos(np.arctan(slope))
    zu, zl = yc + yt * c, yc - yt * c
    zu[-1] = zl[-1] = 0.5 * (zu[-1] + zl[-1])
    zu[0] = zl[0]
    lower = np.c_[x[::-1][:-1], zl[::-1][:-1]]  # TE .. just aft of the LE
    upper = np.c_[x[:-1], zu[:-1]]  # LE .. just ahead of the TE
    return np.concatenate([lower, upper]) * chord


def _turn(p, deg: float, pivot):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    q = np.asarray(p, dtype=float) - pivot
    return np.c_[q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c] + pivot


def _gap(a, b) -> float:
    """The least distance between two closed polygons (0 if they overlap)."""
    from matplotlib.path import Path as P

    if P(a).contains_points(b).any() or P(b).contains_points(a).any():
        return 0.0

    def to_segments(p, q):
        q0, q1 = q, np.roll(q, -1, axis=0)
        d = q1 - q0
        dd = np.maximum((d * d).sum(-1), 1e-30)
        t = np.clip(((p[:, None] - q0[None]) * d[None]).sum(-1) / dd[None], 0, 1)
        return np.linalg.norm(p[:, None] - (q0[None] + t[..., None] * d[None]), axis=-1).min()

    return min(to_segments(a, b), to_segments(b, a))


def _bisect(f, lo, hi, target, steps=60):
    """x in [lo, hi] with f(x) = target, f increasing."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def highlift_layout(gap: float) -> dict:
    """Where the slat and flap go for a gap (fraction of the main element's chord) to the main
    element: each element's rotation and the offset of its pivot, as (x, z)."""
    main = _section(MAIN[0], MAIN[1])
    slat0 = _turn(_section(SLAT[0], SLAT[1]), SLAT[2], np.array([SLAT[1], 0.0]))
    flap0 = _turn(_section(FLAP[0], FLAP[1]), FLAP[2], np.array([0.0, 0.0]))
    # The slat's trailing edge sits over the main element at 5% chord; the flap's leading edge 2%
    # of chord ahead of the main element's trailing edge. Each moves up (slat) or down (flap)
    # until the gap is right.
    slat_te = np.array([0.05, 0.0])

    def slat_at(z):
        return slat0 - np.array([SLAT[1], 0.0]) + slat_te + np.array([0.0, z])

    def flap_at(z):
        return flap0 + np.array([0.98, -z])

    # From a height where the element overlaps the main element (gap 0) away from it.
    zs = _bisect(lambda z: _gap(slat_at(z), main), 0.0, 0.3, gap)
    zf = _bisect(lambda z: _gap(flap_at(z), main), 0.0, 0.3, gap)
    return dict(slat=dict(rotate=SLAT[2], pivot=[SLAT[1], 0.0],
                          shift=(slat_te - [SLAT[1], 0.0] + [0, zs]).tolist()),
                main=dict(rotate=0.0, pivot=[0.0, 0.0], shift=[0.0, 0.0]),
                flap=dict(rotate=FLAP[2], pivot=[0.0, 0.0], shift=[0.98, -zf]),
                gap=gap)


def highlift(level: str) -> Case:
    """A main element and a flap of span 6 (aspect ratio 6 on the main element's chord), a gap
    between them: level "L" (1% of chord) or "L-gap" with the gap in % of chord, and a slat too
    with an "s" at the end ("2-1s"). Wakes run straight along the freestream: the flap sits below
    the main element's wake, but the slat's runs into the main element at any angle of attack
    (its upper surface rises faster behind the slat), as wake_clearance shows."""
    slat = level.endswith("s")
    res, _, gap = level.rstrip("s").partition("-")
    gap = float(gap or 1.0) / 100
    nc, ns = HIGHLIFT_LEVELS[res]
    lay = highlift_layout(gap)
    parts = []
    elements = ((SLAT, "slat", nc // 2),) if slat else ()
    elements += ((MAIN, "main", nc), (FLAP, "flap", nc // 2))
    for (code, chord, _), key, k in elements:
        v, f = _arrays(potflow.shapes.naca_wing(code, chord, SPAN, k, ns))
        e = lay[key]
        xz = _turn(v[:, [0, 2]], e["rotate"], np.array(e["pivot"])) + e["shift"]
        parts.append((np.c_[xz[:, 0], v[:, 1], xz[:, 1]], f))
    v, f, b = _join(parts)
    return Case("highlift", level, v, f, b, dict(),
                [dict(velocity=_wind(a)) for a in (12.0, 4.0, 8.0, 16.0)],
                dict(area=SPAN * 1.0, length=1.0, point=[0.25, 0, 0]),
                _plane((-0.4, 0.0123, -0.6), (2.0, 0, 0), (0, 0, 1.0)),
                dict(gap=gap, chordwise=nc, spanwise=ns, layout=lay,
                     elements=[key for _, key, _ in elements]))


# ---- Many wings ---------------------------------------------------------------------------------

WING_SECTION = "2412"
FORMATION_RES = {"1": (24, 32), "2": (48, 64), "3": (96, 128)}


def _upper(code: str) -> float:
    """The highest point of a section of unit chord above its chord line."""
    return float(_section(code, 1.0)[:, 1].max())


def pair(level: str) -> Case:
    """Two wings in tandem, 3 chords apart; the follower `level` chords below the leader's wake
    (a plane through the leader's trailing edge along x), negative to put the wake through it.
    Optional "-r" resolution suffix (as FORMATION_RES; default 2)."""
    off, _, res = level.partition("~")
    nc, ns = FORMATION_RES[res or "2"]
    offset = math.inf if off == "solo" else float(off)  # "solo": the leader alone
    top = _upper(WING_SECTION)
    parts = []
    for x, z in ((0.0, 0.0), (3.0, -(offset + top)))[: 1 if off == "solo" else 2]:
        v, f = _arrays(potflow.shapes.naca_wing(WING_SECTION, 1.0, SPAN, nc, ns))
        parts.append((v + [x, 0.0, z], f))
    v, f, b = _join(parts)
    return Case("pair", level, v, f, b, dict(wake_direction=[1.0, 0.0, 0.0]),
                [dict(velocity=_wind(4.0))], dict(area=SPAN, length=1.0, point=[0.25, 0, 0]),
                _plane((-1.0, 0.0123, -1.0), (6.0, 0, 0), (0, 0, 1.6)),
                dict(offset=None if off == "solo" else offset, chordwise=nc, spanwise=ns))


def formation_layout(n: int):
    """(x, y, z) of each wing: 25 in a V (the leader at the apex), 49 in seven staggered rows of
    seven. Rows are 3 chords apart and 0.25 chords lower each, so every wake passes over the
    wings behind it. In the V each rank overlaps the one ahead by 10% of the span."""
    step = SPAN * 0.9
    if n == 25:
        spots = [(0.0, 0.0, 0)]
        for rank in range(1, 13):
            spots += [(3.0 * rank, side * step * rank, rank) for side in (-1, 1)]
    elif n == 49:
        row = SPAN * 1.1  # 10% of the span between neighbours in a row; rows staggered
        spots = [(3.0 * r, row * (c - 3) + (row / 2 if r % 2 else 0.0), r)
                 for r in range(7) for c in range(7)]
    else:
        raise ValueError("formation: 25 or 49 wings")
    return [(x, y, -0.25 * rank) for x, y, rank in spots]


def formation(level: str) -> Case:
    count, _, res = level.partition("-")
    nc, ns = FORMATION_RES[res or "2"]
    spots = formation_layout(int(count))
    base = _arrays(potflow.shapes.naca_wing(WING_SECTION, 1.0, SPAN, nc, ns))
    v, f, b = _join([(base[0] + p, base[1]) for p in spots])
    xs, ys = v[:, 0], v[:, 1]
    return Case("formation", level, v, f, b, dict(wake_direction=[1.0, 0.0, 0.0]),
                [dict(velocity=_wind(4.0))],
                dict(area=SPAN * len(spots), length=1.0, point=[0.25, 0, 0]),
                # A horizontal plane just above the wings: the upwash the followers fly in.
                _plane((xs.min() - 3, ys.min() - 3, 0.3), (np.ptp(xs) + 9, 0, 0),
                       (0, np.ptp(ys) + 6, 0)),
                dict(wings=len(spots), spots=spots, chordwise=nc, spanwise=ns))


# ---- City district ------------------------------------------------------------------------------

CITY_RES = {"a": (6, 8), "b": (12, 16), "c": (24, 32)}


def _cosine(n: int) -> np.ndarray:
    """n + 1 points from 0 to 1, closer together at both ends."""
    return 0.5 * (1 - np.cos(np.pi * np.arange(n + 1) / n))


def _grid_faces(rows: int, cols: int, base: int, closed: bool = False):
    """Triangles of a (rows + 1) x (cols + 1) vertex grid (cols + 1 wraps to 0 when closed)."""
    w = cols if closed else cols + 1
    i, j = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    a = base + i * w + j
    b = base + i * w + (j + 1) % w
    c, d = b + w, a + w
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                           np.stack([a, c, d], -1).reshape(-1, 3)])


def block(cx, cy, wx, wy, h, side, levels):
    """A rectangular building standing on z = 0: four walls and a flat roof, no floor (the ground
    plane closes it). Panels are smaller toward edges and corners."""
    s, z = _cosine(side), h * _cosine(levels)
    x0, y0 = cx - wx / 2, cy - wy / 2
    ring = np.concatenate([
        np.c_[x0 + wx * s[:-1], np.full(side, y0)],
        np.c_[np.full(side, x0 + wx), y0 + wy * s[:-1]],
        np.c_[x0 + wx * s[::-1][:-1], np.full(side, y0 + wy)],
        np.c_[np.full(side, x0), y0 + wy * s[::-1][:-1]],
    ])
    n = len(ring)
    walls = np.concatenate([np.c_[ring, np.full(n, zz)] for zz in z])
    faces = [_grid_faces(levels, n, 0, closed=True)]
    gx, gy = np.meshgrid(x0 + wx * s, y0 + wy * s, indexing="ij")
    roof = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, h)]
    faces.append(_grid_faces(side, side, len(walls)))
    v = np.concatenate([walls, roof])
    return _weld_outward(v, np.concatenate(faces), (cx, cy, h / 2))


def tower(cx, cy, r, h, side, levels):
    """A cylindrical building of radius r on z = 0, roof of concentric rings, no floor."""
    nt = 4 * side
    t = 2 * np.pi * np.arange(nt) / nt
    z = h * _cosine(levels)
    walls = np.concatenate([np.c_[cx + r * np.cos(t), cy + r * np.sin(t), np.full(nt, zz)]
                            for zz in z])
    faces = [_grid_faces(levels, nt, 0, closed=True)]
    rings = max(side // 2, 1)
    radii = r * np.sin(0.5 * np.pi * np.arange(rings, 0, -1) / rings)  # outer ring first
    roof = [np.c_[cx + q * np.cos(t), cy + q * np.sin(t), np.full(nt, h)] for q in radii[1:]]
    base = len(walls) - nt  # the top ring of the walls is the roof's outer ring
    roof_v = np.concatenate(roof + [[[cx, cy, h]]]) if roof else np.array([[cx, cy, h]])
    v = np.concatenate([walls, roof_v])
    rows = len(roof)
    if rows:
        faces.append(_ring_faces(base, len(walls), rows, nt))
    centre = len(v) - 1
    last = len(walls) + (rows - 1) * nt if rows else base
    j = np.arange(nt)
    faces.append(np.c_[last + j, last + (j + 1) % nt, np.full(nt, centre)])
    return _weld_outward(v, np.concatenate(faces), (cx, cy, h / 2))


def _ring_faces(outer: int, first: int, rows: int, nt: int):
    """Triangles between the outer ring (starting at index outer) and rows inner rings (the first
    starting at index first, each nt vertices)."""
    starts = [outer] + [first + k * nt for k in range(rows)]
    j = np.arange(nt)
    out = []
    for a0, b0 in zip(starts, starts[1:]):
        a, b = a0 + j, a0 + (j + 1) % nt
        c, d = b0 + (j + 1) % nt, b0 + j
        out += [np.c_[a, b, c], np.c_[a, c, d]]
    return np.concatenate(out)


def _weld_outward(v, f, centre):
    """Merges repeated vertices and turns every face away from the (convex) building's centre."""
    v, inverse = np.unique(np.round(v, 9), axis=0, return_inverse=True)
    f = inverse.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = np.einsum("ij,ij->i", n, v[f].mean(axis=1) - np.asarray(centre)) < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    return v, f


PITCH, STREET = 40.0, 14.0  # city blocks: one building per 40 m square, streets 14 m wide


def city_layout(k: int, seed: int = 7):
    """k x k buildings: 85% rectangular blocks with lognormal heights (median 18 m), 15% round
    towers up to 150 m, all on 40 m plots with 14 m streets."""
    rng = np.random.default_rng(seed)
    room = PITCH - STREET
    out = []
    for i in range(k):
        for j in range(k):
            cx, cy = (i - (k - 1) / 2) * PITCH, (j - (k - 1) / 2) * PITCH
            if rng.random() < 0.15:
                r = rng.uniform(0.3, 0.5) * room
                out.append(dict(kind="tower", cx=cx, cy=cy, r=r,
                                h=float(min(rng.lognormal(math.log(60), 0.5), 150))))
            else:
                wx, wy = rng.uniform(0.55, 1.0, 2) * room
                out.append(dict(kind="block", cx=cx, cy=cy, wx=wx, wy=wy,
                                h=float(min(rng.lognormal(math.log(18), 0.5), 90))))
    return out


def city(level: str) -> Case:
    k, _, res = level.partition("-")
    k = int(k)
    side, levels = CITY_RES[res or "b"]
    plan = city_layout(k)
    parts = []
    for p in plan:
        if p["kind"] == "block":
            parts.append(block(p["cx"], p["cy"], p["wx"], p["wy"], p["h"], side, levels))
        else:
            parts.append(tower(p["cx"], p["cy"], p["r"], p["h"], side, levels))
    v, f, b = _join(parts)
    half = k * PITCH / 2 + 60
    frontal = sum(p["h"] * (p["wx"] if p["kind"] == "block" else 2 * p["r"]) for p in plan)
    return Case("city", level, v, f, b,
                dict(wakes=False, symmetry_planes=[[[0, 0, 0], [0, 0, 1]]]),
                [dict(velocity=_wind(0.0, 20.0))],
                dict(area=frontal, length=PITCH, point=[0, 0, 0]),
                # Pedestrian level: 2 m above the ground.
                _plane((-half, -half, 2.0), (2 * half, 0, 0), (0, 2 * half, 0)),
                dict(buildings=len(plan), plan=plan, side=side, levels=levels))


# ---- NASA CRM ---------------------------------------------------------------------------------


def crm(level: str) -> Case:
    import crm as crm_mesh

    v, f, b, ref = crm_mesh.mesh(float(level))
    # The closed trailing edge's faces meet at as little as 127 degrees along the outer wing, so
    # the default 135 misses a few of its edges on the finest meshes: gaps in the wake.
    return Case("crm", level, v, f, b, dict(wake_direction=[1.0, 0.0, 0.0],
                                            symmetry_planes=[[[0, 0, 0], [0, 1, 0]]],
                                            trailing_edge_angle=120.0),
                [dict(velocity=_wind(a), mach=m) for m in (0.0, 0.5)
                 for a in (2.0, -2.0, 0.0, 4.0, 6.0)],
                ref, _plane(*crm_mesh.field_plane()), dict(refine=float(level)))


BUILDERS = dict(sphere=sphere, wing=wing, aircraft=aircraft, highlift=highlift, pair=pair,
                formation=formation, city=city, crm=crm)


def build(family: str, level: str) -> Case:
    return BUILDERS[family](level)
