"""Surface meshes for the gallery's cases, built with gmsh's OpenCASCADE kernel.

Each builder returns (vertices, faces) as numpy arrays. Objects that stand on the ground are built
together with their mirror image below z = 0: in potential flow the plane of symmetry is then a
flat, frictionless ground. With mirrored=False they are built alone, standing on z = 0, for a
solver with a symmetry plane there (which mirrors them itself and drops the faces on the ground).
"""
from __future__ import annotations

import math

import gmsh
import numpy as np

occ = None  # gmsh.model.occ, set by _start


def _start(name: str) -> None:
    global occ
    if gmsh.isInitialized():
        gmsh.finalize()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 0)  # every core: gmsh's default is one
    gmsh.model.add(name)
    occ = gmsh.model.occ


def _mesh(size_max: float, size_min: float | None = None, curvature: int = 0):
    """Meshes the current model's surfaces with triangles; returns (vertices, faces)."""
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", size_max)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size_min if size_min else size_max / 20)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay: well-shaped triangles
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    index = np.zeros(int(tags.max()) + 1, dtype=np.int64)
    index[tags.astype(np.int64)] = np.arange(len(tags))
    _, nodes = gmsh.model.mesh.getElementsByType(2)
    faces = index[nodes.astype(np.int64)].reshape(-1, 3)
    gmsh.finalize()
    return coords.reshape(-1, 3), faces


def _mirror_below_ground(dim_tags, mirrored: bool = True):
    """Adds the mirror image of the entities about z = 0 and fuses everything into one solid."""
    if not mirrored:
        return dim_tags
    image = occ.copy(dim_tags)
    occ.mirror(image, 0, 0, 1, 0)
    fused, _ = occ.fuse(dim_tags, image)
    return fused


# ---- Airfoils and lifting surfaces ----------------------------------------------------------


def naca4(code: str, n: int = 60):
    """NACA 4-digit section with a sharp trailing edge, unit chord: (upper, lower), each running
    from the leading edge to the trailing edge, as (n, 2) arrays of (x, z)."""
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    x = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3
                  - 0.1036 * x**4)
    if m > 0:
        front = x < p
        yc = np.where(front, m / p**2 * (2 * p * x - x**2),
                      m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(front, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc = dyc = np.zeros_like(x)
    th = np.arctan(dyc)
    upper = np.c_[x - yt * np.sin(th), yc + yt * np.cos(th)]
    lower = np.c_[x + yt * np.sin(th), yc - yt * np.cos(th)]
    lower[0] = upper[0]
    lower[-1] = upper[-1] = (1.0, 0.0)
    return upper, lower


def _section(code: str, chord: float, le, twist_deg: float = 0.0, vertical: bool = False):
    """A wire of an airfoil section: chord along x from the leading edge le, thickness along z
    (or along y for a vertical surface), twisted nose-up about the quarter chord."""
    upper, lower = naca4(code)
    tw = math.radians(twist_deg)

    def place(xz):
        x, z = (xz[:, 0] - 0.25) * chord, xz[:, 1] * chord
        xr = 0.25 * chord + x * math.cos(tw) + z * math.sin(tw)
        zr = -x * math.sin(tw) + z * math.cos(tw)
        if vertical:
            return np.c_[le[0] + xr, le[1] + zr, np.full_like(xr, le[2])]
        return np.c_[le[0] + xr, np.full_like(xr, le[1]), le[2] + zr]

    pu, pl = place(upper), place(lower)
    le_tag = occ.addPoint(*pu[0])
    te_tag = occ.addPoint(*pu[-1])
    up = [le_tag] + [occ.addPoint(*p) for p in pu[1:-1]] + [te_tag]
    lo = [le_tag] + [occ.addPoint(*p) for p in pl[1:-1]] + [te_tag]
    cu, cl = occ.addSpline(up), occ.addSpline(lo)
    return occ.addWire([cu, cl]), pu[0], pu[-1]


def _surface(sections):
    """A lifting surface lofted (ruled) through airfoil sections: [(code, chord, le, twist)].
    Returns its solid and its leading- and trailing-edge segments, as [(a, b)] each."""
    wires, le, te = zip(*(_section(*s) for s in sections))
    solid = occ.addThruSections(list(wires), makeSolid=True, makeRuled=True)
    return solid, list(zip(le, le[1:])), list(zip(te, te[1:]))


def _curves_along(segments, tol=1e-4):
    """Tags of the model's curves lying on the given straight segments."""
    tags = []
    for _, tag in gmsh.model.getEntities(1):
        lo, hi = gmsh.model.getParametrizationBounds(1, tag)
        pts = np.array(gmsh.model.getValue(1, tag, [lo[0], 0.5 * (lo[0] + hi[0]), hi[0]]))
        pts = pts.reshape(3, 3)
        for a, b in segments:
            ab = b - a
            t = np.clip((pts - a) @ ab / (ab @ ab), 0, 1)
            if np.all(np.linalg.norm(pts - a - t[:, None] * ab, axis=1) < tol):
                tags.append(tag)
                break
    return tags


def _refine_near(curves, near: float, far: float, growth: float = 0.4,
                 sampling: int = 1000) -> int:
    """A size field: `near` on the curves, growing by `growth` times the distance up to `far`.
    The distance is to `sampling` points per curve, which must be closer than `near`."""
    f = gmsh.model.mesh.field
    dist = f.add("Distance")
    f.setNumbers(dist, "CurvesList", curves)
    f.setNumber(dist, "Sampling", sampling)
    thr = f.add("Threshold")
    f.setNumber(thr, "InField", dist)
    f.setNumber(thr, "SizeMin", near)
    f.setNumber(thr, "SizeMax", far)
    f.setNumber(thr, "DistMin", 0.0)
    f.setNumber(thr, "DistMax", (far - near) / growth)
    return thr


# ---- Cases ------------------------------------------------------------------------------------


def aircraft(size: float = 0.07, refine: float = 1.0):
    """A light transport: 12 m fuselage, 13 m swept, tapered wing with dihedral and washout, and
    a conventional tail. `refine` divides every mesh size (about refine^2 times the panels)."""
    _start("aircraft")
    length, radius, nose, tail = 12.0, 0.9, 2.0, 7.4
    xs = np.concatenate([nose * (1 - np.cos(np.linspace(0, math.pi / 2, 16))),
                         np.linspace(tail, length, 14)])
    rs = np.where(xs <= nose, radius * np.sqrt(np.clip(1 - (1 - xs / nose) ** 2, 0, 1)),
                  radius * (1 - np.clip((xs - tail) / (length - tail), 0, 1) ** 1.7))
    profile = [occ.addPoint(x, 0, r) for x, r in zip(xs, rs)]
    curve = occ.addSpline(profile)
    axis = occ.addLine(profile[-1], profile[0])
    face = occ.addPlaneSurface([occ.addCurveLoop([curve, axis])])
    # Two half revolutions, fused: a full one's seam is meshed without matching nodes.
    half = [dt for dt in occ.revolve([(2, face)], 0, 0, 0, 1, 0, 0, math.pi) if dt[0] == 3]
    other = occ.copy(half)
    occ.mirror(other, 0, 1, 0, 0)
    fuselage, _ = occ.fuse(half, other)

    semi, sweep, dihedral = 6.5, math.radians(15), math.radians(4)
    root_le, tip_le = (4.2, 0.0, -0.35), (4.2 + semi * math.tan(sweep), semi,
                                          -0.35 + semi * math.tan(dihedral))
    wing, wle, wte = _surface([("2412", 0.8, (tip_le[0], -semi, tip_le[2]), -2.0),
                               ("2412", 2.0, root_le, 0.0),
                               ("2412", 0.8, tip_le, -2.0)])
    ht_semi, ht_sweep = 2.2, math.radians(25)
    ht_tip = (10.1 + ht_semi * math.tan(ht_sweep), ht_semi, 0.0)
    htail, hle, hte = _surface([("0010", 0.6, (ht_tip[0], -ht_semi, 0.0), 0.0),
                                ("0010", 1.3, (10.1, 0.0, 0.0), 0.0),
                                ("0010", 0.6, ht_tip, 0.0)])
    vtail, vle, vte = _surface([("0010", 1.8, (9.7, 0.0, 0.0), 0.0, True),
                                ("0010", 0.9, (9.7 + 2.3 * math.tan(math.radians(35)), 0.0, 2.3),
                                 0.0, True)])
    occ.fuse(fuselage, wing + htail + vtail)
    occ.synchronize()
    # Small panels along the lifting surfaces' leading and trailing edges, growing away from them
    # (curvature-based sizing is slow on the fuselage's surface of revolution).
    size /= refine
    sampling = int(1000 * refine)
    fields = [_refine_near(_curves_along(wle + hle + vle), 0.010 / refine, size, sampling=sampling),
              _refine_near(_curves_along(wte + hte + vte), 0.014 / refine, size, sampling=sampling)]
    smallest = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(smallest, "FieldsList", fields)
    gmsh.model.mesh.field.setAsBackgroundMesh(smallest)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    return _mesh(size, 0.005 / refine)


def quadcopter(size: float = 0.004):
    """A quadcopter's airframe, 0.5 m across: rounded body, camera, four arms and motors
    (rotors left out: they turn)."""
    _start("quadcopter")
    body = occ.addBox(-0.10, -0.05, -0.03, 0.20, 0.10, 0.06)
    occ.synchronize()
    edges = gmsh.model.getEntitiesInBoundingBox(-0.11, -0.06, -0.04, 0.11, 0.06, 0.04, dim=1)
    body = occ.fillet([body], [t for _, t in edges], [0.015])
    parts = [(3, occ.addSphere(-0.095, 0.0, -0.028, 0.022))]
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, y = 0.17 * math.sqrt(2) * math.cos(a), 0.17 * math.sqrt(2) * math.sin(a)
        parts.append((3, occ.addCylinder(0, 0, 0, x, y, 0, 0.008)))
        parts.append((3, occ.addCylinder(x, y, -0.012, 0, 0, 0.03, 0.018)))
    occ.fuse(body, parts)
    return _mesh(size, size / 6, curvature=24)


def ahmed(size: float = 0.015, mirrored: bool = True):
    """An Ahmed body (1.044 m long, 25-degree rear slant) on four stilts, on the ground."""
    _start("ahmed")
    length, width, height, clearance = 1.044, 0.389, 0.288, 0.050
    body = occ.addBox(0, -width / 2, clearance, length, width, height)
    occ.synchronize()
    front = gmsh.model.getEntitiesInBoundingBox(-1e-3, -1, -1, 1e-3, 1, 1, dim=1)
    body = occ.fillet([body], [t for _, t in front], [0.100])
    slant, angle = 0.222, math.radians(25)
    x0, top = length - slant * math.cos(angle), clearance + height
    cutter = occ.addBox(x0, -1, top, 2, 2, 1)
    occ.rotate([(3, cutter)], x0, 0, top, 0, 1, 0, angle)
    body, _ = occ.cut(body, [(3, cutter)])
    stilts = [(3, occ.addCylinder(x, y, 0, 0, 0, clearance + 0.02, 0.015))
              for x in (0.21, 0.67) for y in (-0.1635, 0.1635)]
    on_ground, _ = occ.fuse(body, stilts)
    _mirror_below_ground(on_ground, mirrored)
    return _mesh(size, size / 8, curvature=30)


BUILDINGS = [  # (x, y, length, width, height), metres; one cylindrical tower last
    (0, 0, 30, 45, 180),
    (-95, 60, 40, 30, 60),
    (85, -55, 50, 35, 90),
    (-70, -85, 30, 60, 40),
    (-135, -5, 25, 25, 30),
    (40, 95, 60, 25, 45),
]
TOWER = (120, 70, 20, 120)  # (x, y, radius, height)


def buildings(size: float = 3.0, mirrored: bool = True):
    """A city block: a 180 m tower among lower buildings and a round tower, on the ground."""
    _start("buildings")
    for x, y, lx, ly, h in BUILDINGS:
        occ.addBox(x - lx / 2, y - ly / 2, -h if mirrored else 0, lx, ly, 2 * h if mirrored else h)
    x, y, r, h = TOWER
    occ.addCylinder(x, y, -h if mirrored else 0, 0, 0, 2 * h if mirrored else h, r)
    return _mesh(size, size / 4, curvature=40)


def box(size: float = 0.035, mirrored: bool = True):
    """A 1 m cube standing on the floor."""
    _start("box")
    occ.addBox(-0.5, -0.5, -1.0 if mirrored else 0.0, 1.0, 1.0, 2.0 if mirrored else 1.0)
    return _mesh(size)


def table(size: float = 0.022, mirrored: bool = True):
    """A 1.6 m by 0.9 m table, 0.76 m high, with a 40 mm top and four 50 mm legs."""
    _start("table")
    lx, ly, h, t, leg, inset = 1.6, 0.9, 0.76, 0.04, 0.05, 0.05
    top = occ.addBox(-lx / 2, -ly / 2, h - t, lx, ly, t)
    legs = [(3, occ.addBox(sx * (lx / 2 - inset) - leg / 2, sy * (ly / 2 - inset) - leg / 2,
                           0, leg, leg, h - t + 0.01))
            for sx in (-1, 1) for sy in (-1, 1)]
    on_ground, _ = occ.fuse([(3, top)], legs)
    _mirror_below_ground(on_ground, mirrored)
    return _mesh(size, size / 4)


def write_stl(path, vertices, faces) -> None:
    """Writes a binary STL."""
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(b"potflow gallery".ljust(80, b" "))
        f.write(np.uint32(len(faces)).tobytes())
        f.write(rec.tobytes())
