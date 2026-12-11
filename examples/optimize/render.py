"""Pictures of the optimizations: each case's first and final designs, and a film of the whole
run, from the iterates the scripts save (run them first).

    python render.py                    # every case whose results exist
    python render.py twist aircraft     # some of them

Writes output/render/<case>.png, the first and final designs, and <case>.mp4: every accepted
iterate, solved again, with the frames between two iterates blending them (films need ffmpeg).
3D scenes are drawn by PyVista off screen, charts by Matplotlib, in the gallery's colours: Cp grey
at 0, blue for suction, red for pressure; wind speed blue where faster than the free wind. In the
charts blue is the design shown, orange the first design and dashed ink the reference. Twists too
small to see are drawn larger, and the pictures say so.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.path import Path as Polygon
from scipy import ndimage

import potflow

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
FILMS = OUT / "render"
sys.path.insert(0, str(HERE))

INK, INK_2, GRID, BODY = "#191919", "#666666", "#e7e7e7", "#c9c9c9"
NOW, FIRST = "#257de0", "#f47230"  # the design shown, the first design
BLUE = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
RED = ["#fbd3d1", "#f6a8a5", "#f07b7b", "#ec4647", "#c93131", "#a12425", "#761a1b"]
CP_MAP = LinearSegmentedColormap.from_list("cp", BLUE + ["#efefef"] + RED)
SPEED_MAP = CP_MAP.reversed()

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": "#c2c2c2",
})

FPS = 30
SIZE = (1600, 900)  # film frames, pixels
# Where a film's 3D panel and colour bar go, as figure fractions: the panel on the left and the
# charts on the right, or (for long wings) the panel across the top and the charts below.
SIDE = {"view": (0.0, 0.09, 0.6, 0.76), "bar": (0.12, 0.05, 0.36, 0.016)}
WIDE = {"view": (0.0, 0.445, 1.0, 0.405), "bar": (0.62, 0.43, 0.34, 0.013)}
DEG = math.pi / 180


# --- drawing -------------------------------------------------------------------------------------

class Scene:
    """An off-screen PyVista view with a fixed camera; meshes are replaced by name."""

    def __init__(self, size, camera):
        self.pl = pv.Plotter(off_screen=True, window_size=size)
        self.pl.set_background("white")
        self.pl.enable_anti_aliasing("ssaa")
        self.camera = camera

    def surface(self, vertices, faces, values=None, norm=None, cmap=CP_MAP, name="body"):
        """A body, grey, or coloured by values per face (blended to the vertices)."""
        mesh = pv.PolyData(np.asarray(vertices, dtype=float), _cells(faces))
        kw = dict(name=name, smooth_shading=True, split_sharp_edges=True)
        if values is None:
            self.pl.add_mesh(mesh, color=BODY, ambient=0.3, diffuse=0.75, specular=0.1, **kw)
            return
        c = np.ma.filled(norm(_to_vertices(vertices, faces, values)), np.nan)
        mesh.point_data["c"] = np.clip(c, 0, 1)
        self.pl.add_mesh(mesh, scalars="c", cmap=cmap, clim=(0, 1), show_scalar_bar=False,
                         ambient=0.45, diffuse=0.6, **kw)

    def curtain(self, base, height, up=(0, 0, 1), name="curtain"):
        """A sheet standing on the line `base`, `height` tall: a spanwise loading."""
        n = len(base)
        top = base + np.outer(height, up)
        quads = np.column_stack([np.full(n - 1, 4), np.arange(n - 1), np.arange(1, n),
                                 np.arange(n + 1, 2 * n), np.arange(n, 2 * n - 1)])
        self.pl.add_mesh(pv.PolyData(np.vstack([base, top]), quads.ravel()), color=NOW,
                         opacity=0.22, lighting=False, name=name)
        self.pl.add_mesh(pv.lines_from_points(top), color=NOW, line_width=5, lighting=False,
                         name=name + "_top")

    def dashed(self, points, name, color=INK, dash=3):
        """A polyline drawn dashed, by keeping alternate runs of `dash` segments."""
        keep = (np.arange(len(points) - 1) // dash) % 2 == 0
        idx = np.flatnonzero(keep)
        cells = np.column_stack([np.full(len(idx), 2), idx, idx + 1]).ravel()
        self.pl.add_mesh(pv.PolyData(np.asarray(points, float), lines=cells), color=color,
                         line_width=4, lighting=False, name=name)

    def add(self, mesh, name, **kw):
        self.pl.add_mesh(mesh, name=name, **kw)

    def shot(self) -> np.ndarray:
        c = self.camera
        self.pl.camera_position = [c["position"], c["focus"], c.get("up", (0, 0, 1))]
        self.pl.camera.view_angle = c.get("angle", 30.0)
        return self.pl.screenshot(return_img=True)


def _cells(faces):
    faces = np.asarray(faces)
    return np.column_stack([np.full(len(faces), 3), faces]).ravel()


def _to_vertices(vertices, faces, values):
    """Face values averaged onto the vertices, weighted by the faces' areas."""
    tri = np.asarray(vertices)[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = len(vertices)
    num = sum(np.bincount(faces[:, k], area * values, n) for k in range(3))
    den = sum(np.bincount(faces[:, k], area, n) for k in range(3))
    return num / np.maximum(den, 1e-300)


def cp_norm(suction):
    return TwoSlopeNorm(vmin=-suction, vcenter=0.0, vmax=1.0)


def colour_bar(fig, rect, cmap, norm, ticks, label, extend="neither"):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes(rect),
                      orientation="horizontal", ticks=ticks, extend=extend)
    cb.set_label(label, fontsize=12.5, color=INK_2)
    cb.ax.set_xticklabels([f"{t:g}".replace("-", "−") for t in ticks])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=12)


def cp_bar(fig, rect, suction):
    colour_bar(fig, rect, CP_MAP, cp_norm(suction), [-suction, -suction / 2, 0, 0.5, 1],
               "pressure coefficient Cp: blue suction, red pressure", extend="min")


def chart(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=15, weight="bold", color=INK, pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=12, length=0)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12.5)


def legend(ax, **kw):
    ax.legend(**{"frameon": False, "fontsize": 12, "handlelength": 2.2, **kw})


def signed(v, fmt):
    """v with its sign, a true minus, and no negative zero."""
    text = format(v, "+" + fmt)
    if not any(c in "123456789" for c in text):
        text = format(0.0, fmt)
    return text.replace("-", "−")


# --- films ---------------------------------------------------------------------------------------

def blend(a: dict, b: dict, t: float) -> dict:
    """Arrays and floats are mixed; anything else (text, counters) is the nearer key's."""
    out = {}
    for k, va in a.items():
        vb = b[k]
        if isinstance(va, float) or (isinstance(va, np.ndarray) and va.dtype.kind == "f"
                                     and va.shape == np.shape(vb)):
            out[k] = (1 - t) * va + t * vb
        else:
            out[k] = va if t < 0.5 else vb
    return out


def steps(keys, lo=5, hi=20, measure=None):
    """Frames from each key to the next: more for larger moves of the drawn vertices."""
    measure = measure or (lambda a, b: np.max(np.abs(a["vertices"] - b["vertices"])))
    d = np.array([measure(a, b) for a, b in zip(keys, keys[1:])])
    w = np.sqrt(d / d.max()) if d.max() > 0 else np.ones_like(d)
    return np.clip(np.round(hi * w), lo, hi).astype(int)


def frame_figure(title, note=""):
    fig = plt.figure(figsize=(SIZE[0] / 100, SIZE[1] / 100), dpi=100, facecolor="white")
    fig.text(0.022, 0.965, title, fontsize=24, weight="bold", va="top")
    status = fig.text(0.022, 0.912, "", fontsize=15.5, color=INK, va="top")
    if note:
        fig.text(0.022, 0.876, note, fontsize=13, color=INK_2, va="top")
    return fig, status


def film(name, title, keys, camera, paint, layout, bar, frame=SIDE, counts=None, note="",
         hold=(40, 100)):
    """Writes output/render/<name>.mp4: paint(scene, state) fills the 3D panel, layout(fig)
    makes the charts and returns update(state), bar(fig, rect) draws the colour bar; frame
    places the panel and the bar."""
    if shutil.which("ffmpeg") is None:
        print("  no ffmpeg on the PATH: no film")
        return
    fig, status = frame_figure(title, note)
    update = layout(fig)
    bar(fig, frame["bar"])
    x, y, w, h = frame["view"]
    x0, y0 = round(x * SIZE[0]), round((1 - y - h) * SIZE[1])
    pw, ph = round(w * SIZE[0]), round(h * SIZE[1])
    scene = Scene((pw, ph), camera)
    counts = steps(keys) if counts is None else counts
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "slow", "-movflags", "+faststart",
           str(FILMS / f"{name}.mp4")]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def emit(state, repeat=1):
        paint(scene, state)
        img = scene.shot()
        update(state)
        status.set_text(state["status"])
        fig.canvas.draw()
        out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        out[y0:y0 + ph, x0:x0 + pw] = img[:ph, :pw]
        for _ in range(repeat):
            pipe.stdin.write(out.tobytes())

    emit(keys[0], hold[0])
    for a, b, n in zip(keys, keys[1:], counts):
        for i in range(1, n + 1):
            t = i / n
            emit(blend(a, b, t * t * (3 - 2 * t)), hold[1] if b is keys[-1] and i == n else 1)
    pipe.stdin.close()
    pipe.wait()
    plt.close(fig)
    scene.pl.close()
    total = hold[0] + int(np.sum(counts)) + hold[1] - 1
    print(f"  {name}.mp4: {len(keys)} designs, {total / FPS:.1f} s")


def _trim(img, pad=16):
    """Crops white margins, keeping `pad` pixels."""
    rows, cols = np.where(np.any(img < 250, axis=2).any(1))[0], np.where(
        np.any(img < 250, axis=2).any(0))[0]
    if len(rows) == 0:
        return img
    return img[max(rows[0] - pad, 0):rows[-1] + pad, max(cols[0] - pad, 0):cols[-1] + pad]


def still(name, title, panels, camera, paint, bar, size, cols=None, note=""):
    """Writes output/render/<name>.png: the states in panels [(state, caption), ...], each
    rendered at `size` and cropped, `cols` to a row, captions above."""
    images = []
    for state, _ in panels:
        scene = Scene(size, camera)
        paint(scene, state)
        images.append(_trim(scene.shot()))
        scene.pl.close()
    h, w = max(i.shape[0] for i in images), max(i.shape[1] for i in images)
    cols = cols or len(panels)
    rows = math.ceil(len(panels) / cols)
    cap, head, foot = 0.72, 1.05 if note else 0.75, 1.0
    cell = h / 100 + cap
    W, H = cols * w / 100, head + rows * cell + foot
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor="white")
    fig.text(0.2 / W, 1 - 0.22 / H, title, fontsize=21, weight="bold", va="top")
    if note:
        fig.text(0.2 / W, 1 - 0.66 / H, note, fontsize=12.5, color=INK_2, va="top")
    for i, (img, (_, caption)) in enumerate(zip(images, panels)):
        r, c = divmod(i, cols)
        bottom = foot + (rows - 1 - r) * cell
        canvas = np.full((h, w, 3), 255, np.uint8)
        dy, dx = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
        canvas[dy:dy + img.shape[0], dx:dx + img.shape[1]] = img[..., :3]
        ax = fig.add_axes((c * w / 100 / W, bottom / H, w / 100 / W, h / 100 / H))
        ax.imshow(canvas)
        ax.axis("off")
        fig.text((c * w / 100 + 0.2) / W, (bottom + h / 100 + cap - 0.1) / H, caption,
                 fontsize=13.5, va="top", weight="bold", linespacing=1.45)
    bar(fig, (0.5 - 2.2 / W, 0.52 / H, 4.4 / W, 0.13 / H))
    fig.savefig(FILMS / f"{name}.png", dpi=100, facecolor="white")
    plt.close(fig)
    print(f"  {name}.png")


def history_chart(ax, values, log=False):
    """The whole path in grey, the path so far in blue, a dot at the design shown."""
    k = np.arange(len(values))
    ax.plot(k, values, color="#bdbdbd", lw=1.5)
    done, = ax.plot([], [], color=NOW, lw=2.2)
    dot, = ax.plot([], [], "o", color=NOW, ms=8, mec="white", mew=1.5)
    if log:
        ax.set_yscale("log")

    def update(state):
        i = state["step"]
        f = int(math.floor(i))
        xs = np.append(k[:f + 1], i)
        ys = np.append(values[:f + 1], np.interp(i, k, values))
        done.set_data(xs, ys)
        dot.set_data([i], [ys[-1]])
    return update


def spanwise(vertices, faces, cp, alpha_deg):
    """Lift per unit span over the dynamic pressure (cl c) at the mesh's spanwise stations."""
    tri = vertices[faces]
    area = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    y = tri.mean(axis=1)[:, 1]
    a = alpha_deg * DEG
    lift = -cp * (area @ np.array([-math.sin(a), 0.0, math.cos(a)]))
    edges = np.unique(np.round(vertices[:, 1], 9))
    band = np.clip(np.searchsorted(edges, y) - 1, 0, len(edges) - 2)
    return (edges[:-1] + edges[1:]) / 2, np.bincount(band, lift, len(edges) - 1) / np.diff(edges)


def bernstein(n, t):
    t = np.asarray(t, dtype=float)[:, None]
    j = np.arange(n + 1)
    return np.array([math.comb(n, i) for i in j]) * t**j * (1 - t) ** (n - j)


# --- the cases -----------------------------------------------------------------------------------

def twist():
    import wing

    shown = 4  # the twist is drawn this many times larger
    xs = np.load(OUT / "twist" / "iterates.npz")["x"]
    design = wing.Design(wing.wing_mesh())
    faces = design.faces
    eta = np.linspace(0, 1, 161)
    span_y = -wing.SPAN / 2 - 0.05 + eta * (wing.SPAN + 0.1)
    basis = bernstein(wing.M, eta)
    keys = []
    for k, x in enumerate(xs):
        r = design.evaluate(x)
        y, load, ellipse = wing.loading(r["solver"], r["result"], x[0])
        stations = np.zeros(wing.M + 1)
        for j, t in enumerate(x[1:]):
            stations[j] = stations[wing.M - j] = t
        big = np.array(x, dtype=float)
        big[1:] *= shown
        keys.append({"vertices": design.vertices(big), "cp": np.asarray(r["result"].cp),
                     "y": y, "load": load, "ellipse": ellipse, "twist": basis @ stations,
                     "CDi": r["CDi"], "CL": r["CL"], "step": float(k)})
    cdi0 = keys[0]["CDi"]
    for k, s in enumerate(keys):
        s["status"] = (f"iteration {k} of {len(keys) - 1}   ·   CL {s['CL']:.3f}   ·   "
                       f"induced drag CDi {s['CDi']:.6f}, {signed(s['CDi'] / cdi0 - 1, '.1%')}")
    first, last = keys[0], keys[-1]
    yq = np.linspace(-4, 4, 81)

    def paint(scene, s):
        scene.surface(s["vertices"], faces, s["cp"], cp_norm(1.0))
        base = np.column_stack([np.full(len(s["y"]), 0.25), s["y"], np.full(len(s["y"]), 0.12)])
        scene.curtain(base, 1.6 * s["load"])
        ell = np.interp(yq, s["y"], s["ellipse"])
        scene.dashed(np.column_stack([np.full(len(yq), 0.25), yq, 0.12 + 1.6 * ell]), "ellipse")

    camera = {"position": (10.2, -4.4, 4.2), "focus": (0.5, 0.0, 0.3), "angle": 14}

    def layout(fig):
        ax = fig.add_axes((0.06, 0.08, 0.41, 0.23))
        chart(ax, "Spanwise loading", "spanwise position y (chords)",
              "lift per span / q  (cl c)")
        ax.plot(first["y"], first["load"], color=FIRST, lw=1.6, label="untwisted")
        ell, = ax.plot([], [], "--", color=INK, lw=1.5, label="elliptic, same lift")
        now, = ax.plot([], [], color=NOW, lw=2.4, label="design shown")
        ax.set_ylim(0, 0.62)
        ax.set_xlim(-4.2, 4.2)
        legend(ax, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
        bx = fig.add_axes((0.56, 0.08, 0.41, 0.23))
        chart(bx, "Twist, nose up", "spanwise position y (chords)", "degrees")
        tw, = bx.plot([], [], color=NOW, lw=2.4)
        bx.axhline(0, color=FIRST, lw=1.6)
        bx.set_ylim(-2.4, 2.0)
        bx.set_xlim(-4.2, 4.2)

        def update(s):
            ell.set_data(s["y"], s["ellipse"])
            now.set_data(s["y"], s["load"])
            tw.set_data(span_y, s["twist"])
        return update

    def bar(fig, rect):
        cp_bar(fig, rect, 1.0)

    note = f"Twist drawn {shown}× larger. Over the wing: its loading (blue) and the ellipse."
    film("twist", "Wing twist for elliptic loading", keys, camera, paint, layout, bar,
         frame=WIDE, counts=[24] * (len(keys) - 1), note=note)
    still("twist", "Wing twist for elliptic loading",
          [(first, "Untwisted: CDi %.6f" % first["CDi"]),
           (last, "Optimized: CDi %.6f, %s" % (last["CDi"],
                                              signed(last["CDi"] / cdi0 - 1, ".1%")))],
          camera, paint, bar, size=(2000, 640), cols=1, note=note)


def inverse():
    import jax.numpy as jnp

    import inverse_design as inv

    d = np.load(OUT / "inverse" / "result.npz")
    faces, v0, cp_t = d["faces"], d["start_vertices"], d["cp_target"]
    ffd = inv.lattice(v0)
    velocity = tuple(np.asarray(inv.velocity()))
    tri = v0[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    # The mid-span section's vertices and the band of faces nearest it, upper and lower.
    mid = np.abs(v0[:, 1]) < 1e-9
    upper_v = np.flatnonzero(mid & (v0[:, 2] >= 0))
    lower_v = np.flatnonzero(mid & (v0[:, 2] <= 0))
    upper_v, lower_v = upper_v[np.argsort(v0[upper_v, 0])], lower_v[np.argsort(v0[lower_v, 0])]
    cy = np.abs(tri.mean(axis=1)[:, 1])
    band = cy < cy.min() + 0.01
    nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    upper_f, lower_f = np.flatnonzero(band & (nz > 0)), np.flatnonzero(band & (nz < 0))
    cx = tri.mean(axis=1)[:, 0]
    upper_f, lower_f = upper_f[np.argsort(cx[upper_f])], lower_f[np.argsort(cx[lower_f])]
    vt = d["target_vertices"]

    def section(v):
        return (np.concatenate([v[upper_v, 0], [np.nan], v[lower_v, 0]]),
                np.concatenate([v[upper_v, 2], [np.nan], v[lower_v, 2]]))

    def cp_line(v, cp):
        c = v[faces].mean(axis=1)[:, 0]
        return (np.concatenate([c[upper_f], [np.nan], c[lower_f]]),
                np.concatenate([cp[upper_f], [np.nan], cp[lower_f]]))

    solver, keys = None, []
    for k, x in enumerate(d["iterates"]):
        v = np.asarray(inv.deform(ffd, jnp.asarray(x.reshape(inv.DEGREE, 2))))
        solver = potflow.Solver(potflow.Mesh(v, faces)) if solver is None else solver.moved(v)
        cp = np.asarray(solver.solve(velocity=velocity).cp)
        loss = float(np.sum(area * (cp - cp_t) ** 2) / np.sum(area))
        sx, sz = section(v)
        px, pc = cp_line(v, cp)
        keys.append({"vertices": v, "error": cp - cp_t, "sx": sx, "sz": sz, "px": px,
                     "pc": pc, "loss": loss, "step": float(k)})
    losses = np.array([s["loss"] for s in keys])
    for k, s in enumerate(keys):
        s["status"] = (f"iteration {k} of {len(keys) - 1}   ·   pressure mismatch "
                       f"{s['loss']:.1e}  (rms Cp {math.sqrt(s['loss']):.4f})")
    first, last = keys[0], keys[-1]
    norm = Normalize(-0.3, 0.3)

    def paint(scene, s):
        scene.surface(s["vertices"], faces, s["error"], norm)

    camera = {"position": (-0.4, -7.6, 0.75), "focus": (0.5, -2.9, 0.0), "angle": 21}

    def layout(fig):
        ax = fig.add_axes((0.655, 0.665, 0.32, 0.19))
        chart(ax, "Mid-span section (heights ×2)")
        tx, tz = section(vt)
        ax.plot(*section(v0), color=FIRST, lw=1.4, label="NACA 0012, start")
        ax.plot(tx, tz, "--", color=INK, lw=1.4, label="NACA 2412, target")
        sec, = ax.plot([], [], color=NOW, lw=2.2, label="design shown")
        ax.set_aspect(2.0)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.07, 0.1)
        ax.set_yticks([-0.05, 0, 0.05])
        legend(ax, loc="upper right", ncol=3, bbox_to_anchor=(1.0, 1.42))
        bx = fig.add_axes((0.655, 0.375, 0.32, 0.2))
        chart(bx, "Cp at mid-span, suction up")
        bx.plot(first["px"], first["pc"], color=FIRST, lw=1.4)
        bx.plot(*cp_line(vt, cp_t), "--", color=INK, lw=1.4)
        cpl, = bx.plot([], [], color=NOW, lw=2.0)
        bx.invert_yaxis()
        bx.set_xlim(-0.02, 1.02)
        cx_ = fig.add_axes((0.655, 0.085, 0.32, 0.19))
        chart(cx_, "Mismatch", "iteration")
        hist = history_chart(cx_, losses, log=True)

        def update(s):
            sec.set_data(s["sx"], s["sz"])
            cpl.set_data(s["px"], s["pc"])
            hist(s)
        return update

    def bar(fig, rect):
        colour_bar(fig, rect, CP_MAP, norm, [-0.3, -0.15, 0, 0.15, 0.3],
                   "Cp minus the target's Cp", extend="both")

    title = "An airfoil from its pressures"
    film("inverse", title, keys, camera, paint, layout, bar, counts=steps(keys, lo=3, hi=24),
         note="Coloured by the pressure mismatch: it fades as the section takes the target's "
              "shape.")
    still("inverse", title, [(first, "Start: NACA 0012\nmismatch %.1e" % first["loss"]),
                             (last, "Recovered\nmismatch %.1e" % last["loss"])],
          camera, paint, bar, size=(1100, 820))


def bending():
    import torch

    import bending_moment as bm

    shown = 2
    d = np.load(OUT / "bending" / "result.npz")
    wing = bm.Wing()
    faces = wing.faces
    raw = []
    for beta in bm.SPANS:
        for k, x in enumerate(d[f"iterates_{beta}"]):
            r = wing.evaluate(x, beta)
            big = torch.tensor(np.asarray(x, dtype=float))
            big[1:] *= shown
            raw.append((beta, k, len(d[f"iterates_{beta}"]) - 1, x, r,
                        wing.vertices(big, beta).detach().numpy()))
    ell = [r for beta, k, n, x, r, _ in raw if beta == 1.0][-1]
    d_ell, m_ell = ell["Di"], ell["Mroot"]
    theory = {b: bm.lifting_line(b) for b in bm.SPANS}
    betas = np.linspace(1.0, 1.4, 41)
    curve = np.array([bm.lifting_line(b)[0] for b in betas])
    finals = {}
    keys = []
    for i, (beta, k, n, x, r, v) in enumerate(raw):
        y, load = spanwise(r["vertices"], faces, r["cp"], x[0])
        total = np.sum(load * np.diff(np.unique(np.round(r["vertices"][:, 1], 9))))
        t_ratio, eta_t, gamma_t = theory[beta]
        yt = np.concatenate([-eta_t[::-1], eta_t[1:]]) * beta * bm.SPAN / 2
        gt = np.concatenate([gamma_t[::-1], gamma_t[1:]])
        gt = gt * total / np.trapezoid(gt, yt)
        ratio = r["Di"] / d_ell
        if k == n:
            finals[beta] = ratio
        theory_text = "" if beta == 1.0 else f" (theory {t_ratio:.3f})"
        status = (f"span ×{beta:.1f}, iteration {k} of {n}   ·   induced drag {ratio:.3f}"
                  f"{theory_text}   ·   lift {r['L'] / wing.lift_target:.3f}   ·   root moment "
                  f"{r['Mroot'] / m_ell:.3f}")
        keys.append({"vertices": v, "cp": r["cp"], "y": y, "load": load, "yt": yt, "gt": gt,
                     "beta": float(beta), "ratio": float(ratio), "status": status,
                     "finals": tuple(sorted(finals.items()))})
    first = keys[0]
    yq = np.linspace(-1, 1, 121)

    def paint(scene, s):
        scene.surface(s["vertices"], faces, s["cp"], cp_norm(1.0))
        base = np.column_stack([np.full(len(s["y"]), 0.25), s["y"], np.full(len(s["y"]), 0.12)])
        scene.curtain(base, 1.6 * s["load"])
        yy = yq * s["beta"] * bm.SPAN / 2
        g = np.interp(yy, s["yt"], s["gt"])
        scene.dashed(np.column_stack([np.full(len(yy), 0.25), yy, 0.12 + 1.6 * g]), "theory")

    camera = {"position": (12.6, -5.4, 5.0), "focus": (0.5, 0.0, 0.3), "angle": 14.5}

    def layout(fig):
        ax = fig.add_axes((0.06, 0.08, 0.41, 0.23))
        chart(ax, "Spanwise loading", "spanwise position y (chords)",
              "lift per span / q  (cl c)")
        ax.plot(first["y"], first["load"], color=FIRST, lw=1.6, label="untwisted, ×1.0")
        th, = ax.plot([], [], "--", color=INK, lw=1.5, label="theory, this span")
        now, = ax.plot([], [], color=NOW, lw=2.4, label="design shown")
        ax.set_xlim(-5.4, 5.4)
        ax.set_ylim(0, 0.68)
        legend(ax, loc="upper left", bbox_to_anchor=(-0.01, 1.04))
        bx = fig.add_axes((0.56, 0.08, 0.41, 0.23))
        chart(bx, "Drag at the same lift and root moment", "span over the elliptic wing's",
              "over the elliptic wing's")
        bx.plot(betas, curve, "--", color=INK, lw=1.5, label="lifting-line theory")
        done, = bx.plot([], [], "o", color=NOW, ms=8, mec="white", mew=1.5,
                        label="optimized here")
        dot, = bx.plot([], [], "o", ms=12, mfc="none", mec=NOW, mew=2)
        bx.set_xlim(0.98, 1.42)
        bx.set_ylim(0.8, 1.06)
        legend(bx, loc="upper right")

        def update(s):
            th.set_data(s["yt"], s["gt"])
            now.set_data(s["y"], s["load"])
            f = s["finals"]
            done.set_data([b for b, _ in f], [r for _, r in f])
            dot.set_data([s["beta"]], [min(s["ratio"], 1.055)])
        return update

    def bar(fig, rect):
        cp_bar(fig, rect, 1.0)

    note = (f"Drag, lift and moment over the elliptic wing's (×1.0). Over the wing: its loading "
            f"(blue) and lifting-line theory's. Twist drawn {shown}× larger.")
    title = "A longer wing at the same root bending moment"
    film("bending", title, keys, camera, paint, layout, bar, frame=WIDE,
         counts=steps(keys, lo=6, hi=26), note=note)
    picks = [keys[0], keys[len(d["iterates_1.0"]) - 1], keys[-1]]
    still("bending", title,
          [(picks[0], "Untwisted, ×1.0"),
           (picks[1], "Elliptic loading, ×1.0: sets the root moment"),
           (picks[2], "×1.3 at the same lift and root moment\ninduced drag %.3f of the "
                      "elliptic wing's" % picks[2]["ratio"])],
          camera, paint, bar, size=(2000, 600), cols=1, note=note)


def tower():
    import tower as tw

    d = np.load(OUT / "tower" / "result.npz")
    model = tw.Tower()
    faces = model.faces
    g = np.linspace(-45, 45, 151)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    flat = np.column_stack([gx.ravel(), gy.ravel()])
    base = np.abs(model.v0[:, 2]) < 1e-9  # the plan's outline: the vertices on the ground
    order = np.argsort(np.arctan2(model.v0[base, 1], model.v0[base, 0]))

    def state(x, rose):
        v = model.vertices(x)
        ring = v[base][order][:, :2]
        r = np.linalg.norm(ring, axis=1, keepdims=True)
        outside = ~Polygon(ring * (1 + 1.2 / r)).contains_points(flat)
        pts = np.column_stack([flat[outside], np.full(outside.sum(), tw.Z)])
        s = model.speeds(v, np.vstack([model.points, pts]))
        J = float(rose @ np.mean(s[:, :tw.POINTS] ** 4, axis=1))
        field = np.full(len(flat), np.nan)
        field[outside] = (rose @ s[:, tw.POINTS:] ** 4) ** 0.25
        field = field.reshape(gx.shape)
        # The band within 1.2 m of the walls, where the field is not sampled: its nearest
        # neighbour's value (the inside is hidden by the tower).
        idx = ndimage.distance_transform_edt(np.isnan(field), return_distances=False,
                                             return_indices=True)
        field = field[tuple(idx)]
        area = tw.volume(v, faces)[0] / model.volume0 - 1
        return {"vertices": v, "field": field, "ring": np.vstack([ring, ring[:1]]), "J": J,
                "area": area}

    rose = tw.ROSES["prevailing"]
    keys = [state(x, rose) for x in d["iterates_prevailing"]]
    j0 = keys[0]["J"]
    ratios = np.array([s["J"] / j0 for s in keys])
    for k, s in enumerate(keys):
        s["step"] = float(k)
        held = ("floor area held" if abs(s["area"]) < 1e-3 else
                f"floor area {signed(s['area'], '.1%')}: a step SLSQP takes back")
        s["status"] = (f"iteration {k} of {len(keys) - 1}   ·   street-level wind "
                       f"{signed(s['J'] / j0 - 1, '.1%')} of the square tower's   ·   {held}")
    first, last = keys[0], keys[-1]
    norm = TwoSlopeNorm(vmin=0.6, vcenter=1.0, vmax=1.4)
    ground = pv.StructuredGrid(gx, gy, np.zeros_like(gx))
    t = np.linspace(0, 2 * np.pi, tw.POINTS, endpoint=False)
    dots = pv.PolyData(np.column_stack([tw.RING * np.cos(t), tw.RING * np.sin(t),
                                        np.full_like(t, 0.4)]))

    def paint(scene, s):
        grid = ground.copy()
        grid.point_data["c"] = np.clip(norm(s["field"].ravel(order="F")), 0, 1)
        scene.add(grid, "ground", scalars="c", cmap=SPEED_MAP, clim=(0, 1), lighting=False,
                  show_scalar_bar=False)
        scene.surface(s["vertices"], faces)
        scene.add(dots, "ring", color=INK, point_size=7, render_points_as_spheres=True)

    camera = {"position": (-70.0, -125.0, 300.0), "focus": (0.0, 6.0, 12.0), "angle": 27}
    sq = d["square"]

    def layout(fig):
        ax = fig.add_axes((0.64, 0.47, 0.2, 0.36))
        chart(ax, "Plan, north up (m)")
        sq_ring = sq[base][order][:, :2]
        ax.plot(*np.vstack([sq_ring, sq_ring[:1]]).T, color=FIRST, lw=1.5, label="square")
        c_ring = d["circle"][base][order][:, :2]
        ax.plot(*np.vstack([c_ring, c_ring[:1]]).T, "--", color=INK, lw=1.4,
                label="circle, same area")
        plan, = ax.plot([], [], color=NOW, lw=2.4, label="design shown")
        ax.set_aspect("equal")
        ax.set_xlim(-21, 21)
        ax.set_ylim(-21, 21)
        legend(ax, loc="upper left", bbox_to_anchor=(0.0, -0.06), ncol=1)
        rx = fig.add_axes((0.86, 0.6, 0.12, 0.2), projection="polar")
        rx.set_theta_zero_location("N")
        rx.set_theta_direction(-1)
        rx.bar(np.radians(tw.FROM), rose, width=np.radians(36), color=NOW, alpha=0.85)
        rx.set_yticks([])
        rx.set_xticks(np.radians(tw.FROM))
        rx.set_xticklabels(["N", "", "E", "", "S", "", "W", ""], fontsize=12)
        rx.set_title("Wind rose (from)", fontsize=13, color=INK, pad=14)
        rx.spines["polar"].set_color("#d0d0d0")
        bx = fig.add_axes((0.655, 0.085, 0.32, 0.2))
        chart(bx, "Street-level wind over the square's", "iteration")
        bx.axhline(1.0, color=FIRST, lw=1.4)
        hist = history_chart(bx, ratios)

        def update(s):
            plan.set_data(s["ring"][:, 0], s["ring"][:, 1])
            hist(s)
        return update

    def bar(fig, rect):
        colour_bar(fig, rect, SPEED_MAP, norm, [0.6, 0.8, 1.0, 1.2, 1.4],
                   "wind 2 m up over the free wind (the rose's 4th-power mean): blue faster",
                   extend="both")

    title = "A tower's plan for calmer streets"
    note = "Dots: the 72 points 2 m above the street whose wind is the objective."
    film("tower", title, keys, camera, paint, layout, bar, counts=steps(keys, lo=4, hi=22),
         note=note)
    uniform = state(d["iterates_uniform"][-1], tw.ROSES["uniform"])
    still("tower", title,
          [(first, "Square, prevailing winds"),
           (last, "Optimized, prevailing winds\nstreet-level wind %s" % signed(
               last["J"] / j0 - 1, ".1%")),
           (uniform, "Optimized, equal winds:\nnearly the circle")],
          camera, paint, bar, size=(760, 720), note=note)


def aircraft():
    import aircraft as ac

    shown = 3
    d = np.load(OUT / "aircraft" / "result.npz")
    trim, best = d["iterates_trimmed"], d["iterates_optimized"]
    xs = list(trim) + list(best[1:])
    stages = [1] * len(trim) + [2] * (len(best) - 1)
    plane = ac.Aircraft()
    faces = plane.faces
    bins = d["bins"]
    centres = (bins[:-1] + bins[1:]) / 2
    cg = np.asarray(ac.CG)
    names = {1: "trim, the wing untwisted", 2: "least drag, the wing twisted"}
    keys = []
    for k, (x, stage) in enumerate(zip(xs, stages)):
        r = plane.evaluate(x)
        loads = ac.spanwise_lift(plane, r, x[0], bins)
        big = np.array(x, dtype=float)
        big[1:] *= shown
        a = x[0] * DEG
        rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        v = (plane.vertices(big) - cg) @ rot.T + cg  # in the wind's frame: the wind along x
        total = np.sum((loads["wing"] + loads["tail"]) * np.diff(bins))
        ellipse = 4 * total / (math.pi * 13.0) * np.sqrt(np.clip(1 - (centres / 6.5) ** 2, 0, 1))
        keys.append({"vertices": v, "cp": np.asarray(r["result"].cp), "wing": loads["wing"],
                     "tail": loads["tail"], "ellipse": ellipse,
                     "CDi": r["CDi"], "step": float(k),
                     "status": (f"{names[stage]}, iteration "
                                f"{k if stage == 1 else k - len(trim) + 1}   ·   "
                                f"α {x[0]:.2f}°, tailplane {signed(x[-1], '.2f')}°   "
                                f"·   CL {r['CL']:.3f}, Cm {signed(r['CMy'], '.3f')}, "
                                f"CDi {r['CDi']:.5f}")})
    cdi = np.array([s["CDi"] for s in keys])
    first = keys[0]
    trimmed, last = keys[len(trim) - 1], keys[-1]

    def paint(scene, s):
        scene.surface(s["vertices"], faces, s["cp"], cp_norm(1.0))

    camera = {"position": (-9.0, -14.0, 13.0), "focus": (6.4, 0.0, 0.2),
              "up": (0.25, 0.3, 0.92), "angle": 22.5}

    def layout(fig):
        ax = fig.add_axes((0.655, 0.53, 0.32, 0.3))
        chart(ax, "Spanwise lift (cl c)", "spanwise position y (m)")
        ax.plot(centres, first["wing"], color=FIRST, lw=1.4, label="start")
        el, = ax.plot([], [], "--", color=INK, lw=1.4, label="elliptic, same lift")
        wg, = ax.plot([], [], color=NOW, lw=2.2, label="wing and fuselage")
        tl, = ax.plot([], [], color=NOW, lw=1.6, ls=(0, (1.5, 1.5)), label="tailplane")
        ax.set_xlim(-6.8, 6.8)
        ax.set_ylim(-0.15, 1.2)
        legend(ax, loc="upper center", ncol=4, fontsize=9.5, bbox_to_anchor=(0.5, 1.02),
               columnspacing=1.0)
        bx = fig.add_axes((0.655, 0.1, 0.32, 0.3))
        chart(bx, "Induced drag CDi", "iteration (trim, then least drag)")
        bx.axvline(len(trim) - 1, color="#c2c2c2", lw=1)
        for x, text, ha in ((len(trim) - 1.3, "trim", "right"),
                            (len(trim) - 0.7, "least drag", "left")):
            bx.text(x, cdi.min(), text, ha=ha, va="bottom", fontsize=12, color=INK_2)
        hist = history_chart(bx, cdi)

        def update(s):
            el.set_data(centres, s["ellipse"])
            wg.set_data(centres, s["wing"])
            tl.set_data(centres, s["tail"])
            hist(s)
        return update

    def bar(fig, rect):
        cp_bar(fig, rect, 1.0)

    note = (f"Twist and tailplane setting drawn {shown}× larger; the aircraft is shown in "
            f"the wind's frame, wind from the left.")
    title = "A whole aircraft, trimmed for least induced drag"
    film("aircraft", title, keys, camera, paint, layout, bar, counts=steps(keys, lo=6, hi=22),
         note=note)
    still("aircraft", title,
          [(trimmed, "Trimmed, wing untwisted\nCDi %.6f" % trimmed["CDi"]),
           (last, "Optimized\nCDi %.6f, %s" % (last["CDi"],
                                               signed(last["CDi"] / trimmed["CDi"] - 1, ".1%")))],
          camera, paint, bar, size=(1100, 760), note=note)


CASES = {"twist": twist, "inverse": inverse, "bending": bending, "tower": tower,
         "aircraft": aircraft}


def main() -> None:
    names = sys.argv[1:] or list(CASES)
    FILMS.mkdir(parents=True, exist_ok=True)
    for name in names:
        if not (OUT / name).exists():
            print(f"{name}: no results; run its script first")
            continue
        print(name)
        CASES[name]()


if __name__ == "__main__":
    main()
