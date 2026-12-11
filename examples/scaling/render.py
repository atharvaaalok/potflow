"""Draws the study's pictures from the surfaces and flow planes run.py saved (--save).

    python render.py              # every picture whose data is there
    python render.py hero city    # some of them

Writes output/figures/<name>.webp. One encoding throughout, as in the gallery: the pressure
coefficient on blue (suction, faster flow) to grey (the freestream's pressure) to red (up to
stagnation), and speed in the flow the same way round (blue faster than the freestream, red
slower). Bodies sit on a deep navy ground; wakes are thin ribbons that fade downstream.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.path import Path as Polygon  # noqa: E402
from PIL import Image  # noqa: E402

from cases import HERE, _section, _turn, city_layout, formation_layout  # noqa: E402
from diagnostics import trailing_edges  # noqa: E402

OUT = HERE / "output"
FIG = OUT / "figures"

NAVY, NAVY_TOP = "#0b1433", "#1d2b55"
INK, INK_2 = "#e9edf7", "#9aa6c4"
BODY = "#c9ccd6"
BLUE = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
RED = ["#fbd3d1", "#f6a8a5", "#f07b7b", "#ec4647", "#c93131", "#a12425", "#761a1b"]
CP_MAP = LinearSegmentedColormap.from_list("cp", BLUE + ["#efefef"] + RED)
SPEED_MAP = CP_MAP.reversed()
ICE = LinearSegmentedColormap.from_list("ice", [NAVY, "#1f4b86", "#3f8fd2", "#9fd3f5", "#f2fbff"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": "#3a4670",
    "figure.facecolor": NAVY, "axes.facecolor": NAVY, "savefig.facecolor": NAVY,
})


# ---- data ---------------------------------------------------------------------------------------

def _meta(case: str) -> dict:
    z = np.load(OUT / "meshes" / f"{case}.npz")
    return json.loads(str(z["meta"]))


def _saved(case: str, backend: str = "cpu"):
    path = OUT / "surfaces" / f"{case}-{backend}.npz"
    if not path.exists():
        path = OUT / "surfaces" / f"{case}-cuda.npz"
    return np.load(path) if path.exists() else None


def _surface(z) -> pv.PolyData:
    f = z["faces"].astype(np.int64)
    s = pv.PolyData(z["vertices"].astype(float),
                    np.hstack([np.full((len(f), 1), 3), f]).ravel())
    s.cell_data["cp"] = z["cp"]
    s.point_data["cp"] = s.cell_data_to_point_data().point_data["cp"]
    return s


def _field(z, meta) -> np.ndarray:
    n1, n2 = meta["field"]["counts"]
    return z["field"].reshape(n2, n1, 3)


# ---- drawing ------------------------------------------------------------------------------------

def _cp_scalars(cp, suction: float) -> np.ndarray:
    norm = TwoSlopeNorm(vmin=-suction, vcenter=0.0, vmax=1.0)
    return np.clip(np.ma.filled(norm(np.asarray(cp, dtype=float)), np.nan), 0, 1)


def _plotter(size):
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background(NAVY, top=NAVY_TOP)
    pl.enable_anti_aliasing("ssaa")
    return pl


def _add_cp(pl, s, suction, **kw):
    s = s.copy()
    s.point_data["c"] = _cp_scalars(s.point_data["cp"], suction)
    pl.add_mesh(s, scalars="c", cmap=CP_MAP, clim=(0, 1), show_scalar_bar=False,
                smooth_shading=True, split_sharp_edges=True, ambient=0.32, diffuse=0.7,
                specular=0.12, specular_power=18, **kw)


def _wakes(pl, s, direction, length, segments=24, opacity=0.26, every=1):
    """The wakes as ribbons from the trailing edges, fading to nothing over `length`."""
    edges, _ = trailing_edges(np.asarray(s.points), s.faces.reshape(-1, 4)[:, 1:], direction)
    edges = edges[::every]
    if len(edges) == 0:
        return
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    t = np.linspace(0, 1, segments + 1)
    a, b = edges[:, 0], edges[:, 1]
    pa = a[:, None, :] + length * t[None, :, None] * d
    pb = b[:, None, :] + length * t[None, :, None] * d
    pts = np.concatenate([pa.reshape(-1, 3), pb.reshape(-1, 3)])
    k = len(edges) * (segments + 1)
    idx = np.arange(len(edges))[:, None] * (segments + 1) + np.arange(segments)[None, :]
    quads = np.stack([idx, idx + 1, idx + 1 + k, idx + k], -1).reshape(-1, 4)
    rib = pv.PolyData(pts, np.hstack([np.full((len(quads), 1), 4), quads]).ravel())
    rib.point_data["s"] = np.concatenate([np.tile(t, len(edges))] * 2)
    pl.add_mesh(rib, scalars="s", cmap=LinearSegmentedColormap.from_list("w", [INK, INK]),
                opacity=[opacity, opacity * 0.45, opacity * 0.18, opacity * 0.05, 0.0],
                show_scalar_bar=False, lighting=False)


def _shoot(pl, position, focus, up=(0, 0, 1), zoom=1.0, parallel=False) -> np.ndarray:
    pl.camera_position = [position, focus, up]
    if parallel:
        pl.enable_parallel_projection()
    pl.camera.zoom(zoom)
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def _save(img: np.ndarray, name: str, quality: int = 86) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(FIG / f"{name}.webp", quality=quality, method=6)
    print(f"  {name}.webp {img.shape[1]}x{img.shape[0]}", flush=True)


def _savefig(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    _save(img, name)


def _speed_ax(ax, x, y, speed, mask, vx, vy, *, lines=True, density=2.2, lw=0.55):
    norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=1.8)
    ax.imshow(np.ma.masked_where(mask, speed), origin="lower", cmap=SPEED_MAP, norm=norm,
              extent=(x[0], x[-1], y[0], y[-1]), interpolation="bilinear", aspect="equal")
    if lines:
        ax.streamplot(x, y, np.where(mask, np.nan, vx), np.where(mask, np.nan, vy),
                      color=(1, 1, 1, 0.55), linewidth=lw, density=density, arrowsize=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


# ---- pictures -----------------------------------------------------------------------------------

def aircraft_hero(level="11.3"):
    z = _saved(f"aircraft-{level}")
    if z is None:
        return
    s = _surface(z)
    pl = _plotter((3000, 1500))
    _add_cp(pl, s, 1.5)
    _wakes(pl, s, (1, 0, 0), 16.0)
    _save(_shoot(pl, (-6.5, -15.5, 9.0), (8.0, 0.0, -0.6), zoom=1.35), "aircraft-hero")


def aircraft_filmstrip(levels=("1", "2", "4", "8")):
    """The same wing-fuselage junction at each size, with its panels' edges."""
    for level in levels:
        z = _saved(f"aircraft-{level}")
        if z is None:
            continue
        s = _surface(z)
        box = s.clip_box((3.6, 5.4, -0.2, 1.6, -1.2, 0.6), invert=False)
        pl = _plotter((1200, 900))
        box.point_data["c"] = _cp_scalars(box.point_data["cp"], 1.5)
        pl.add_mesh(box, scalars="c", cmap=CP_MAP, clim=(0, 1), show_scalar_bar=False,
                    show_edges=True, edge_color="#0b1433", line_width=0.6, ambient=0.35,
                    diffuse=0.7)
        _save(_shoot(pl, (3.4, -1.0, 1.4), (4.5, 0.75, -0.25), zoom=1.0),
              f"aircraft-mesh-{level}")


def aircraft_crossflow(level="4"):
    """The flow across a plane behind the tail: the wakes' swirl."""
    case = f"aircraft-{level}"
    z = _saved(case)
    if z is None:
        return
    meta = _meta(case)
    f = _field(z, meta)
    o, u, v = (np.asarray(meta["field"][k]) for k in ("origin", "u", "v"))
    n1, n2 = meta["field"]["counts"]
    y = o[1] + np.linspace(0, u[1], n1)
    zz = o[2] + np.linspace(0, v[2], n2)
    vel = f / np.linalg.norm(z["velocity"])
    side = np.hypot(vel[..., 1], vel[..., 2])
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=200)
    ax.imshow(side, origin="lower", cmap=ICE, vmin=0, vmax=0.25, aspect="equal",
              extent=(y[0], y[-1], zz[0], zz[-1]), interpolation="bilinear")
    ax.streamplot(y, zz, vel[..., 1], vel[..., 2], color=(1, 1, 1, 0.5), linewidth=0.5,
                  density=2.6, arrowsize=0.4)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    _savefig(fig, "aircraft-crossflow")


def _element_polygons(layout, elements):
    from cases import FLAP, MAIN, SLAT

    out = []
    for (code, chord, _), key in ((SLAT, "slat"), (MAIN, "main"), (FLAP, "flap")):
        if key not in elements:
            continue
        e = layout[key]
        out.append(_turn(_section(code, chord), e["rotate"], np.array(e["pivot"])) + e["shift"])
    return out


def highlift_slices(levels=("2", "2-0.25", "2-1s")):
    """Mid-span sections: flow speed and streamlines through the slots."""
    for level in levels:
        case = f"highlift-{level}"
        z = _saved(case)
        if z is None:
            continue
        meta = _meta(case)
        f = _field(z, meta) / np.linalg.norm(z["velocity"])
        o, u, v = (np.asarray(meta["field"][k]) for k in ("origin", "u", "v"))
        n1, n2 = meta["field"]["counts"]
        x = o[0] + np.linspace(0, u[0], n1)
        y = o[2] + np.linspace(0, v[2], n2)
        gx, gy = np.meshgrid(x, y)
        mask = np.zeros(gx.shape, bool)
        polys = _element_polygons(meta["info"]["layout"], meta["info"]["elements"])
        for p in polys:
            mask |= Polygon(p).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        fig, ax = plt.subplots(figsize=(12, 6), dpi=200)
        _speed_ax(ax, x, y, np.linalg.norm(f, axis=-1), mask, f[..., 0], f[..., 2],
                  density=3.0, lw=0.5)
        for p in polys:
            ax.fill(p[:, 0], p[:, 1], color=BODY, lw=0)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        fig.subplots_adjust(0, 0, 1, 1)
        _savefig(fig, f"highlift-slice-{level}")


def highlift_3d(level="3"):
    z = _saved(f"highlift-{level}")
    if z is None:
        return
    s = _surface(z)
    a = np.radians(12)
    pl = _plotter((2400, 1400))
    _add_cp(pl, s, 4.0)
    _wakes(pl, s, (np.cos(a), 0, np.sin(a)), 2.5, opacity=0.3)
    _save(_shoot(pl, (-1.6, -4.6, 2.4), (0.6, 0.0, -0.05), zoom=1.25), "highlift-3d")


def pair_slices(levels=("0.1", "-0.04")):
    """Side views of the tandem: the leader's wake passing over (or through) the follower."""
    for level in levels:
        case = f"pair-{level}"
        z = _saved(case)
        if z is None:
            continue
        meta = _meta(case)
        f = _field(z, meta) / np.linalg.norm(z["velocity"])
        o, u, v = (np.asarray(meta["field"][k]) for k in ("origin", "u", "v"))
        n1, n2 = meta["field"]["counts"]
        x = o[0] + np.linspace(0, u[0], n1)
        y = o[2] + np.linspace(0, v[2], n2)
        gx, gy = np.meshgrid(x, y)
        sec = _section("2412", 1.0)
        top = sec[:, 1].max()
        off = meta["info"]["offset"]
        polys = [sec, sec + [3.0, -(off + top)]]
        mask = np.zeros(gx.shape, bool)
        for p in polys:
            mask |= Polygon(p).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        fig, ax = plt.subplots(figsize=(12, 3.6), dpi=200)
        _speed_ax(ax, x, y, np.linalg.norm(f, axis=-1), mask, f[..., 0], f[..., 2],
                  lines=False)
        for p in polys:
            ax.fill(p[:, 0], p[:, 1], color=BODY, lw=0)
        ax.plot([1.0, x[-1]], [0.0, 0.0], color=INK, lw=1.0, ls=(0, (4, 3)), alpha=0.8)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        fig.subplots_adjust(0, 0, 1, 1)
        _savefig(fig, f"pair-slice-{level}")
        s = _surface(z)
        pl = _plotter((1800, 1000))
        _add_cp(pl, s, 2.0)
        _wakes(pl, s, (1, 0, 0), 4.0, opacity=0.3)
        _save(_shoot(pl, (0.0, -6.5, 3.2), (2.4, 0.0, -0.1), zoom=1.3), f"pair-3d-{level}")


def formation_plan(level="49-2"):
    case = f"formation-{level}"
    z = _saved(case)
    if z is None:
        return
    s = _surface(z)
    pl = _plotter((2400, 2000))
    _add_cp(pl, s, 1.5)
    _wakes(pl, s, (1, 0, 0), 9.0, opacity=0.25, every=2)
    spots = np.array(formation_layout(int(level.split("-")[0])))
    c = spots.mean(axis=0)
    _save(_shoot(pl, (c[0] - 14, c[1] - 30, 26), (c[0] + 1, c[1], -0.6), zoom=1.15),
          "formation-3d")


def city_pictures(level="40-b"):
    case = f"city-{level}"
    z = _saved(case)
    if z is None:
        return
    meta = _meta(case)
    s = _surface(z)
    k = int(level.split("-")[0])
    span = k * 40.0
    pl = _plotter((3000, 1700))
    _add_cp(pl, s, 1.5)
    ground = pv.Plane(center=(0, 0, 0), direction=(0, 0, 1), i_size=span * 1.4,
                      j_size=span * 1.4)
    pl.add_mesh(ground, color="#141d3d", ambient=0.9, diffuse=0.1)
    w = np.asarray(z["velocity"], float)
    _save(_shoot(pl, (-w[0] * span * 0.9 - span * 0.25, -w[1] * span * 0.9 - span * 0.55,
                      span * 0.42), (0, 0, 10), zoom=1.15), f"city-3d-{level}")
    # The wind 2 m above the ground, seen from above.
    f = _field(z, meta) / np.linalg.norm(w)
    o, u, v = (np.asarray(meta["field"][key]) for key in ("origin", "u", "v"))
    n1, n2 = meta["field"]["counts"]
    x = o[0] + np.linspace(0, u[0], n1)
    y = o[1] + np.linspace(0, v[1], n2)
    gx, gy = np.meshgrid(x, y)
    mask = np.zeros(gx.shape, bool)
    for p in city_layout(k):
        if p["kind"] == "block":
            mask |= (np.abs(gx - p["cx"]) <= p["wx"] / 2) & (np.abs(gy - p["cy"]) <= p["wy"] / 2)
        else:
            mask |= np.hypot(gx - p["cx"], gy - p["cy"]) <= p["r"]
    fig, ax = plt.subplots(figsize=(11, 11), dpi=220)
    _speed_ax(ax, x, y, np.linalg.norm(f, axis=-1), mask, f[..., 0], f[..., 1], density=3.5,
              lw=0.4)
    ax.imshow(np.ma.masked_where(~mask, np.ones_like(gx)), origin="lower", cmap="Greys",
              vmin=0, vmax=3, extent=(x[0], x[-1], y[0], y[-1]), aspect="equal")
    # The corner the wind enters by: a dozen streets each way, where the flow finds its way in.
    window = 0.3 * (x[-1] - x[0])
    x0 = x[0] if w[0] >= 0 else x[-1] - window
    y0 = y[0] if w[1] >= 0 else y[-1] - window
    ax.set_xlim(x0, x0 + window)
    ax.set_ylim(y0, y0 + window)
    fig.subplots_adjust(0, 0, 1, 1)
    _savefig(fig, f"city-wind-{level}")


def crm_3d(level="4"):
    z = _saved(f"crm-{level}")
    if z is None:
        return
    s = _surface(z)
    s = s.merge(s.reflect((0, 1, 0), point=(0, 0, 0)))  # the half model and its mirror image
    b = np.array(s.bounds).reshape(3, 2)
    size = np.ptp(b, axis=1).max()
    c = b.mean(axis=1)
    pl = _plotter((3000, 1600))
    _add_cp(pl, s, 1.5)
    _wakes(pl, s, (1, 0, 0), size * 0.8, opacity=0.3)
    _save(_shoot(pl, c + size * np.array([-0.55, -0.95, 0.55]), c + size * np.array([0.08, 0, 0]),
                 zoom=1.3), "crm-3d")


def crm_afterbody(level="4"):
    """The afterbody from below and behind, where the wing root's wake runs along the fuselage:
    the streak of spurious suction beside it."""
    z = _saved(f"crm-{level}")
    if z is None:
        return
    s = _surface(z)
    pl = _plotter((2400, 1400))
    _add_cp(pl, s, 3.0)
    _wakes(pl, s, (1, 0, 0), 40.0, opacity=0.3)
    _save(_shoot(pl, (54.0, 14.0, -2.0), (47.0, 1.0, 3.8), zoom=1.0), "crm-afterbody")


def formation_maps(levels=("25-2", "49-2")):
    """Plan views: each wing coloured by its lift against the same wing alone (gold more, plum
    less), flow from left to right."""
    import matplotlib.patches as patches

    solo = OUT / "runs" / "pair-solo-cuda.json"
    if not solo.exists():
        return
    alone = json.loads(solo.read_text())["results"][0]["CL"]
    cmap = LinearSegmentedColormap.from_list("lift", ["#8e3b8f", "#c58fc4", "#e9e4ec", "#e8c46a",
                                                      "#b8860b"])
    for level in levels:
        path = OUT / "runs" / f"formation-{level}-cuda.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        spots = formation_layout(int(level.split("-")[0]))
        n = len(spots)
        ratio = np.array([b[2] * n for b in d["body_CF"][0]]) / alone
        norm = TwoSlopeNorm(vmin=0.6, vcenter=1.0, vmax=1.4)
        xs, ys = np.array([p[0] for p in spots]), np.array([p[1] for p in spots])
        aspect = (np.ptp(ys) + 8) / (np.ptp(xs) + 4)
        fig, ax = plt.subplots(figsize=(10, 10 * aspect), dpi=200)
        for (x, y, _), r in zip(spots, ratio):
            ax.add_patch(patches.FancyBboxPatch((x, y - 3.0), 1.0, 6.0, boxstyle="round,pad=0.05",
                                                color=cmap(norm(r)), lw=0))
            ax.text(x + 0.5, y, f"{r:.2f}", rotation=90, ha="center", va="center", fontsize=7,
                    color="#11151c")
        ax.set_xlim(xs.min() - 2, xs.max() + 3)
        ax.set_ylim(ys.min() - 4, ys.max() + 4)
        ax.set_aspect("equal")
        ax.set_axis_off()
        fig.subplots_adjust(0, 0, 1, 1)
        _savefig(fig, f"formation-map-{level}")


PICTURES = dict(hero=aircraft_hero, filmstrip=aircraft_filmstrip, crossflow=aircraft_crossflow,
                highlift=highlift_3d, slices=highlift_slices, pair=pair_slices,
                formation=formation_plan, maps=formation_maps, city=city_pictures, crm=crm_3d,
                afterbody=crm_afterbody)


def main(names):
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
    for name in names or PICTURES:
        print(name, flush=True)
        PICTURES[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
