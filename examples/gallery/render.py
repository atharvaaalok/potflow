"""Renders the gallery's pictures from run.py's results.

    python render.py              # every case run.py has written
    python render.py aircraft     # some of them

Writes output/<case>/*.png. 3D scenes are drawn by PyVista (VTK) off screen; titles, colour bars
and the 2D charts by Matplotlib.

Colours: one blue-grey-red scale for the pressure coefficient Cp everywhere, on bodies and in the
flow: grey at Cp = 0 (the freestream's pressure), red up to stagnation (Cp = 1), blue for suction
(dark blue is the strongest suction shown; lower values saturate). Blue is where the flow runs
faster than the freestream, red where it is slower. Grey without shading: the inside of a body.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT = Path(__file__).resolve().parent / "output"

INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
BODY, GROUND = "#c9c9c9", "#f2f2f2"
# Blue arm (from the darkest), neutral grey, red arm (to the darkest): equal steps per arm.
BLUE = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
RED = ["#fbd3d1", "#f6a8a5", "#f07b7b", "#ec4647", "#c93131", "#a12425", "#761a1b"]
CP_MAP = LinearSegmentedColormap.from_list("cp", BLUE + ["#efefef"] + RED)
SPEED_MAP = CP_MAP.reversed()  # speed / freestream speed: blue faster, red slower

CP_LABEL = ("Pressure coefficient Cp   (blue: suction, faster flow;  red: pressure, slower flow;  "
            "1: stagnation)")

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": "#c2c2c2",
})

pv.global_theme.font.color = INK


# --- data -----------------------------------------------------------------------------------------

def _summary(name: str) -> dict:
    return json.loads((OUT / name / "summary.json").read_text())


def _surface(name: str) -> pv.PolyData:
    """The body with cp as point data too (averaged from the panels), for smooth colouring."""
    s = pv.read(OUT / name / "surface.vtp")
    s.point_data["cp"] = s.cell_data_to_point_data().point_data["cp"]
    return s


def _flow(name: str) -> pv.ImageData:
    return pv.read(OUT / name / "flow.vti")


def _above_ground(mesh):
    return mesh.clip(normal="-z", origin=(0, 0, 0))


def _cp_scalars(cp, suction: float) -> np.ndarray:
    """cp mapped to [0, 1]: 0 at -suction, 0.5 at 0, 1 at stagnation; NaN stays NaN."""
    norm = TwoSlopeNorm(vmin=-suction, vcenter=0.0, vmax=1.0)
    return np.clip(np.ma.filled(norm(np.asarray(cp, dtype=float)), np.nan), 0, 1)


def _add_cp(pl, mesh, suction, **kw):
    """Draws mesh coloured by its cp point data."""
    mesh = mesh.copy()
    mesh.point_data["c"] = _cp_scalars(mesh.point_data["cp"], suction)
    pl.add_mesh(mesh, scalars="c", cmap=CP_MAP, clim=(0, 1), show_scalar_bar=False,
                nan_color=BODY, ambient=0.45, diffuse=0.6, **kw)


def _lines(pl, flow, seeds, suction, radius):
    """Streamlines from the seeds, as tubes coloured by cp."""
    _add_cp(pl, _streamlines(flow, seeds).tube(radius=radius), suction, smooth_shading=True)


def _streamlines(flow, seeds, max_steps=4000):
    lines = flow.streamlines_from_source(
        pv.PolyData(np.asarray(seeds, dtype=float)), vectors="velocity",
        integration_direction="forward", initial_step_length=0.3, max_step_length=0.5,
        max_steps=max_steps, terminal_speed=1e-3, compute_vorticity=False)
    return lines


# --- drawing ---------------------------------------------------------------------------------------

def _plotter(size):
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("white")
    pl.enable_anti_aliasing("ssaa")
    return pl


def _shoot(pl, camera) -> np.ndarray:
    pl.camera_position = [camera["position"], camera["focus"], camera.get("up", (0, 0, 1))]
    if camera.get("parallel"):
        pl.enable_parallel_projection()
    if "zoom" in camera:
        pl.camera.zoom(camera["zoom"])
    img = pl.screenshot(return_img=True)
    pl.close()
    return _trim(img)


def _trim(img: np.ndarray, pad: int = 24) -> np.ndarray:
    """Crops white margins, keeping `pad` pixels."""
    ink = np.any(img < 250, axis=2)
    rows, cols = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    if len(rows) == 0:
        return img
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad, img.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad, img.shape[1])
    return img[r0:r1, c0:c1]


def _add_body(pl, surface, *, cp_suction=None, ground=False):
    s = _above_ground(surface) if ground else surface
    if cp_suction is None:
        pl.add_mesh(s, color=BODY, smooth_shading=True, split_sharp_edges=True, ambient=0.3,
                    diffuse=0.75)
    else:
        _add_cp(pl, s, cp_suction, smooth_shading=True, split_sharp_edges=True)


def _add_ground(pl, x, y):
    pl.add_mesh(pv.Plane(center=((x[0] + x[1]) / 2, (y[0] + y[1]) / 2, 0), direction=(0, 0, 1),
                         i_size=x[1] - x[0], j_size=y[1] - y[0]), color=GROUND, ambient=0.75,
                diffuse=0.25)


def _cp_bar(fig, rect, suction, label=CP_LABEL):
    """A horizontal colour bar for cp, from -suction (saturating below) to stagnation."""
    norm = TwoSlopeNorm(vmin=-suction, vcenter=0.0, vmax=1.0)
    ticks = sorted({-suction, -suction / 2, 0.0, 0.5, 1.0})
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CP_MAP), cax=fig.add_axes(rect),
                      orientation="horizontal", ticks=ticks, extend="min")
    cb.set_label(label, fontsize=9.5, color=INK_2)
    cb.ax.set_xticklabels([f"{t:g}" for t in ticks])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9.5)


def _figure(img, path, title, subtitle, suction, note=None, bar=None):
    """Puts a rendered image under a title, subtitle and note, with a cp colour bar below (or
    bar(fig, rect)'s)."""
    h, w = img.shape[:2]
    width = 12.0
    head = 0.95 if note else 0.72
    img_h = min(width * h / w, 7.0)
    img_w = img_h * w / h
    total = head + img_h + 0.85
    fig = plt.figure(figsize=(width, total), dpi=200)
    ax = fig.add_axes(((1 - img_w / width) / 2, 0.85 / total, img_w / width, img_h / total))
    ax.imshow(img)
    ax.axis("off")
    fig.text(0.02, 1 - 0.18 / total, title, fontsize=15, weight="bold", va="top")
    fig.text(0.02, 1 - 0.48 / total, subtitle, fontsize=10.5, color=INK_2, va="top")
    if note:
        fig.text(0.02, 1 - 0.70 / total, note, fontsize=10.5, color=INK_2, va="top")
    rect = (0.28, 0.45 / total, 0.44, 0.13 / total)
    bar(fig, rect) if bar else _cp_bar(fig, rect, suction)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path.relative_to(OUT.parent), flush=True)


def _plane(flow, surface, path, title, subtitle, suction, seeds_z, x_seed, *, ground=False,
           note=None, window=None):
    """The flow's pressure in the symmetry plane y = 0, with streamlines from a vertical line of
    seeds upstream and the body's section in grey."""
    nx, ny, nz = flow.dimensions
    (x0, y0, z0), h = flow.origin, flow.spacing[0]
    j = int(round(-y0 / h))  # run.py keeps a grid plane at y = 0
    shape = (nz, ny, nx)
    cp = np.asarray(flow.point_data["cp"], dtype=float).reshape(shape)[:, j, :]
    v = np.asarray(flow.point_data["velocity"], dtype=float).reshape(shape + (3,))[:, j, :, :]
    inside = np.asarray(flow.point_data["inside"]).reshape(shape)[:, j, :].astype(bool)
    # Inside points take their outside neighbours' mean, a few cells deep, so that colours run up
    # to the body's outline (drawn over them) instead of stopping a grid cell short of it.
    filled = np.where(inside, np.nan, cp)
    for _ in range(4):
        pad = np.pad(filled, 1, constant_values=np.nan)
        near = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
        count = np.sum(~np.isnan(near), axis=0)
        mean = np.nansum(near, axis=0) / np.maximum(count, 1)
        filled = np.where(np.isnan(filled) & (count > 0), mean, filled)
    x = x0 + np.arange(nx) * h
    z = z0 + np.arange(nz) * h
    norm = TwoSlopeNorm(vmin=-suction, vcenter=0.0, vmax=1.0)
    width = 12.0
    xr, zr = window or ((x[0], x[-1]), (0.0 if ground else z[0], z[-1]))
    img_h = width * 0.94 * (zr[1] - zr[0]) / (xr[1] - xr[0])
    head = 0.95 if note else 0.72
    total = head + img_h + 1.25
    fig = plt.figure(figsize=(width, total), dpi=200)
    ax = fig.add_axes((0.04, 1.25 / total, 0.94, img_h / total))
    ax.imshow(np.ma.masked_invalid(filled), origin="lower", cmap=CP_MAP, norm=norm,
              extent=(x[0] - h / 2, x[-1] + h / 2, z[0] - h / 2, z[-1] + h / 2),
              interpolation="bilinear")
    section = surface.slice(normal="y", origin=(0, 0, 0)).strip(join=True)
    for line in section.cell:
        p = np.asarray(line.points)
        ax.fill(p[:, 0], p[:, 2], color=BODY, lw=0.8, ec="#9a9a9a", zorder=3)
    seeds = np.c_[np.full(len(seeds_z), x_seed), seeds_z]
    ax.streamplot(x, z, v[..., 0], v[..., 2],
                  start_points=seeds, color=INK, linewidth=0.8, arrowsize=0.8,
                  broken_streamlines=False, integration_direction="forward", zorder=2)
    if ground:
        ax.axhline(0, color="#9a9a9a", lw=2.5, zorder=4)
    ax.set_xlim(*xr)
    ax.set_ylim(*zr)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.02, 1 - 0.18 / total, title, fontsize=15, weight="bold", va="top")
    fig.text(0.02, 1 - 0.48 / total, subtitle, fontsize=10.5, color=INK_2, va="top")
    if note:
        fig.text(0.02, 1 - 0.70 / total, note, fontsize=10.5, color=INK_2, va="top")
    _cp_bar(fig, (0.28, 0.45 / total, 0.44, 0.13 / total), suction)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path.relative_to(OUT.parent), flush=True)


def _subtitle(s: dict, extra: str = "") -> str:
    where = {"metal": "Apple GPU (Metal)", "cuda": "NVIDIA GPU", "cpu": "CPU"}[
        s["backend"].split("-")[0]]
    text = (f"{s['panels']:,} panels  ·  {s['iterations']} GMRES iterations  ·  "
            f"solved in {s['seconds']['solve']:.2f} s on the M4 Max {where}")
    return text + (f"  ·  {extra}" if extra else "")


# --- the cases -------------------------------------------------------------------------------------

def sphere():
    s, surf, flow = _summary("sphere"), _surface("sphere"), _flow("sphere")
    out = OUT / "sphere"
    pl = _plotter((2200, 1600))
    _add_body(pl, surf, cp_suction=1.25)
    img = _shoot(pl, dict(position=(0.0, -5.5, 1.6), focus=(0, 0, 0), zoom=0.85))
    _figure(img, out / "cp.png", "Sphere: pressure on the surface", _subtitle(s, "flow from the left"),
            1.25, "Exact solution: Cp = 1 at the front and back, -1.25 around the equator.")

    _plane(flow, surf, out / "flow.png", "Sphere: pressure and streamlines in the centre plane",
           _subtitle(s, "flow from the left"), 1.25, np.linspace(-2.1, 2.1, 29) + 1e-3, -2.95,
           note="Exact solution: 1.5 times the freestream speed at the equator (Cp = -1.25).")

    # Cp against the exact solution, along the panels near the plane y = 0.
    c = np.asarray(surf.cell_centers().points)
    cp = np.asarray(surf.cell_data["cp"])
    band = np.abs(c[:, 1]) < 0.02
    theta = np.degrees(np.arccos(np.clip(-c[band, 0] / np.linalg.norm(c[band], axis=1), -1, 1)))
    t = np.linspace(0, 180, 361)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    ax.plot(t, 1 - 2.25 * np.sin(np.radians(t)) ** 2, color="#257de0", lw=2, label="Exact")
    ax.plot(theta, cp[band], "o", ms=4.5, color="#f47230", mec="white", mew=0.6,
            label=f"potflow: {band.sum()} panels near the centre plane")
    ax.set_xlabel("Angle from the front stagnation point (degrees)")
    ax.set_ylabel("Cp")
    ax.set_xticks(range(0, 181, 30))
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper center")
    rms = np.sqrt(np.mean((cp[band] - (1 - 2.25 * np.sin(np.radians(theta)) ** 2)) ** 2))
    ax.set_title(f"Sphere: potflow against the exact solution  (RMS difference {rms:.4f})",
                 loc="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout()
    fig.savefig(out / "cp_exact.png", facecolor="white")
    plt.close(fig)
    print("wrote", (out / "cp_exact.png").relative_to(OUT.parent), flush=True)


def aircraft():
    s, surf, flow = _summary("aircraft"), _surface("aircraft"), _flow("aircraft")
    out = OUT / "aircraft"
    extra = f"CL = {s['CL']:.2f} at 4° angle of attack"
    note = ("The wakes meet the fuselage along the wing and tail roots, so its pressure stays smooth "
            "behind them.")
    for name, z, title in (("cp", 10.5, "upper"), ("cp_below", -9.0, "lower")):
        pl = _plotter((2600, 1700))
        _add_body(pl, surf, cp_suction=1.5)
        img = _shoot(pl, dict(position=(-5.5, -13.5, z), focus=(6.3, 0.3, -0.4), zoom=1.25))
        _figure(img, out / f"{name}.png", f"Light aircraft: pressure on the {title} surface",
                _subtitle(s, extra), 1.5, note)

    _crossflow(flow, surf, 13.0, out / "crossflow.png", s, extra)


def _crossflow(flow, surface, x_plane, path, s, extra):
    """The aircraft's trailing vortices: the flow across a plane behind it (freestream removed),
    over the pressure there, with the aircraft seen from behind."""
    nx, ny, nz = flow.dimensions
    (x0, y0, z0), h = flow.origin, flow.spacing[0]
    i = int(round((x_plane - x0) / h))
    shape = (nz, ny, nx)
    cp = np.asarray(flow.point_data["cp"], dtype=float).reshape(shape)[:, :, i]
    v = np.asarray(flow.point_data["velocity"], dtype=float).reshape(shape + (3,))[:, :, i]
    wind = np.asarray(s["wind"])
    y = y0 + np.arange(ny) * h
    z = z0 + np.arange(nz) * h
    suction = 0.5
    norm = TwoSlopeNorm(vmin=-suction, vcenter=0.0, vmax=1.0)
    fig = plt.figure(figsize=(12, 6.5), dpi=200)
    ax = fig.add_axes((0.06, 0.19, 0.92, 0.60))
    ax.imshow(cp, origin="lower", cmap=CP_MAP, norm=norm, interpolation="bilinear",
              extent=(y[0] - h / 2, y[-1] + h / 2, z[0] - h / 2, z[-1] + h / 2))
    tri = np.asarray(surface.points)[np.asarray(surface.regular_faces)][:, :, 1:]
    from matplotlib.collections import PolyCollection
    ax.add_collection(PolyCollection(tri, facecolor=BODY, edgecolor="none", alpha=0.35, zorder=2))
    ax.streamplot(y, z, v[..., 1] - wind[1], v[..., 2] - wind[2], color=INK, linewidth=0.6,
                  density=2.6, arrowsize=0.6, zorder=3)
    ax.set_xlim(-8.5, 8.5)
    ax.set_ylim(-2.5, 3.5)
    ax.set_aspect("equal")
    ax.set_xlabel("y (m)")
    ax.set_ylabel("z (m)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.02, 0.975, "Light aircraft: the flow across a plane behind it", fontsize=15,
             weight="bold", va="top")
    fig.text(0.02, 0.925, _subtitle(s, extra), fontsize=10.5, color=INK_2, va="top")
    fig.text(0.02, 0.885, f"Seen from behind, {x_plane - 12.2:.1f} m past the tail, freestream "
             "removed: the crossflow circles the wakes' edges, the trailing vortices.\nThe wing's "
             "two roll up at its tips, with downwash between them.", fontsize=10.5, color=INK_2,
             va="top")
    _cp_bar(fig, (0.28, 0.065, 0.44, 0.025), suction, "Pressure coefficient Cp in the plane   "
            "(blue: low pressure in the vortex cores)")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path.relative_to(OUT.parent), flush=True)


def quadcopter():
    s, surf, flow = _summary("quadcopter"), _surface("quadcopter"), _flow("quadcopter")
    out = OUT / "quadcopter"
    wind = "flow from the front and 10° below (nose pitched down)"
    pl = _plotter((2400, 1600))
    _add_body(pl, surf, cp_suction=2.5)
    img = _shoot(pl, dict(position=(-0.55, -0.55, 0.42), focus=(0.0, 0.0, -0.01), zoom=1.1))
    _figure(img, out / "cp.png", "Quadcopter in forward flight: pressure", _subtitle(s, wind),
            2.5)
    pl = _plotter((2400, 1600))
    _add_body(pl, surf)
    # One rake of seeds, low enough upstream that the rising freestream carries it through the
    # arms and the body.
    y = np.linspace(-0.27, 0.27, 37)
    _lines(pl, flow, np.c_[np.full_like(y, -0.38), y, np.full_like(y, -0.062)], 2.5,
           radius=0.0012)
    img = _shoot(pl, dict(position=(-0.42, -0.50, 0.55), focus=(0.06, 0.0, 0.0), zoom=1.5))
    _figure(img, out / "streamlines.png", "Quadcopter: streamlines", _subtitle(s, wind),
            2.5, "Streamlines coloured by pressure.")


def ahmed():
    s, surf, flow = _summary("ahmed"), _surface("ahmed"), _flow("ahmed")
    out = OUT / "ahmed"
    note = "Potential flow stays attached: there is no separated wake behind the slant."
    pl = _plotter((2400, 1500))
    _add_ground(pl, (-0.3, 1.4), (-0.4, 0.4))
    _add_body(pl, surf, cp_suction=3.0, ground=True)
    img = _shoot(pl, dict(position=(-0.9, -1.45, 0.85), focus=(0.5, 0.0, 0.17), zoom=1.05))
    _figure(img, out / "cp.png", "Ahmed body (25° slant) on the ground: pressure",
            _subtitle(s, "flow from the front"), 3.0, note)
    _plane(flow, surf, out / "flow.png", "Ahmed body: pressure and streamlines in the centre plane",
           _subtitle(s, "flow from the left"), 3.0, np.linspace(0.012, 0.58, 26), -0.44,
           ground=True, note=note)


def buildings():
    s, surf = _summary("buildings"), _surface("buildings")
    out = OUT / "buildings"
    wind = "wind from the left, 20° off the x axis"
    pl = _plotter((2600, 1700))
    _add_ground(pl, (-200, 230), (-150, 160))
    _add_body(pl, surf, cp_suction=3.0, ground=True)
    img = _shoot(pl, dict(position=(-360, -450, 360), focus=(0, 0, 55), zoom=1.0))
    _figure(img, out / "cp.png", "City block: wind pressure on the buildings",
            _subtitle(s, wind), 3.0)

    # Pedestrian-level wind: speed 2 m above the ground, with streamlines.
    g = pv.read(OUT / "buildings" / "ground.vti")
    nx, ny = g.dimensions[0], g.dimensions[1]
    v = np.asarray(g.point_data["velocity"], dtype=float).reshape(ny, nx, 3)
    inside = np.asarray(g.point_data["inside"]).reshape(ny, nx).astype(bool)
    speed = np.linalg.norm(v, axis=2)
    x = g.origin[0] + np.arange(nx) * g.spacing[0]
    y = g.origin[1] + np.arange(ny) * g.spacing[1]
    norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=1.6)
    fig, ax = plt.subplots(figsize=(11, 8.6), dpi=200)
    im = ax.imshow(np.ma.masked_where(inside, speed), origin="lower", cmap=SPEED_MAP, norm=norm,
                   extent=(x[0], x[-1], y[0], y[-1]), interpolation="bilinear")
    ax.contourf(x, y, inside.astype(float), levels=[0.5, 1.5], colors=[BODY])
    ax.streamplot(x, y, np.where(inside, np.nan, v[..., 0]), np.where(inside, np.nan, v[..., 1]),
                  color=INK, linewidth=0.6, density=1.6, arrowsize=0.7)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.09, extend="max",
                      ticks=[0, 0.5, 1, 1.3, 1.6])
    cb.set_label("Wind speed / freestream speed, 2 m above the ground   (blue: faster, "
                 "red: slower than the freestream)", fontsize=10, color=INK_2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    ax.set_title("City block: wind at pedestrian height\n", loc="left", fontsize=15,
                 weight="bold", color=INK)
    ax.text(0, 1.015, _subtitle(s, wind + "; grey: buildings"), transform=ax.transAxes,
            fontsize=10, color=INK_2)
    fig.savefig(out / "pedestrian_wind.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", (out / "pedestrian_wind.png").relative_to(OUT.parent), flush=True)


def box():
    s, surf, flow = _summary("box"), _surface("box"), _flow("box")
    out = OUT / "box"
    note = "Suction peaks at the sharp edges, where potential flow's velocity is infinite."
    pl = _plotter((2200, 1500))
    _add_ground(pl, (-1.6, 2.2), (-1.3, 1.3))
    _add_body(pl, surf, cp_suction=3.0, ground=True)
    img = _shoot(pl, dict(position=(-2.8, -3.4, 2.6), focus=(0.1, 0.0, 0.35), zoom=1.1))
    _figure(img, out / "cp.png", "1 m cube on the floor: pressure",
            _subtitle(s, "flow from the front"), 3.0, note)
    _plane(flow, surf, out / "flow.png", "1 m cube: pressure and streamlines in the centre plane",
           _subtitle(s, "flow from the left"), 3.0, np.linspace(0.02, 2.0, 28), -1.98,
           ground=True, note=note)


def table():
    s, surf, flow = _summary("table"), _surface("table"), _flow("table")
    out = OUT / "table"
    pl = _plotter((2400, 1500))
    _add_ground(pl, (-1.3, 1.9), (-0.95, 0.95))
    _add_body(pl, surf, cp_suction=1.5, ground=True)
    img = _shoot(pl, dict(position=(-2.4, -2.6, 1.8), focus=(0.0, 0.0, 0.42), zoom=1.1))
    _figure(img, out / "cp.png", "Table on the floor: pressure",
            _subtitle(s, "flow from the front"), 1.5)
    _plane(flow, surf, out / "flow.png", "Table: pressure and streamlines in the centre plane",
           _subtitle(s, "flow from the left"), 1.0, np.linspace(0.02, 1.4, 30), -1.55,
           ground=True, note="The flow divides at the table top's front edge; some of it runs "
           "underneath, between the legs.")


CASES = {f.__name__: f for f in (sphere, aircraft, quadcopter, ahmed, buildings, box, table)}

if __name__ == "__main__":
    for name in sys.argv[1:] or [n for n in CASES if (OUT / n / "summary.json").exists()]:
        CASES[name]()
