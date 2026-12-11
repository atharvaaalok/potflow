"""Gathers the study's runs into one dataset, its tables and its charts.

    python report.py

Reads run.py's records (output/runs/*.json) and writes:
  output/results.json     every run, compact, and what the docs and the page derive from them
  output/tables.md        the docs' tables
  docs/scaling/*.svg      the docs' charts, each in a light and a dark variant
Numbers in the docs come from here only.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
DOCS = HERE.parent.parent / "docs" / "scaling"
MAX_ITERATIONS, TOLERANCE = 500, 1e-6

FAMILIES = {
    "sphere": "Sphere", "wing": "Wing", "aircraft": "Light aircraft",
    "crm": "NASA Common Research Model", "highlift": "High-lift wing",
    "pair": "Tandem wings", "formation": "Formation of wings", "city": "City district",
}
MACHINES = {"cuda": "L40S", "cpu": "c7i", "reference": "c7i (reference)"}

# Chart themes: GitHub's page grounds, the machines' validated hues (dataviz validator: lightness
# band, chroma, CVD separation, contrast), and a one-hue ramp for the pipeline's ordered stages.
THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", ink2="#59636e", grid="#e4e8ec",
                  cuda="#00939a", cpu="#7d5bd8",
                  stages=["#cfd6f6", "#a9b5ee", "#8293e0", "#5f73cc", "#4256ad", "#2d3d86"]),
    "dark": dict(bg="#0d1117", ink="#e6edf3", ink2="#9198a1", grid="#262c36",
                 cuda="#38aeb3", cpu="#a17cf0",
                 stages=["#2d3d86", "#4256ad", "#5f73cc", "#8293e0", "#a9b5ee", "#cfd6f6"]),
}
STAGE_CASE = "aircraft-8"  # the pipeline's split, shown for one case both machines ran
STAGES = [("repair", "Repair"), ("geometry", "Geometry and wakes"), ("setup", "Backend setup"),
          ("solve", "Solve"), ("field", "Flow field (1M points)"), ("gradient", "Gradient")]


# ---- the dataset --------------------------------------------------------------------------------

def _alpha(velocity) -> float:
    return round(math.degrees(math.atan2(velocity[2], velocity[0])), 2)


def _converged(r) -> bool:
    return r["iterations"] < MAX_ITERATIONS and r["residual"] <= TOLERANCE


def compact(d: dict) -> dict:
    """One run as the dataset keeps it."""
    tag = d.get("tag") or ""
    backend = d.get("backend_requested") or d["case"].split("-")[-1]
    out = dict(id=f"{d['case']}-{backend}{'-' + tag if tag else ''}", case=d["case"],
               family=d.get("family", d["case"].split("-")[0]), level=d.get("level"),
               backend=backend, machine=MACHINES.get(backend, backend), tag=tag,
               status=d["status"], panels=(d.get("stats") or {}).get("panels") or d.get("faces"),
               mesh_seconds=d.get("mesh_seconds"))
    if d["status"] != "ok":
        out.update(failed_stage=d.get("failed_stage"), error=(d.get("error") or "")[:300],
                   peak_host_mb=d.get("peak_host_mb") or d.get("time_v_peak_mb"),
                   peak_gpu_mb=d.get("peak_gpu_mb"))
        return out
    s, t, r0 = d["stats"], d["times"], d["results"][0]
    times = {k: t.get(k) for k in ("repair", "geometry", "first", "repeat", "field", "gradient",
                                   "sweep")}
    times["setup"] = max(t["first"] - t["repeat"], 0.0)
    times["solve"] = t["repeat"]
    times["end_to_end"] = t["repair"] + t["geometry"] + t["first"]
    out.update(
        wake_strips=s["wake_strips"], trailing_edges=s["trailing_edges"],
        sheet_panels=s["sheet_panels"], hole_edges=s["hole_edges"],
        oversized_area=s["oversized_area"], repair=s["repair"], bodies=d.get("bodies"),
        backend_name=d.get("backend"), preconditioner=d.get("preconditioner"), times=times,
        sweep_conditions=t.get("sweep_conditions"), field_points=t.get("field_points"),
        peak_host_mb=d["peak_host_mb"], peak_gpu_mb=d.get("peak_gpu_mb"),
        gpu_base_mb=d.get("gpu_base_mb"),
        memory={k: [round(v["host_mb"]), v["gpu_mb"] and round(v["gpu_mb"])]
                for k, v in d["memory"].items()},
        CL=r0["CL"], CDi=r0["CDi"], CD=r0["CD"], CM=r0["CM"][1], CF=r0["CF"],
        cp_min=r0["cp_min"], cp_min_at=r0["cp_min_at"], cp_p01=r0["cp_p01"],
        iterations=r0["iterations"], residual=r0["residual"],
        converged=all(_converged(r) for r in d["results"]),
        conditions=[dict(alpha=_alpha(r["velocity"]), mach=r["mach"], CL=r["CL"], CDi=r["CDi"],
                         CM=r["CM"][1], iterations=r["iterations"], residual=r["residual"],
                         converged=_converged(r), cp_p01=r["cp_p01"])
                    for i, r in enumerate(d["results"]) if i != 1],  # [1] is the repeat
        body_CF=d.get("body_CF"),
        clearance=[dict(edges=c["edges"], within_1=c["within_1_panel"],
                        within_3=c["within_3_panels"], min_panels=round(c["min_panels"], 3))
                   for c in d.get("clearance") or []],
        gradient=d.get("gradient"),
    )
    return out


def _fit(points) -> float | None:
    """Least-squares slope through the origin of (x, y) pairs."""
    if not points:
        return None
    x, y = np.array(points, dtype=float).T
    return float((x * y).sum() / (x * x).sum())


def summarize(runs: list[dict]) -> dict:
    ok = [r for r in runs if r["status"] == "ok" and not r["tag"]]
    out = {}
    for backend in ("cuda", "cpu"):
        mine = [r for r in ok if r["backend"] == backend]
        if not mine:
            continue
        largest = max(mine, key=lambda r: r["panels"])
        failed = sorted((r for r in runs if r["backend"] == backend and r["status"] != "ok"),
                        key=lambda r: r["panels"] or 0)
        big = [r for r in mine if r["panels"] >= 1e6 and r["preconditioner"] == "blocks"]
        key = "peak_gpu_mb" if backend == "cuda" else "peak_host_mb"
        out[backend] = dict(
            machine=MACHINES[backend], runs=len(mine),
            largest=dict(case=largest["case"], panels=largest["panels"],
                         end_to_end=largest["times"]["end_to_end"],
                         memory_mb=largest[key]),
            failures=[dict(case=r["case"], panels=r["panels"], status=r["status"],
                           stage=r.get("failed_stage"), error=r.get("error")) for r in failed],
            # Memory per million panels, solved with blocks, over the runs past a million.
            mb_per_million=_fit([(r["panels"] / 1e6, r[key]) for r in big]),
            seconds_per_million=float(np.median([r["times"]["end_to_end"] / (r["panels"] / 1e6)
                                                 for r in big])) if big else None,
        )
    # CPU against CUDA, case by case.
    by = {(r["case"], r["backend"]): r for r in ok}
    pairs = []
    for (case, backend), r in by.items():
        if backend == "cuda" and (case, "cpu") in by:
            c = by[(case, "cpu")]
            pairs.append(dict(case=case, panels=r["panels"], dCL=abs(r["CL"] - c["CL"]),
                              rel=abs(r["CL"] - c["CL"]) / max(abs(c["CL"]), 1e-12),
                              iterations=[r["iterations"], c["iterations"]]))
    out["cpu_vs_cuda"] = sorted(pairs, key=lambda p: -p["rel"])
    refs = []
    for (case, backend), r in by.items():
        if backend == "reference":
            for other in ("cpu", "cuda"):
                if (case, other) in by:
                    o = by[(case, other)]
                    refs.append(dict(case=case, backend=other, panels=r["panels"],
                                     rel=abs(o["CL"] - r["CL"]) / max(abs(r["CL"]), 1e-12)))
    out["against_reference"] = refs
    # Repeatability: tagged repeats against their first runs.
    reps = []
    for r in runs:
        if r["tag"] == "repeat" and r["status"] == "ok" and (r["case"], r["backend"]) in by:
            f = by[(r["case"], r["backend"])]
            reps.append(dict(case=r["case"], backend=r["backend"], same_CL=r["CL"] == f["CL"],
                             end_to_end=[f["times"]["end_to_end"], r["times"]["end_to_end"]]))
    out["repeats"] = reps
    return out


def ladders(runs: list[dict]) -> dict:
    """Per family, its runs by size, both machines side by side."""
    out = {}
    for fam in FAMILIES:
        rows = {}
        for r in runs:
            if r["family"] == fam and not r["tag"]:
                rows.setdefault(r["case"], {})[r["backend"]] = r["id"]
        out[fam] = sorted(rows.items(), key=lambda kv: _panels(runs, kv[1]))
    return out


def _panels(runs, ids) -> int:
    for r in runs:
        if r["id"] in ids.values():
            return r["panels"] or 0
    return 0


# ---- tables -------------------------------------------------------------------------------------

def _s(x) -> str:
    if x is None:
        return "–"
    return f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}"


def _gb(mb) -> str:
    return "–" if mb is None else f"{mb / 1024:.1f}"


def _status(r) -> str:
    if "out of memory" in (r.get("error") or ""):
        return "out of memory"
    return r["status"]


# Runs kept out of the size ladders: sweeps at one size get their own tables, and the wing whose
# trailing edge the mesh's own weld closed is a failure, listed with the others.
SWEEP = {"highlift": "gap", "pair": "offset"}
APART = {"wing-weld"}


def _sweep_key(r) -> str | None:
    if r["family"] == "highlift" and "-" in r["level"]:
        return "gap"
    if r["family"] == "pair":
        return "offset"
    return None


def tables(runs: list[dict]) -> str:
    by = {r["id"]: r for r in runs}
    lines = []

    def cell(r, k):
        if r is None:
            return "–"
        if r["status"] != "ok":
            return _status(r) if k == "t" else "–"
        return _s(r["times"]["end_to_end"]) if k == "t" else _gb(
            r["peak_gpu_mb"] if r["backend"] == "cuda" else r["peak_host_mb"])

    for fam, rows in ladders(runs).items():
        size = [(c, i) for c, i in rows if c not in APART and _sweep_key(by[next(iter(
            i.values()))]) is None]
        if not size:
            continue
        # The CRM's lift at Mach 0.5, where the Cp floor keeps its afterbody's suction bounded.
        mach = 0.5 if fam == "crm" else None
        lines += [f"### {FAMILIES[fam]}", "",
                  "| Case | Panels | L40S s | GPU GB | c7i s | RAM GB | Iterations | CL"
                  + (", Mach 0.5 |" if mach else " |"),
                  "|---|--:|--:|--:|--:|--:|--:|--:|"]
        for case, ids in size:
            g, c = by.get(ids.get("cuda", "")), by.get(ids.get("cpu", ""))
            any_ = g or c
            if any_ is None:  # run on the reference backend only
                continue
            ok = next((r for r in (g, c) if r and r["status"] == "ok"), None)
            its = "–" if ok is None else (str(ok["iterations"]) + ("" if ok["converged"] else " ✗"))
            cl = "–" if ok is None else f"{ok['CL']:.4f}"
            if mach and ok is not None:
                cl = next((f"{c['CL']:.4f}" for c in ok["conditions"]
                           if c["mach"] == mach and c["alpha"] == 2.0), "–")
            lines.append(f"| {case} | {any_['panels']:,} | {cell(g, 't')} | {cell(g, 'm')} |"
                         f" {cell(c, 't')} | {cell(c, 'm')} | {its} | {cl} |")
        lines.append("")
    # The sweeps: one size, one parameter, the L40S's runs
    def gap(r):  # level "2" is level 2 at the default gap, 1% of chord
        return float(r["level"][2:].rstrip("s") or 1)

    rs = sorted((r for r in runs if r["family"] == "highlift" and r["backend"] == "cuda"
                 and not r["tag"] and r["level"].startswith("2") and r["status"] == "ok"),
                key=lambda r: (r["level"].endswith("s"), -gap(r)))
    if rs:
        angles = sorted(c["alpha"] for c in rs[0]["conditions"])
        lines += ["### High-lift wing: gap sweep, and a slat", "",
                  "| Elements | Gap, % chord | Panels | Most iterations | "
                  + " | ".join(f"CL at {a:g}°" for a in angles) + " |",
                  "|---|--:|--:|--:|" + "--:|" * len(angles)]
        for r in rs:
            cs = r["conditions"]
            worst = max(c["iterations"] for c in cs)
            flag = "" if all(c["converged"] for c in cs) else " ✗"
            names = "slat, main, flap" if r["level"].endswith("s") else "main, flap"
            cl = {c["alpha"]: c["CL"] for c in cs}
            lines.append(f"| {names} | {gap(r):g} | {r['panels']:,} | {worst}{flag} | "
                         + " | ".join(f"{cl[a]:.3f}" for a in angles) + " |")
        lines.append("")
    rs = sorted((r for r in runs if r["family"] == "pair" and r["backend"] == "cuda"
                 and not r["tag"] and r["status"] == "ok" and not r["level"].startswith("solo")),
                key=lambda r: (float(r["level"].split("~")[0]), r["level"]))
    if rs:
        lines += ["### Tandem wings: wake offset sweep", "",
                  "| Follower's top below the wake, chords | Panels | Iterations |"
                  " Leader's CL | Follower's CL |", "|--:|--:|--:|--:|--:|"]
        for r in rs:
            a = r["conditions"][0]["alpha"]
            lead, follow = (_lift(cf, a) for cf in r["body_CF"][0])
            lines.append(f"| {float(r['level'].split('~')[0]):g} | {r['panels']:,} |"
                         f" {r['iterations']} | {lead:.3f} | {follow:.3f} |")
        lines.append("")
    return "\n".join(lines)


# ---- charts -------------------------------------------------------------------------------------

def _axes(theme, size=(7.2, 4.2)):
    th = THEMES[theme]
    fig, ax = plt.subplots(figsize=size, dpi=100)
    fig.patch.set_facecolor(th["bg"])
    ax.set_facecolor(th["bg"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(th["grid"])
    ax.tick_params(colors=th["ink2"], labelsize=9, length=0, pad=6)
    ax.grid(True, which="major", color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax, th


def _panels_axis(ax, th):
    ax.set_xscale("log")
    ax.set_xlabel("Panels", color=th["ink2"], fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k"))


def _save(fig, name: str, theme: str) -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    fig.savefig(DOCS / f"{name}-{theme}.svg", facecolor=fig.get_facecolor(), bbox_inches="tight",
                pad_inches=0.15, metadata={"Date": None})
    plt.close(fig)


CAPACITY_GB = {"cuda": 45.0, "cpu": 61.9}  # the L40S's 46,068 MiB; the c7i's RAM as Linux sees it


def _legend(ax, th, handles, loc="upper left"):
    ax.legend(handles=handles, loc=loc, frameon=False, fontsize=9, labelcolor=th["ink"],
              handletextpad=0.4, borderaxespad=0.2)


def _dot(th, backend, label, hollow=False):
    return matplotlib.lines.Line2D([], [], linestyle="none", marker="o", markersize=7,
                                   markerfacecolor="none" if hollow else th[backend],
                                   markeredgecolor=th[backend], label=label)


def chart_time(runs, theme) -> None:
    fig, ax, th = _axes(theme)
    _panels_axis(ax, th)
    ax.set_yscale("log")
    ax.set_ylabel("Seconds from mesh to forces", color=th["ink2"], fontsize=9)
    ok = [r for r in runs if r["status"] == "ok" and not r["tag"] and r["backend"] in THEMES[theme]]
    for backend in ("cpu", "cuda"):
        for hollow in (False, True):
            pts = [(r["panels"], r["times"]["end_to_end"]) for r in ok if r["backend"] == backend
                   and (r["preconditioner"] == "none") == hollow]
            if pts:
                x, y = np.array(pts).T
                ax.scatter(x, y, s=34, zorder=3, linewidth=1.2 if hollow else 0.8,
                           color="none" if hollow else th[backend],
                           edgecolor=th[backend] if hollow else th["bg"])
    # A guide of slope n log n through the L40S's preconditioned runs past a million panels
    big = [r for r in ok if r["backend"] == "cuda" and r["panels"] > 1e6
           and r["preconditioner"] != "none"]
    if big:
        g = np.geomspace(2e5, max(r["panels"] for r in ok) * 1.3, 50)
        a = np.median([r["times"]["end_to_end"] / (r["panels"] * np.log(r["panels"])) for r in big])
        ax.plot(g, a * g * np.log(g), color=th["ink2"], linewidth=1, linestyle=(0, (4, 3)),
                zorder=2)
        ax.annotate("n log n", (g[-1], a * g[-1] * np.log(g[-1])), xytext=(-2, 5),
                    textcoords="offset points", ha="right", va="bottom", fontsize=9,
                    color=th["ink2"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    _legend(ax, th, [_dot(th, b, MACHINES[b]) for b in ("cuda", "cpu")]
            + [_dot(th, "cuda", "No preconditioner needed", hollow=True)])
    _save(fig, "time", theme)


def chart_memory(runs, theme) -> None:
    fig, ax, th = _axes(theme)
    _panels_axis(ax, th)
    ax.set_yscale("log")
    ax.set_ylabel("Peak memory, GB", color=th["ink2"], fontsize=9)
    xs = [r["panels"] for r in runs if r["panels"]]
    lo, hi = min(xs) * 0.8, max(xs) * 1.6
    # Filled: dense blocks; diamonds: the incomplete LU the CPU falls back to when the blocks
    # would take more than a quarter of its RAM; hollow: no preconditioner needed (the sphere).
    marks = {"blocks": "o", "ILU": "D", "none": "o"}
    for backend in ("cpu", "cuda"):
        mine = [r for r in runs if r["backend"] == backend and not r["tag"]]
        key = "peak_gpu_mb" if backend == "cuda" else "peak_host_mb"
        for kind, mark in marks.items():
            pts = [(r["panels"], r[key] / 1024) for r in mine if r["status"] == "ok" and r[key]
                   and r["preconditioner"] == kind]
            if pts:
                x, y = np.array(pts).T
                hollow = kind == "none"
                ax.scatter(x, y, s=30 if mark == "D" else 34, marker=mark, zorder=3,
                           linewidth=1.2 if hollow else 0.8,
                           color="none" if hollow else th[backend],
                           edgecolor=th[backend] if hollow else th["bg"])
        cap = CAPACITY_GB[backend]
        ax.axhline(cap, color=th[backend], linewidth=1, linestyle=(0, (1, 3)))
        below = backend == "cuda"  # the two lines are close: one label under its line
        ax.annotate(f"{MACHINES[backend]} {'GPU' if backend == 'cuda' else 'RAM'}, {cap:g} GB",
                    (lo, cap), xytext=(4, -11 if below else 4), textcoords="offset points",
                    ha="left", fontsize=8.5, color=th["ink2"])
        for r in mine:
            if r["status"] != "ok" and r["panels"]:
                ax.scatter([r["panels"]], [cap], marker="x", s=46, color=th[backend],
                           linewidth=2, zorder=4)
    ax.set_xlim(lo, hi)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    handles = [_dot(th, "cuda", "L40S, GPU memory"), _dot(th, "cpu", "c7i, RAM"),
               matplotlib.lines.Line2D([], [], marker="D", linestyle="none", markersize=5.5,
                                       color=th["ink2"], label="Incomplete LU instead of blocks"),
               _dot(th, "cuda", "No preconditioner needed", hollow=True)]
    if any(r["status"] != "ok" and r["panels"] for r in runs if not r["tag"]):
        handles.append(matplotlib.lines.Line2D([], [], marker="x", linestyle="none",
                                               markersize=6.5, markeredgewidth=2,
                                               color=th["ink2"], label="Out of memory"))
    _legend(ax, th, handles, loc="lower right")
    _save(fig, "memory", theme)


def _luminance(hex_):
    r, g, b = (int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def chart_stages(runs, theme, case: str) -> None:
    fig, ax, th = _axes(theme, size=(7.2, 1.7))
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    rows = [r for r in runs if r["case"] == case and r["status"] == "ok" and not r["tag"]
            and r["backend"] in ("cuda", "cpu")]
    rows.sort(key=lambda r: r["backend"] != "cuda")
    stages = STAGES[:4]
    for i, r in enumerate(rows):
        parts = [r["times"][k] for k, _ in stages]
        total, left = sum(parts), 0.0
        for j, v in enumerate(parts):
            w, color = v / total, th["stages"][j + 1]
            ax.barh(i, w, left=left, height=0.62, color=color, edgecolor=th["bg"], linewidth=2)
            if w > 0.08:
                ax.text(left + w / 2, i, f"{v:.1f} s" if v >= 0.95 else f"{v:.2f} s",
                        ha="center", va="center", fontsize=8.5,
                        color="#ffffff" if _luminance(color) < 0.45 else "#11151c")
            left += w
        ax.text(1.012, i, f"{total:.1f} s", va="center", fontsize=9.5, color=th["ink"],
                fontweight="bold")
    ax.set_yticks(range(len(rows)), [r["machine"] for r in rows], fontsize=10, color=th["ink"])
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    handles = [matplotlib.patches.Patch(color=th["stages"][j + 1], label=label)
               for j, (_, label) in enumerate(stages)]
    ax.legend(handles=handles, ncol=4, fontsize=8.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), labelcolor=th["ink2"], handlelength=1.0)
    _save(fig, "stages", theme)


def _lift(cf, alpha_deg) -> float:
    a = math.radians(alpha_deg)
    return -cf[0] * math.sin(a) + cf[2] * math.cos(a)


def chart_pair(runs, theme) -> None:
    """The follower's lift against how far below the leader's wake it sits."""
    fig, ax, th = _axes(theme, size=(7.2, 3.6))
    ax.set_xlabel("Follower's top below the leader's wake plane, chords", color=th["ink2"],
                  fontsize=9)
    ax.set_ylabel("Follower's lift coefficient", color=th["ink2"], fontsize=9)
    top = 1.0
    ax.axvspan(-0.06, 0.0, color=th["grid"], alpha=0.6, lw=0)
    ax.annotate("wake through\nthe follower", (-0.03, 0.04), xycoords=("data", "axes fraction"),
                ha="center", va="bottom", fontsize=8.5, color=th["ink2"])
    for res, label, style in (("", "48 x 64 per wing", "-"), ("~3", "96 x 128", "--")):
        pts = []
        for r in runs:
            if r["family"] != "pair" or r["backend"] != "cuda" or r["status"] != "ok" or r["tag"]:
                continue
            off, _, rr = r["level"].partition("~")
            if ("~" + rr if rr else "") != res or off == "solo":
                continue
            pts.append((float(off), _lift(r["body_CF"][0][1], r["conditions"][0]["alpha"])))
        if not pts:
            continue
        x, y = np.array(sorted(pts)).T
        inside = y <= top
        ax.plot(x[inside], y[inside], style, color=th["ink"], linewidth=1.4, marker="o",
                markersize=4.5)
        for xi, yi in zip(x[~inside], y[~inside]):
            if res:  # one value per offset: the finer mesh's sits on the same marker
                continue
            ax.annotate(f"{yi:.0f}", (xi, top), xytext=(0, -9), textcoords="offset points",
                        ha="center", va="top", fontsize=8.5, color=th["ink"])
            ax.plot([xi], [top], marker="^", color=th["ink"], markersize=6, clip_on=False)
        j = int(np.flatnonzero(inside)[-1])
        ax.annotate(label, (x[j], y[j]), xytext=(6, 0) if not res else (0, -12),
                    textcoords="offset points", va="center", ha="left" if not res else "center",
                    fontsize=8.5, color=th["ink2"])
    solo = next((r for r in runs if r["case"] == "pair-solo" and r["backend"] == "cuda"), None)
    if solo:
        ax.axhline(solo["CL"], color=th["ink2"], linewidth=1, linestyle=(0, (2, 3)))
        ax.annotate("alone", (1.0, solo["CL"]), xytext=(0, 4), textcoords="offset points",
                    ha="right", fontsize=8.5, color=th["ink2"])
    ax.set_xscale("symlog", linthresh=0.02)
    ax.set_xlim(-0.06, 1.3)
    ax.set_ylim(0, top * 1.04)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    _save(fig, "pair", theme)


def chart_crm(runs, theme, level="4") -> None:
    """The CRM's lift against angle of attack, by wake model and Mach number."""
    fig, ax, th = _axes(theme, size=(7.2, 3.8))
    ax.set_xlabel("Angle of attack, degrees", color=th["ink2"], fontsize=9)
    ax.set_ylabel("Lift coefficient", color=th["ink2"], fontsize=9)
    lo, hi = -0.2, 0.9
    series = [("", 0.5, "Body-axis wakes, Mach 0.5", "-", th["ink"]),
              ("", 0.0, "Body-axis wakes, Mach 0", "--", th["ink"]),
              ("freestream", 0.0, "Freestream wakes, Mach 0", ":", th["ink2"])]
    y0 = {}
    for tag, mach, label, style, color in series:
        r = next((r for r in runs if r["case"] == f"crm-{level}" and r["backend"] == "cuda"
                  and r["tag"] == tag and r["status"] == "ok"), None)
        if r is None:
            continue
        pts = sorted((c["alpha"], c["CL"]) for c in r["conditions"] if c["mach"] == mach)
        x, y = np.array(pts).T
        if not tag:  # the wing alone's slope, through this curve's point at alpha 0
            g = np.array([-2.0, 7.0])
            y0[mach] = float(np.interp(0.0, x, y))
            ax.plot(g, y0[mach] + helmbold(mach) * np.radians(g), color=th["grid"], linewidth=5,
                    solid_capstyle="round", zorder=1)
        inside = (y >= lo) & (y <= hi)
        ax.plot(x[inside], y[inside], style, color=color, linewidth=1.5, marker="o",
                markersize=4.5)
        for xi, yi in zip(x[~inside], y[~inside]):
            ax.plot([xi], [lo], marker="v", color=color, markersize=6, clip_on=False)
            ax.annotate(f"{yi:.1f}", (xi, lo), xytext=(0, 7), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, color=color)
        if tag:  # its in-range points end at alpha 0: label it right of its last marker
            ax.annotate(label + ":\noff the scale from 2 degrees on", (x[-1], lo),
                        xytext=(12, 4), textcoords="offset points", va="bottom", ha="left",
                        fontsize=8.5, color=color)
            continue
        j = int(np.flatnonzero(inside)[-1])
        ax.annotate(label, (x[j], y[j]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=color)
    if 0.5 in y0:
        ax.annotate("Helmbold–Diederich slope,\nwing alone (wide grey)", (7.0, y0[0.5] +
                    helmbold(0.5) * math.radians(7.0)), xytext=(4, 2), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.5, color=th["ink2"])
    ax.set_xlim(-2.6, 10.2)
    ax.set_ylim(lo, hi)
    _save(fig, "crm", theme)


def helmbold(mach, aspect=9.0, sweep_half_chord=32.5, kappa=1.0) -> float:
    """Lift slope per radian of a swept wing (Helmbold-Diederich, with Prandtl-Glauert). The
    defaults are the CRM's: aspect ratio 9, 35 degrees at quarter chord and taper 0.275, so
    tan(half-chord sweep) = tan 35 - (1 - 0.275) / (9 (1 + 0.275))."""
    b2 = 1 - mach * mach
    t2 = math.tan(math.radians(sweep_half_chord)) ** 2
    return 2 * math.pi * aspect / (2 + math.sqrt(aspect**2 * (b2 + t2) / kappa**2 + 4))


def chart_convergence(runs, theme, family="aircraft") -> None:
    """CL against panels for one case: the L40S's line, the c7i's runs as rings around its dots
    (their lifts agree to six digits, so a second line would hide under the first)."""
    fig, ax, th = _axes(theme, size=(7.2, 3.2))
    _panels_axis(ax, th)
    ax.set_ylabel("Lift coefficient", color=th["ink2"], fontsize=9)
    for backend in ("cuda", "cpu"):
        pts = sorted((r["panels"], r["CL"]) for r in runs if r["family"] == family
                     and r["backend"] == backend and r["status"] == "ok" and not r["tag"])
        if not pts:
            continue
        x, y = np.array(pts).T
        if backend == "cuda":
            ax.plot(x, y, "-o", color=th[backend], linewidth=1.4, markersize=5, zorder=3)
            ax.annotate(f"{y[-1]:.4f}", (x[-1], y[-1]), xytext=(10, 0),
                        textcoords="offset points", va="center", fontsize=9, color=th["ink"])
        else:
            ax.plot(x, y, "o", markerfacecolor="none", markeredgecolor=th[backend],
                    markeredgewidth=1.4, markersize=10, zorder=4)
    _legend(ax, th, [_dot(th, "cuda", MACHINES["cuda"]),
                     _dot(th, "cpu", MACHINES["cpu"] + ", the same lift", hollow=True)])
    _save(fig, f"convergence-{family}", theme)


def page_data(runs: list[dict]) -> dict:
    """The page's dataset: flat rows (one set per chart), and this script's code to check them."""
    def r4(x):
        return None if x is None else round(float(x), 6)

    flat, conditions, pair = [], [], []
    for r in runs:
        t = r.get("times") or {}
        flat.append(dict(
            id=r["id"], case=r["case"], family=r["family"], level=r["level"],
            machine=r["machine"], backend=r["backend"], tag=r["tag"],
            status=_status(r) if r["status"] != "ok" else "ok", panels=r["panels"],
            preconditioner=r.get("preconditioner"), iterations=r.get("iterations"),
            converged=r.get("converged"), CL=r4(r.get("CL")), CD=r4(r.get("CD")),
            seconds=r4(t.get("end_to_end")), repair=r4(t.get("repair")),
            geometry=r4(t.get("geometry")), setup=r4(t.get("setup")), solve=r4(t.get("solve")),
            gradient=r4(t.get("gradient")),
            gpu_gb=r4((r.get("peak_gpu_mb") or 0) / 1024) if r["backend"] == "cuda" else None,
            ram_gb=r4((r.get("peak_host_mb") or 0) / 1024),
            wake_strips=r.get("wake_strips"), trailing_edges=r.get("trailing_edges")))
        for c in r.get("conditions") or []:
            conditions.append(dict(case=r["case"], machine=r["machine"], tag=r["tag"],
                                   alpha=c["alpha"], mach=c["mach"], CL=r4(c["CL"]),
                                   iterations=c["iterations"], converged=c["converged"]))
        if r["family"] == "pair" and r["backend"] == "cuda" and r["status"] == "ok" \
                and not r["tag"]:
            off, _, res = r["level"].partition("~")
            a = r["conditions"][0]["alpha"]
            lift = [_lift(cf, a) for cf in r["body_CF"][0]]
            pair.append(dict(case=r["case"], offset=None if off == "solo" else float(off),
                             mesh="96 x 128" if res else "48 x 64", leader=r4(lift[0]),
                             follower=r4(lift[1]) if len(lift) > 1 else None,
                             iterations=r["iterations"]))
    regions = []
    for p in sorted((OUT / "regions").glob("*.json")):
        d = json.loads(p.read_text())
        regions += [dict(case=d["case"], **{k: r4(v) if isinstance(v, float) else v
                                            for k, v in row.items() if k != "level"})
                    for row in d["rows"]]
    code = [dict(label=Path(f).name, value=(HERE / f).read_text(), type="code", lang="python")
            for f in ("report.py", "crm_lift.py")]
    return dict(runs=flat, conditions=conditions, pair=pair, regions=regions, meta=code + [
        dict(label="Input", value="examples/scaling/output/runs/*.json, the records run.py "
             "writes; output/regions/*.json, crm_lift.py's")])


def main() -> None:
    plt.rcParams.update({"svg.fonttype": "none", "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "svg.hashsalt": "potflow"})
    records = []
    for p in sorted((OUT / "runs").glob("*.json")):
        d = json.loads(p.read_text())
        # The tag is what the file's name adds to the case and backend.
        d.setdefault("tag", p.stem.removeprefix(f"{d['case']}-{d.get('backend_requested')}")
                     .removeprefix("-"))
        records.append(d)
    runs = [compact(d) for d in records]
    machines = {}
    for d in records:
        b = d.get("backend_requested")
        if b and b not in machines and d.get("machine"):
            machines[b] = d["machine"]
    data = dict(generated=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                commit=next((m.get("commit") for m in machines.values()), None),
                machines=machines, families=FAMILIES, summary=summarize(runs),
                ladders=ladders(runs), runs=runs)
    (OUT / "results.json").write_text(json.dumps(data, indent=1))
    (OUT / "tables.md").write_text(tables(runs))
    (OUT / "study.json").write_text(json.dumps(page_data(runs), separators=(",", ":")))
    for theme in THEMES:
        chart_time(runs, theme)
        chart_memory(runs, theme)
        chart_stages(runs, theme, STAGE_CASE)
        chart_pair(runs, theme)
        chart_crm(runs, theme)
        chart_convergence(runs, theme)
    s = data["summary"]
    for b in ("cuda", "cpu"):
        if b in s:
            print(b, json.dumps({k: v for k, v in s[b].items() if k != "failures"}))
            for f in s[b]["failures"]:
                print("   failed", f)
    print(f"{len(runs)} runs; {len(s['cpu_vs_cuda'])} on both machines")


if __name__ == "__main__":
    main()
