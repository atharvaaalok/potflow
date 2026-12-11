"""Runs the study's ladders: each case at growing sizes, one process per run, until one fails.

    python ladder.py cuda aircraft wing          # these ladders on the GPU
    python ladder.py cpu all                     # every ladder on the CPU
    python ladder.py reference small             # the small cases on the exact dense backend
    python ladder.py cpu highlift:2-0.5          # one run

A run that ends without writing its result (killed for memory, or over the time limit) is written
as a failure with what /usr/bin/time saw. A size ladder stops at its first failure; a sweep (the
gaps, the offsets) goes on. Runs already done are skipped unless --force.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time

from cases import HERE

OUT = HERE / "output"
LIMIT = 45 * 60  # seconds per run

LADDERS = {
    "sphere": dict(runs=[("sphere", s) for s in ("7", "8", "9", "10")]),
    "wing": dict(runs=[("wing", s) for s in ("1", "2", "3", "4", "4.5", "5", "5.5")]),
    "aircraft": dict(runs=[("aircraft", s) for s in ("1", "2", "4", "8", "11.3")],
                     flags=["--gradient"]),
    "highlift": dict(runs=[("highlift", s) for s in ("1", "2", "3", "4", "5")]),
    "gaps": dict(runs=[("highlift", f"2-{g}") for g in ("5", "2", "0.5", "0.25")]
                 + [("highlift", "2-1s")], sweep=True),
    "offsets": dict(runs=[("pair", o) for o in ("solo", "1", "0.5", "0.2", "0.1", "0.05",
                                                "0.02", "0.01", "0", "-0.02", "-0.04")]
                    + [("pair", f"{o}~3") for o in ("solo", "0.1", "0.02", "0")], sweep=True),
    "formation": dict(runs=[("formation", s) for s in ("25-1", "25-2", "25-3", "49-1", "49-2",
                                                        "49-3")]),
    "city": dict(runs=[("city", s) for s in ("10-b", "20-b", "40-b", "40-c")]),
    "crm": dict(runs=[("crm", s) for s in ("1", "2", "4", "6")], flags=["--gradient"]),
}
# The exact dense backend's cases: about 30,000 panels at most (it stores 16 n^2 bytes).
SMALL = [("sphere", "5"), ("highlift", "1"), ("pair", "0.1~1"), ("pair", "0.02~1"),
         ("city", "5-a"), ("aircraft", "0.6")]
SAVE = {("aircraft", "1"), ("aircraft", "2"), ("aircraft", "4"), ("aircraft", "8"),
        ("aircraft", "11.3"), ("highlift", "3"), ("highlift", "2-0.25"), ("highlift", "2"),
        ("highlift", "2-1s"),
        ("pair", "0.1"), ("pair", "-0.04"), ("formation", "49-2"), ("city", "20-b"),
        ("city", "40-b"), ("crm", "4")}


def result_path(family, level, backend, tag=""):
    return OUT / "runs" / f"{family}-{level}-{backend}{'-' + tag if tag else ''}.json"


def one(family: str, level: str, backend: str, flags: list[str], force: bool, tag: str = ""):
    dst = result_path(family, level, backend, tag)
    if dst.exists() and not force:
        status = json.loads(dst.read_text()).get("status")
        if status == "ok":
            return True
    dst.unlink(missing_ok=True)
    cmd = [sys.executable, str(HERE / "run.py"), family, level, backend, *flags]
    if (family, level) in SAVE and backend != "reference":
        cmd.append("--save")
    if tag:
        cmd += ["--tag", tag]
    timer = shutil.which("time") or "/usr/bin/time"
    full = [timer, "-v", *cmd] if timer and sys.platform.startswith("linux") else cmd
    t = time.perf_counter()
    try:
        p = subprocess.run(full, cwd=HERE, capture_output=True, text=True, timeout=LIMIT)
        log, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        log = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        code = "timeout"
    seconds = time.perf_counter() - t
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / f"{dst.stem}.log").write_text(log)
    rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", log)
    if dst.exists():
        out = json.loads(dst.read_text())
    else:
        out = dict(case=f"{family}-{level}", family=family, level=level,
                   backend_requested=backend, status="killed" if code != "timeout" else "timeout",
                   error=f"exit {code}: " + " | ".join(log.strip().splitlines()[-3:]))
    if rss:
        out["time_v_peak_mb"] = int(rss.group(1)) / 1024
    out["run_seconds"] = seconds
    dst.write_text(json.dumps(out, indent=1))
    line = next((s for s in log.splitlines() if " panels " in s), out.get("error", ""))
    print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)
    return out["status"] == "ok"


def main(args: list[str]) -> None:
    force = "--force" in args
    tag = next((a.split("=", 1)[1] for a in args if a.startswith("--tag=")), "")
    args = [a for a in args if not a.startswith("--")]
    backend, names = args[0], args[1:]
    if names == ["small"]:
        for family, level in SMALL:
            one(family, level, backend, [], force, tag)
        return
    if names == ["all"]:
        names = list(LADDERS)
    for name in names:
        if ":" in name:
            family, level = name.split(":", 1)
            one(family, level, backend, LADDERS.get(family, {}).get("flags", []), force, tag)
            continue
        ladder = LADDERS[name]
        for family, level in ladder["runs"]:
            ok = one(family, level, backend, ladder.get("flags", []), force, tag)
            if not ok and not ladder.get("sweep"):
                print(f"  {name}: stopped at {family}-{level}", flush=True)
                break


if __name__ == "__main__":
    main(sys.argv[1:])
