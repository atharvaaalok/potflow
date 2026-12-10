"""The potflow command: solve, sweep and inspect meshes from the shell, with JSON output.

    potflow solve wing.stl --speed 30 --alpha 4 --area 6 --out wing.vtp
    potflow solve wing.stl --speed 200 --mach 0.6 --alpha 2 --area 6
    potflow solve half_wing.stl --symmetry y=0 --alpha 4 --area 3
    potflow solve building.stl --symmetry z=0 --velocity 10 4 0
    potflow sweep wing.stl --alpha -4 0 4 8 --area 6
    potflow sensitivity wing.stl --of CL CD --alpha 4 --area 6 --out wing_sensitivity.vtp
    potflow info wing.stl
    potflow mcp                      # serve the tools to AI assistants over MCP (stdio)
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, tasks


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("mesh", help="surface mesh: .stl or .obj")
    p.add_argument("--speed", type=float, default=1.0, help="freestream speed (default 1)")
    p.add_argument("--density", type=float, default=1.225, help="fluid density (default 1.225)")
    p.add_argument("--mach", type=float, default=0.0,
                   help="freestream Mach number, below 1, for subsonic compressibility "
                   "(default 0: incompressible)")
    p.add_argument("--area", type=float, help="reference area for coefficients")
    p.add_argument("--length", type=float, default=1.0, help="reference length for moments")
    p.add_argument("--ref", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"),
                   help="moment reference point")
    p.add_argument("--backend", default="auto", choices=["auto", "cpu", "metal", "cuda", "reference"])
    p.add_argument("--no-wakes", action="store_true", help="no trailing-edge wakes (no lift)")
    p.add_argument("--te-angle", type=float, default=135.0,
                   help="trailing edge: min angle between face normals, degrees (default 135)")
    p.add_argument("--no-sheets", action="store_true",
                   help="take open surfaces as closed bodies with holes, not thin sheets")
    p.add_argument("--accuracy", default="standard", choices=list(tasks.ACCURACY),
                   help="high: the far field's approximation about 9 times as accurate (a thin "
                   "wing's lift within 0.04%%, from 0.36%%) for about 50%% more time")
    _symmetry(p)
    p.add_argument("--pretty", action="store_true", help="indent the JSON")


def _symmetry(p: argparse.ArgumentParser) -> None:
    p.add_argument("--symmetry", nargs="+", default=[], metavar="PLANE",
                   help="symmetry planes the flow is mirrored across: y=0 for a half model's "
                   "centre plane, z=0 (or z=OFFSET) for the ground")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="potflow", description="Fast 3D potential-flow solver. Axes are the mesh's: the "
        "freestream blows along +x at zero angles; alpha tilts it toward +z, beta toward +y.")
    parser.add_argument("--version", action="version", version=f"potflow {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("solve", help="solve one condition")
    _common(p)
    p.add_argument("--alpha", type=float, default=0.0, help="angle of attack, degrees")
    p.add_argument("--beta", type=float, default=0.0, help="sideslip angle, degrees")
    p.add_argument("--velocity", type=float, nargs=3, metavar=("VX", "VY", "VZ"),
                   help="freestream velocity vector (overrides speed and angles)")
    p.add_argument("--rotation", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   metavar=("WX", "WY", "WZ"), help="body angular velocity, rad per unit time")
    p.add_argument("--out", help="write surface fields (cp, velocity, potential; on thin "
                   "sheets cp_back and velocity_back too) to this .vtp")

    p = sub.add_parser("sensitivity", help="derivatives of coefficients with respect to the "
                       "conditions and the shape (one adjoint solve)")
    _common(p)
    p.add_argument("--of", nargs="+", default=["CL"], choices=list(tasks.COEFFICIENTS),
                   metavar="NAME", help="coefficients: CL, CD, CDi (induced drag, from the "
                   "Trefftz plane), CF[xyz], CM[xyz] (default CL)")
    p.add_argument("--alpha", type=float, default=0.0, help="angle of attack, degrees")
    p.add_argument("--beta", type=float, default=0.0, help="sideslip angle, degrees")
    p.add_argument("--velocity", type=float, nargs=3, metavar=("VX", "VY", "VZ"),
                   help="freestream velocity vector (overrides speed and angles)")
    p.add_argument("--rotation", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   metavar=("WX", "WY", "WZ"), help="body angular velocity, rad per unit time")
    p.add_argument("--out", help="write per-vertex derivatives (d<NAME>_dx, and d<NAME>_dn per "
                   "unit area along the normal) to this .vtp")

    p = sub.add_parser("sweep", help="solve a range of angles")
    _common(p)
    p.add_argument("--alpha", type=float, nargs="+", default=[0.0], help="angles of attack")
    p.add_argument("--beta", type=float, nargs="+", default=[0.0], help="sideslip angles")
    p.add_argument("--fixed-wake", action="store_true",
                   help="wakes along +x for all angles: the sweep costs at most three solves")

    p = sub.add_parser("info", help="mesh facts, repairs, thin sheets and trailing edges")
    p.add_argument("mesh")
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--te-angle", type=float, default=135.0)
    p.add_argument("--no-sheets", action="store_true")
    _symmetry(p)
    p.add_argument("--pretty", action="store_true")

    p = sub.add_parser("mcp", help="run the MCP server (needs the 'mcp' extra)")
    p.add_argument("--http", metavar="HOST:PORT", help="serve streamable HTTP instead of stdio")

    args = parser.parse_args(argv)
    try:
        if args.command == "mcp":
            from .mcp_server import serve

            serve(args.http)
            return 0
        if args.command == "solve":
            out = tasks.solve(args.mesh, speed=args.speed, alpha_deg=args.alpha,
                              beta_deg=args.beta, velocity=args.velocity, rotation=args.rotation,
                              reference_point=args.ref, density=args.density, mach=args.mach,
                              reference_area=args.area, reference_length=args.length,
                              backend=args.backend, wakes=not args.no_wakes,
                              trailing_edge_angle=args.te_angle, thin_sheets=not args.no_sheets,
                              symmetry=args.symmetry, output=args.out, accuracy=args.accuracy)
        elif args.command == "sensitivity":
            out = tasks.sensitivity(args.mesh, of=args.of, speed=args.speed, alpha_deg=args.alpha,
                                    beta_deg=args.beta, velocity=args.velocity,
                                    rotation=args.rotation, reference_point=args.ref,
                                    density=args.density, mach=args.mach,
                                    reference_area=args.area, reference_length=args.length,
                                    backend=args.backend, wakes=not args.no_wakes,
                                    trailing_edge_angle=args.te_angle,
                                    thin_sheets=not args.no_sheets, symmetry=args.symmetry,
                                    output=args.out, accuracy=args.accuracy)
        elif args.command == "sweep":
            out = tasks.sweep(args.mesh, args.alpha, args.beta, speed=args.speed,
                              density=args.density, mach=args.mach, reference_area=args.area,
                              reference_length=args.length, reference_point=args.ref,
                              backend=args.backend, wakes=not args.no_wakes,
                              trailing_edge_angle=args.te_angle, thin_sheets=not args.no_sheets,
                              symmetry=args.symmetry, fixed_wake=args.fixed_wake,
                              accuracy=args.accuracy)
        else:
            out = tasks.info(args.mesh, trailing_edge_angle=args.te_angle, alpha_deg=args.alpha,
                             beta_deg=args.beta, thin_sheets=not args.no_sheets,
                             symmetry=args.symmetry)
    except (OSError, RuntimeError, ValueError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 1
    json.dump(out, sys.stdout, indent=2 if args.pretty else None)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
