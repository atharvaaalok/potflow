"""MCP server: potflow's tools for AI assistants (Claude Desktop and Code, Codex, ChatGPT, ...).

Run with `potflow mcp` (stdio) or `potflow mcp --http 127.0.0.1:8765` (streamable HTTP). Needs the
`mcp` extra: `pip install "potflow[mcp]"`, or with uv: `uvx --from "potflow[mcp]" potflow mcp`.
"""

from __future__ import annotations

from typing import List, Optional

from . import __version__, tasks

INSTRUCTIONS = """\
potflow computes inviscid, irrotational (potential) flow around a surface mesh (.stl or .obj):
surface pressure coefficient, surface velocity, forces and moments, in about a second for meshes of
tens of thousands of triangles. Closed surfaces are solid bodies; open surfaces (plates, sails,
wings modelled as a surface) are thin sheets with flow on both sides. Lift comes from wakes shed
at sharp trailing edges and at sheets' downstream edges. A sheet's drag misses leading-edge
suction, so it is not induced drag.

Flow is incompressible unless mach (the freestream Mach number, below 1) is given: then subsonic
compressibility is corrected for by linear theory (Prandtl-Glauert, in 3D). The result reports
supersonic_fraction, the share of the surface where the flow turns supersonic; there the correction
does not hold.

Symmetry planes (symmetry_planes, such as "y=0" or "z=-0.4") mirror the flow, as if the plane were a
wall: a half model on its centre plane, or a car or building on the ground (no floor needed). The
flow must then be symmetric: no sideslip across a centre plane y=0, no angle of attack into the
ground z=0 (rotate the mesh instead).

Axes are the mesh's own. At zero angles the freestream blows along +x; alpha (angle of attack)
tilts it toward +z, beta (sideslip) toward +y. Units are those of the mesh and the speed; forces
use the density given (default 1.225, air in kg/m^3).

Trust: lift, induced effects and pressures on attached flow (wings, drones, streamlined bodies).
Potential flow has no viscosity: it predicts no friction drag and no separation, so drag on bluff
bodies (cars, buildings, furniture) is not meaningful, though windward pressures are.

Start with mesh_info to check the mesh (holes, trailing edges, size, oversized panels), then
solve_flow or sweep_angles. Pass reference_area (and reference_length) to get coefficients; on
lifting bodies, CDi (induced drag, from the wakes' far field) is the drag to trust, not CD (the
pressure force along the freestream, which converges slowly as the mesh is refined). For design
questions (how lift changes with angle of attack or pitch rate, where reshaping the surface would
most raise lift or cut induced drag), shape_sensitivity gives derivatives through one adjoint
solve, for about the cost of a second solve. Read the warnings each tool returns: a CAD
program's STL export (large flat triangles, needles), for one, must be remeshed with a surface
mesher such as gmsh before its results mean anything.
"""


def _server_class():
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2

        return MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # mcp 1.x

        return FastMCP


def build():
    cls = _server_class()
    try:
        mcp = cls("potflow", instructions=INSTRUCTIONS, version=__version__)
    except TypeError:  # mcp 1.x takes no version
        mcp = cls("potflow", instructions=INSTRUCTIONS)

    @mcp.tool()
    def mesh_info(mesh_path: str, alpha_deg: float = 0.0, beta_deg: float = 0.0,
                  trailing_edge_angle: float = 135.0,
                  symmetry_planes: Optional[List[str]] = None) -> dict:
        """Facts about a mesh file: size, bounding box, repairs made, problems (holes,
        non-manifold edges), faces of thin sheets (open surfaces such as plates and sails, solved
        with flow on both sides), and how many trailing edges shed wakes for the given freestream
        direction."""
        return tasks.info(mesh_path, trailing_edge_angle=trailing_edge_angle,
                          alpha_deg=alpha_deg, beta_deg=beta_deg,
                          symmetry=symmetry_planes or ())

    @mcp.tool()
    def solve_flow(mesh_path: str, speed: float = 1.0, alpha_deg: float = 0.0,
                   beta_deg: float = 0.0, rotation: Optional[List[float]] = None,
                   reference_point: Optional[List[float]] = None, density: float = 1.225,
                   mach: float = 0.0, reference_area: Optional[float] = None,
                   reference_length: float = 1.0, wakes: bool = True,
                   symmetry_planes: Optional[List[str]] = None,
                   output_vtp: Optional[str] = None, accuracy: str = "standard") -> dict:
        """Solves the flow around a mesh for one freestream (speed, alpha, beta, and Mach number
        for subsonic compressibility) and optional body rotation (rad per unit time about
        reference_point). Returns forces, moments, the pressure-coefficient range, coefficients
        (CF, CM, CL, CD, CDi) if reference_area is given, and timings. output_vtp writes the surface
        fields for ParaView. accuracy "high" makes the far field's approximation about 9 times as
        accurate (a thin wing's lift within 0.04% of exact, from 0.36%) for about 50% more time."""
        return tasks.solve(mesh_path, speed=speed, alpha_deg=alpha_deg, beta_deg=beta_deg,
                           rotation=tuple(rotation or (0.0, 0.0, 0.0)),
                           reference_point=tuple(reference_point or (0.0, 0.0, 0.0)),
                           density=density, mach=mach, reference_area=reference_area,
                           reference_length=reference_length, wakes=wakes,
                           symmetry=symmetry_planes or (), output=output_vtp, accuracy=accuracy)

    @mcp.tool()
    def sweep_angles(mesh_path: str, alphas_deg: List[float],
                     betas_deg: Optional[List[float]] = None, speed: float = 1.0,
                     density: float = 1.225, mach: float = 0.0,
                     reference_area: Optional[float] = None,
                     reference_length: float = 1.0,
                     reference_point: Optional[List[float]] = None,
                     symmetry_planes: Optional[List[str]] = None,
                     fixed_wake: bool = False, accuracy: str = "standard") -> dict:
        """Solves every combination of angles of attack and sideslip angles; returns one row of
        forces and coefficients per combination (a lift curve, say). fixed_wake streams the wakes
        along +x for all angles, which makes the sweep nearly free but is less accurate far from
        zero angles. accuracy is as for solve_flow."""
        return tasks.sweep(mesh_path, alphas_deg, betas_deg or [0.0], speed=speed,
                           density=density, mach=mach, reference_area=reference_area,
                           reference_length=reference_length,
                           reference_point=tuple(reference_point or (0.0, 0.0, 0.0)),
                           symmetry=symmetry_planes or (), fixed_wake=fixed_wake,
                           accuracy=accuracy)

    @mcp.tool()
    def shape_sensitivity(mesh_path: str, reference_area: float,
                          coefficients: Optional[List[str]] = None, speed: float = 1.0,
                          alpha_deg: float = 0.0, beta_deg: float = 0.0,
                          rotation: Optional[List[float]] = None,
                          reference_point: Optional[List[float]] = None,
                          density: float = 1.225, mach: float = 0.0,
                          reference_length: float = 1.0, wakes: bool = True,
                          symmetry_planes: Optional[List[str]] = None,
                          output_vtp: Optional[str] = None,
                          accuracy: str = "standard") -> dict:
        """Derivatives of force and moment coefficients (coefficients: any of CL, CD, CDi, CFx,
        CFy, CFz, CMx, CMy, CMz; default CL; CDi is the induced drag from the wakes' far field,
        the drag to minimize on lifting bodies) for one freestream, through one adjoint solve:
        per degree of alpha and beta, per unit Mach number, per unit body rotation (damping
        derivatives) and per unit move of the reference point; and the surface points where
        moving the surface outward raises or lowers each coefficient most (per unit area).
        output_vtp writes the per-vertex derivatives for ParaView: d<name>_dx, the derivative
        with respect to each vertex's position, and d<name>_dn, the change per unit outward move
        per unit area."""
        return tasks.sensitivity(mesh_path, of=coefficients or ["CL"], speed=speed,
                                 alpha_deg=alpha_deg, beta_deg=beta_deg,
                                 rotation=tuple(rotation or (0.0, 0.0, 0.0)),
                                 reference_point=tuple(reference_point or (0.0, 0.0, 0.0)),
                                 density=density, mach=mach, reference_area=reference_area,
                                 reference_length=reference_length, wakes=wakes,
                                 symmetry=symmetry_planes or (), output=output_vtp,
                                 accuracy=accuracy)

    return mcp


def serve(http: Optional[str] = None) -> None:
    try:
        mcp = build()
    except ImportError as e:
        raise RuntimeError('the MCP server needs the "mcp" package: pip install "potflow[mcp]"'
                           ) from e
    if not http:
        mcp.run()
        return
    host, _, port = http.rpartition(":")
    host = host or "127.0.0.1"
    try:
        mcp.run("streamable-http", host=host, port=int(port))  # mcp >= 2
    except TypeError:
        mcp.settings.host, mcp.settings.port = host, int(port)  # mcp 1.x
        mcp.run(transport="streamable-http")


__all__ = ["build", "serve", "__version__"]
