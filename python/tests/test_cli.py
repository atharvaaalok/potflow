"""The command line and the MCP tools, on a small wing written to STL."""

import asyncio
import functools
import json
import math
import struct

import pytest

import potflow
from potflow import cli


def write_stl(path, mesh):
    v, f = mesh.vertices, mesh.faces
    with open(path, "wb") as out:
        out.write(b"\0" * 80 + struct.pack("<I", len(f)))
        for a, b, c in f:
            out.write(struct.pack("<3f", 0, 0, 0))
            for i in (a, b, c):
                out.write(struct.pack("<3f", *v[i]))
            out.write(b"\0\0")


@pytest.fixture(scope="module")
def wing(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "wing.stl"
    write_stl(path, potflow.shapes.naca_wing("2412", 1.0, 5.0, 12, 10))
    return path


def run(capsys, *args):
    assert cli.main([str(a) for a in args]) == 0
    return json.loads(capsys.readouterr().out)


def test_solve(wing, tmp_path, capsys):
    out = run(capsys, "solve", wing, "--speed", 20, "--alpha", 5, "--area", 5,
              "--out", tmp_path / "w.vtp")
    assert out["trailing_edges"] == 10 and out["warnings"] == []
    assert 0.3 < out["coefficients"]["CL"] < 0.8
    assert out["dynamic_pressure"] == pytest.approx(0.5 * 1.225 * 400)
    assert (tmp_path / "w.vtp").exists()
    high = run(capsys, "solve", wing, "--speed", 20, "--alpha", 5, "--area", 5,
               "--accuracy", "high")
    assert high["coefficients"]["CL"] == pytest.approx(out["coefficients"]["CL"], rel=0.01)
    with pytest.raises(ValueError, match="accuracy"):
        potflow.tasks.solve(wing, accuracy="max")


def test_thin_sheet(tmp_path, capsys):
    path = tmp_path / "plate.stl"
    write_stl(path, potflow.shapes.plate(1.0, 4.0, 8, 16))
    out = run(capsys, "info", path)
    assert out["sheet_panels"] == 256 and out["trailing_edges"] == 16 and out["warnings"] == []
    out = run(capsys, "solve", path, "--alpha", 5, "--area", 4, "--out", tmp_path / "p.vtp")
    assert out["sheet_panels"] == 256 and 0.25 < out["coefficients"]["CL"] < 0.4
    assert 'Name="cp_back"' in (tmp_path / "p.vtp").read_bytes().decode("latin-1")


def test_compressible(tmp_path, capsys):
    path = tmp_path / "sphere.stl"
    write_stl(path, potflow.shapes.sphere(1.0, 3))
    out = run(capsys, "solve", path, "--mach", 0.7)
    assert out["mach"] == 0.7 and out["supersonic_fraction"] > 0.3
    assert any("supersonic" in w for w in out["warnings"])
    out = run(capsys, "solve", path, "--mach", 0.4)
    assert out["supersonic_fraction"] == 0 and out["warnings"] == []
    assert "mach" not in run(capsys, "solve", path)
    assert cli.main(["solve", str(path), "--mach", "1.2"]) == 1
    assert "Mach" in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.filterwarnings("ignore:potflow")
def test_unconverged(wing, capsys, monkeypatch):
    assert run(capsys, "solve", wing, "--alpha", 5)["converged"]
    monkeypatch.setattr(potflow.tasks, "Solver",
                        functools.partial(potflow.Solver, max_iterations=2))
    out = run(capsys, "solve", wing, "--alpha", 5)
    assert not out["converged"] and "did not converge" in out["warnings"][0]
    out = run(capsys, "sensitivity", wing, "--alpha", 5, "--area", 5)
    assert not out["adjoint"]["converged"] and len(out["warnings"]) == 2


def test_building_on_the_ground(tmp_path, capsys):
    box = potflow.shapes.box(2.0, 2.0, 2.0, 8)
    v, f = box.vertices, box.faces
    path = tmp_path / "building.stl"
    write_stl(path, potflow.Mesh(v, f[v[f].mean(axis=1)[:, 2] > 0]))  # no floor
    assert run(capsys, "info", path)["sheet_panels"] > 0  # on its own: an open shell
    out = run(capsys, "info", path, "--symmetry", "z=0")
    assert out["sheet_panels"] == 0 and out["hole_edges"] == 0 and out["warnings"] == []
    out = run(capsys, "solve", path, "--symmetry", "z=0", "--velocity", 10, 4, 0)
    assert out["force"][2] > 0 and out["warnings"] == []  # suction on the roof
    assert cli.main(["solve", str(path), "--symmetry", "z=0", "--alpha", "5"]) == 1
    assert "symmetric" in json.loads(capsys.readouterr().err)["error"]
    assert cli.main(["solve", str(path), "--symmetry", "w"]) == 1
    capsys.readouterr()


def test_sweep_fixed_wake(wing, capsys):
    out = run(capsys, "sweep", wing, "--alpha", 0, 4, 8, "--area", 5, "--fixed-wake")
    cl = [r["coefficients"]["CL"] for r in out["rows"]]
    assert 0 < cl[0] < cl[1] < cl[2]  # cambered: lifts at zero incidence
    assert cl[2] - cl[1] == pytest.approx(cl[1] - cl[0], rel=0.05)  # linear in alpha


def test_info_and_errors(wing, tmp_path, capsys):
    out = run(capsys, "info", wing)
    assert out["faces"] > 0 and out["repair"]["boundary_edges"] == 0
    assert out["trailing_edges"] == 10 and out["sheet_panels"] == 0
    assert out["oversized_area"] == 0 and out["warnings"] == []
    path = tmp_path / "cad_box.stl"  # two triangles a side, as CAD exports a box
    write_stl(path, potflow.shapes.box(1.0, 1.0, 1.0, 1))
    out = run(capsys, "info", path)
    assert out["oversized_area"] == 1 and any("too large" in w for w in out["warnings"])
    assert cli.main(["solve", "nowhere.stl"]) == 1
    assert "error" in json.loads(capsys.readouterr().err)


def test_sensitivity(wing, tmp_path, capsys):
    out = run(capsys, "sensitivity", wing, "--of", "CL", "CMy", "--speed", 20, "--alpha", 4,
              "--area", 5, "--ref", 0.25, 0, 0, "--out", tmp_path / "s.vtp")
    assert set(out["derivatives"]) == {"CL", "CMy"} and out["warnings"] == []
    # The lift slope per degree, against solves either side.
    cl = [run(capsys, "solve", wing, "--speed", 20, "--alpha", a, "--area", 5)
          for a in (3.9, 4.1)]
    cl = [c["coefficients"]["CL"] for c in cl]
    assert out["derivatives"]["CL"]["alpha_deg"] == pytest.approx((cl[1] - cl[0]) / 0.2, rel=2e-3)
    assert 0.04 < out["derivatives"]["CL"]["alpha_deg"] < 0.1
    # CMy = CMy(0) - x_ref CFz / L: its derivative along the reference point's x is CFz.
    solved = potflow.tasks.solve(wing, speed=20, alpha_deg=4, reference_area=5)
    cfz = solved["coefficients"]["CF"][2]
    assert out["derivatives"]["CMy"]["reference_point"][0] == pytest.approx(cfz, rel=1e-9)
    shape = out["derivatives"]["CL"]["shape"]
    assert shape["raise_most"]["per_area"] > 0 > shape["lower_most"]["per_area"]
    assert (tmp_path / "s.vtp").stat().st_size > 0
    with pytest.raises(ValueError, match="reference_area"):
        potflow.tasks.sensitivity(wing)
    with pytest.raises(ValueError, match="unknown coefficient"):
        potflow.tasks.sensitivity(wing, of=("lift",), reference_area=5)


def test_mcp_tools(wing):
    mcp_server = pytest.importorskip("potflow.mcp_server")
    pytest.importorskip("mcp")
    server = mcp_server.build()

    async def call():
        tools = {t.name for t in await server.list_tools()}
        assert {"mesh_info", "solve_flow", "sweep_angles", "shape_sensitivity"} <= tools
        args = {"mesh_path": str(wing), "alpha_deg": 4.0, "reference_area": 5.0}
        return (await server.call_tool("solve_flow", args),
                await server.call_tool("shape_sensitivity", {**args, "coefficients": ["CD"]}))

    def payload(result):
        # mcp 2 returns a CallToolResult; mcp 1 content blocks, possibly with structured output.
        if hasattr(result, "content"):
            blocks = result.content
        else:
            blocks = result[0] if isinstance(result, tuple) else result
        return json.loads(blocks[0].text)

    solved, sensitivity = asyncio.run(call())
    assert payload(solved)["coefficients"]["CL"] > 0.2
    assert payload(sensitivity)["derivatives"]["CD"]["alpha_deg"] > 0
