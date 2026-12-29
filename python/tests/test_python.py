"""The Python API end to end: meshes, solves, results as NumPy arrays, files."""

import math
import warnings

import numpy as np
import pytest

import potflow


def test_mesh_from_arrays_and_views():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])  # int64: converted
    m = potflow.Mesh(v, f)
    assert m.num_vertices == 4 and m.num_faces == 4
    assert np.array_equal(m.vertices, v)
    assert m.faces.dtype == np.uint32 and m.faces.shape == (4, 3)
    assert not m.vertices.flags.writeable


def test_mesh_rejects_bad_faces():
    with pytest.raises(ValueError):
        potflow.Mesh(np.zeros((3, 3)), np.array([[0, 1, 5]]))


def test_sphere_pressure_matches_theory():
    solver = potflow.Solver(potflow.shapes.sphere(1.0, 4))
    r = solver.solve(velocity=(1.0, 0.0, 0.0))
    c = solver.mesh.vertices[solver.mesh.faces].mean(axis=1)
    cos = c[:, 0] / np.linalg.norm(c, axis=1)
    exact = 1 - 2.25 * (1 - cos**2)
    assert np.sqrt(np.mean((r.cp - exact) ** 2)) < 0.01
    assert r.cp.shape == (solver.mesh.num_faces,)
    assert r.velocity.shape == (solver.mesh.num_faces, 3)
    # d'Alembert: no force on a closed body, here to within a drag count (the treecode, on by
    # default from a few thousand panels on GPUs, leaves about 1e-5).
    assert np.linalg.norm(r.force) < 1e-4 * r.dynamic_pressure * np.pi
    assert r.conditions.velocity == (1.0, 0.0, 0.0)


def test_solve_all_matches_single_solves():
    solver = potflow.Solver(potflow.shapes.ellipsoid(1.0, 0.5, 0.3, 3), backend="cpu")
    conds = [potflow.Conditions(velocity=(1, a, 0.2)) for a in (0.0, 0.3, -0.5)]
    together = solver.solve_all(conds)
    for c, r in zip(conds, together):
        alone = solver.solve(velocity=c.velocity)
        assert np.max(np.abs(alone.cp - r.cp)) < 1e-4


def test_unconverged_solves_warn():
    wing = potflow.shapes.naca_wing("0012", 1.0, 6.0, 12, 6)
    short = potflow.Solver(wing, backend="cpu", max_iterations=2)
    with pytest.warns(RuntimeWarning, match="solve did not converge") as caught:
        r = short.solve(velocity=(1.0, 0.0, 0.1))
    assert caught[0].filename == __file__  # the caller's line
    assert not r.converged and r.iterations == 2 and r.residual > 1e-6
    with pytest.warns(RuntimeWarning, match="solve did not converge"):
        assert not any(q.converged for q in short.solve_all([r.conditions] * 2))
    with pytest.warns(RuntimeWarning, match="adjoint solve did not converge"):
        assert not short.gradient(r, potflow.Cotangents(force=(0, 0, 1))).converged
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver = potflow.Solver(wing, backend="cpu")
        r = solver.solve(velocity=(1.0, 0.0, 0.1))
        assert r.converged
        assert solver.gradient(r, potflow.Cotangents(force=(0, 0, 1))).converged
        with pytest.raises(RuntimeWarning):
            short.solve(velocity=(1.0, 0.0, 0.1))


def test_velocity_in_the_flow():
    solver = potflow.Solver(potflow.shapes.sphere(1.0, 4))
    r = solver.solve(velocity=(2.0, 0.0, 0.0))
    v = solver.velocity_at(np.array([[0.0, 0.0, 3.0]]), r)
    # Off the equator at r = 3: U (1 + a^3 / (2 r^3)).
    assert v.shape == (1, 3)
    assert v[0, 0] == pytest.approx(2.0 * (1 + 1 / 54), rel=5e-3)


def test_compressible_sphere():
    # Linear theory: at Mach m the sphere's flow is incompressible flow about the prolate spheroid
    # it stretches to (eccentricity m), so the speed at the equator is 1 + a0 / ((2 - a0) beta^2).
    m = 0.5
    beta2 = 1 - m * m
    a0 = 2 * beta2 / m**3 * (math.atanh(m) - m)
    q = 1 + a0 / ((2 - a0) * beta2)
    cp_min = ((1 + 0.2 * m * m * (1 - q * q)) ** 3.5 - 1) / (0.7 * m * m)
    solver = potflow.Solver(potflow.shapes.sphere(1.0, 4), backend="cpu")
    r = solver.solve(velocity=(1.0, 0.0, 0.0), mach=m)
    assert r.cp.min() == pytest.approx(cp_min, abs=0.01)
    assert r.cp.min() < solver.solve(velocity=(1.0, 0.0, 0.0)).cp.min() - 0.04
    assert r.conditions.mach == m and r.supersonic_fraction == 0
    assert solver.solve_all([potflow.Conditions(mach=0.7)])[0].supersonic_fraction > 0.3
    with pytest.raises(ValueError):
        solver.solve(mach=1.0)


def test_half_wing_on_its_symmetry_plane():
    wing = potflow.shapes.naca_wing("2412", 1.0, 6.0, 12, 10)
    v, f = wing.vertices, wing.faces
    keep = v[f].mean(axis=1)[:, 1] > 0
    half = potflow.Mesh(v, f[keep])
    a = math.radians(4.0)
    vel = (math.cos(a), 0.0, math.sin(a))
    whole = potflow.Solver(wing).solve(velocity=vel)
    solver = potflow.Solver(half, symmetry_planes=[potflow.Plane(normal=(0, 1, 0))])
    r = solver.solve(velocity=vel)
    assert r.cp.shape == (keep.sum(),) and solver.stats.trailing_edges == 5
    # The whole wing's halves are mirror images: equal but for single-precision rounding.
    cl = potflow.coefficients(r, reference_area=3.0)["CL"]
    assert cl == pytest.approx(potflow.coefficients(whole, reference_area=6.0)["CL"], rel=2e-4)
    with pytest.raises(ValueError):
        solver.solve(velocity=(1.0, 0.1, 0.0))  # sideslip is not symmetric


def test_wing_lifts():
    solver = potflow.Solver(potflow.shapes.naca_wing("2412", 1.0, 6.0, 16, 12))
    a = math.radians(4.0)
    r = solver.solve(velocity=(math.cos(a), 0.0, math.sin(a)))
    k = potflow.coefficients(r, reference_area=6.0)
    assert 0.3 < k["CL"] < 0.7
    assert solver.stats.trailing_edges == 12
    assert solver.stats.wake_strips == 12


def test_thin_sheet_plate():
    solver = potflow.Solver(potflow.shapes.plate(1.0, 6.0, 12, 24))
    solver.prepare(velocity=(1.0, 0.0, 0.0))
    st = solver.stats
    assert st.sheet_panels == solver.mesh.num_faces and st.hole_edges == 0
    assert st.trailing_edges == 24  # its trailing edge; the leading edge and tips shed nothing
    a = math.radians(5.0)
    r = solver.solve(velocity=(math.cos(a), 0.0, math.sin(a)))
    cl = potflow.coefficients(r, reference_area=6.0)["CL"]
    assert cl / a == pytest.approx(4.15, rel=0.02)  # lifting-surface theory, aspect ratio 6
    cp, back = np.asarray(r.cp), np.asarray(r.cp_back)
    assert cp.shape == back.shape and np.median(back - cp) > 0  # suction on the front (+z) side
    assert np.asarray(r.velocity_back).shape == (solver.mesh.num_faces, 3)
    off = potflow.Solver(potflow.shapes.plate(1.0, 6.0, 4, 8), thin_sheets=False)
    off.prepare()
    assert off.stats.sheet_panels == 0 and off.stats.hole_edges == 2 * (4 + 8)


def test_write_vtp(tmp_path):
    solver = potflow.Solver(potflow.shapes.sphere(1.0, 2))
    r = solver.solve()
    path = tmp_path / "sphere.vtp"
    potflow.write_vtp(path, solver.mesh, cell_data={"cp": r.cp, "velocity": r.velocity})
    text = path.read_bytes()[:400].decode("ascii", "replace")
    assert "VTKFile" in text and 'Name="cp"' in path.read_bytes().decode("latin-1")


def test_errors_are_python_exceptions(tmp_path):
    with pytest.raises(ValueError):
        potflow.Solver(potflow.shapes.sphere(1.0, 1), backend="warp-drive")
    with pytest.raises(RuntimeError):
        potflow.read_mesh(tmp_path / "missing.stl")
