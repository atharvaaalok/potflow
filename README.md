# potflow

Fast 3D potential-flow solver: surface pressure, velocity and forces on anything you can mesh, from
wings and drones to cars, buildings and furniture. One C++20 core with SIMD CPU, Apple GPU (Metal)
and, next, NVIDIA GPU (CUDA) backends, usable from Python, the shell, C++ and AI assistants (MCP).

```python
import potflow

solver = potflow.Solver(potflow.read_mesh("wing.stl"))
result = solver.solve(velocity=(30.0, 0.0, 2.0))
print(result.force, potflow.coefficients(result, reference_area=6.0)["CL"])
potflow.write_vtp("wing.vtp", solver.mesh, cell_data={"cp": result.cp})
```

## What it computes, and what it cannot

potflow solves inviscid, incompressible, irrotational flow around closed surfaces with a low-order
panel method (Morino's formulation: constant source and doublet triangles, the body's own mesh as
the panels). Lifting bodies shed semi-infinite wakes from their sharp trailing edges, found
automatically, with the Kutta condition built in.

Trust it for lift, induced effects, moments and pressures where the flow stays attached: wings,
propeller-free drones, streamlined bodies, windward faces. It has no viscosity, so it predicts no
friction drag and no separation: drag on bluff bodies (cars, buildings, tables) is not meaningful.

## Install

From source (needs a C++20 compiler; wheels on PyPI will follow):

```sh
pip install ./potflow            # or: uv pip install ./potflow
pip install "./potflow[mcp]"     # with the MCP server
```

## Command line

Everything prints JSON. Axes are the mesh's: at zero angles the freestream blows along +x; alpha
tilts it toward +z and beta toward +y.

```sh
potflow info wing.stl                                    # size, repairs, holes, trailing edges
potflow solve wing.stl --speed 30 --alpha 4 --area 6 --out wing.vtp
potflow sweep wing.stl --alpha -4 0 4 8 --area 6         # a lift curve
```

## AI assistants (MCP)

`potflow mcp` serves three tools (`mesh_info`, `solve_flow`, `sweep_angles`) to any MCP client.

```sh
claude mcp add potflow -- uvx --from "potflow[mcp]" potflow mcp           # Claude Code
codex mcp add potflow -- uvx --from "potflow[mcp]" potflow mcp            # Codex
```

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "potflow": { "command": "uvx", "args": ["--from", "potflow[mcp]", "potflow", "mcp"] } } }
```

Until the package is on PyPI, replace `potflow[mcp]` with the path to this directory plus `[mcp]`.
`potflow mcp --http 127.0.0.1:8765` serves streamable HTTP for web platforms.

## Performance

Apple M4 Max (16 CPU cores, 40 GPU cores), one condition, whole solve including setup:

| Case | Panels | Iterations | CPU backend | Metal backend |
|---|---|---|---|---|
| Sphere | 5,120 | 3 | 11 ms | 11 ms |
| Sphere | 20,480 | 3 | 116 ms | 26 ms |
| NACA 0012 wing, 4 degrees | 12,476 | 17 | 284 ms | 130 ms |
| NACA 0012 wing, 4 degrees | 37,244 | 21 | 2,187 ms | 574 ms |

The operator runs at 21 G panel pairs/s on the CPU and up to 213 G/s on the GPU (910 G/s with six
right-hand sides). The default backend, `auto`, picks the GPU from 5,000 panels. A near-field
incomplete-LU preconditioner keeps GMRES short: the two wings above take 105 and 149 iterations
without it. Sweeps with fixed wakes cost at most three solves (six with body rotation) however many
conditions they hold. The benchmarks are in [`bench/`](bench).

## Accuracy

Sphere against the exact solution: Cp RMS error 0.0067, 0.0029 and 0.0014 at 1,280, 5,120 and
20,480 panels, first order in panel size as expected of constant panels. A NACA 0012 wing of aspect
ratio 6 (4,220 panels) has a lift slope of 4.52 per radian; Helmbold's equation gives 4.53.

The CPU and GPU backends evaluate kernels in float and accumulate in double (or float-float). Their
operators agree with the double-precision reference to 2e-5 or better. Solved Cp differs from the
reference by about 2e-4 RMS on a wing, and by up to 6e-3 on the last panel before a sharp trailing
edge. The far-field approximation (10 panel radii by default) changes sphere Cp by at most 7e-4.
The kernels and their float forms are described in [`docs/kernels.md`](docs/kernels.md).

## C++

```cmake
add_subdirectory(potflow)
target_link_libraries(app PRIVATE potflow::core)
```

```cpp
#include "potflow/solver.hpp"
potflow::Solver solver(potflow::read_mesh("wing.stl"));
potflow::Result r = solver.solve({.velocity = {30, 0, 2}});
```

Build and test: `cmake -B build && cmake --build build && build/tests/potflow_tests`.

## License

Apache-2.0. See [LICENSE](LICENSE).
