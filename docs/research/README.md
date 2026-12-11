# Research behind potflow

Before any code was written (8 December 2026), we surveyed the literature and existing codes for a
fast 3D potential-flow solver: formulations, panel kernels and their floating-point behaviour, fast
summation and preconditioning, GPU and CPU hardware, and packaging. It is published so that anyone
can check our reasoning, extend the solver, or build their own.

- [`report.md`](report.md): the synthesis, with the recommended design and why.
- [`notes/`](notes): the five topic notes behind it, with more detail and every source:
  [formulations and existing codes](notes/formulations_and_codes.md),
  [kernels and validation](notes/kernels_and_validation.md),
  [fast solvers](notes/fast_solvers.md),
  [hardware](notes/hardware_optimization.md),
  [language, packaging and integration](notes/language_packaging_integration.md).

AI research agents (Claude) gathered the sources and wrote the notes and the report, at our
direction. Claims carry links to their sources, and estimates are marked as ours. Check a claim
against its source before relying on it. `pfx` in the text is a working name from before the
package was named potflow.

## Where potflow departs from the report

The report is kept as written. Measurements while building changed some choices:

- **No dense LU tier.** Every size is solved matrix-free with GMRES. Below 6,000 panels every
  panel is summed directly, on every backend, so that all solve the same discrete problem; above
  that, a Cartesian Taylor treecode (order 4, opening angle 0.4) is used rather than a barycentric
  Lagrange treecode or an FMM.
- **Preconditioning:** restricted additive Schwarz with dense blocks on every backend, not
  block-Jacobi; a near-field incomplete LU in nested-dissection order where the blocks would not
  fit in memory.
- **CPU code:** our own SIMD kernels for NEON, AVX2 and AVX-512, and our own thread pool, rather
  than Highway and OpenMP (so the Python wheels carry no OpenMP runtime).
- **Metal:** an Objective-C++ host, with the kernels compiled at run time from embedded source,
  rather than metal-cpp.
- **No C ABI.** The interfaces are the C++ API, Python (nanobind), the command line and MCP.
- **Not built (yet):** relaxed wakes and the pressure Kutta correction.

The open questions the report raises (float accuracy on Morino systems, kernel throughput, where
the fast methods pay off) are answered by measurement in the [README](../../README.md) and
[`docs/kernels.md`](../kernels.md).
