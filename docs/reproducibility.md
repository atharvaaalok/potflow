# Reproducibility: what repeats, and what agrees to what

A solve has three levels of reproducibility. With the same build on the same machine, results
repeat bit for bit. Across machines, operating systems, compilers and instruction sets, every build
solves the same discrete problem, and results agree to float rounding. Across backends, and where
memory changes the preconditioner, they agree within the solves' tolerance.

## Bit for bit

On every backend (CPU, reference, Metal and CUDA), a solve, `velocity_at` and a gradient repeat
exactly:

- **from run to run** and on **any number of threads.** Sums are in a fixed order: GMRES's dot
  products in fixed chunks, the CPU's kernels per target, the GPUs' in each SIMD-group's or
  warp's order (CUDA's parts of a split sum stored apart and added in order), and the transposes
  and shape passes gather over inverted lists into fixed slots, without atomics.
- **whatever the solver did before.** Each solve, and each adjoint solve, starts from zero and
  decides afresh whether to precondition. A design step (`Solver.moved`) solves and
  differentiates as a new solver for the moved mesh would. A design's gradient therefore does not
  depend on the designs before it, and an optimizer sees no hysteresis.

On NVIDIA GPUs how many parts a sum is split into depends on the problem, not on the GPU's size,
so GPUs of different sizes add in the same order; they differ only where their compiled kernels
round differently (below).

## To rounding: the same discrete problem everywhere

The discrete choices are functions of the mesh and the options alone, so every platform makes
the same ones:

- **The k-d tree** (panel clusters, block preconditioner, treecode) breaks ties by position and
  then by index, never by the standard library's `nth_element`. libc++ and libstdc++ once split
  differently, and Linux's lift differed from macOS's by 2e-4.
- **Dense or treecode**: every backend switches to the treecode at 6,000 panels.
- **Exact kernel or point form**: decided per pair, never per SIMD batch, so 4-, 8- and 16-lane
  CPUs and GPUs choose alike.
- **The mesh's order and place**: shuffling faces and vertices gives the same clusters, and the
  solver works about the mesh's own centre, so neither moves results beyond rounding.

What remains is float rounding: the kernels run in float, and compilers, instruction sets (FMA,
vector width) and math libraries round differently. On wings with wakes:

| Compared | Lift | Cp, RMS | Cp, largest |
|---|---:|---:|---:|
| Run to run, threads, solver history | identical | identical | identical |
| macOS (Clang, libc++) vs Linux (GCC, libstdc++), 9,756 panels | 4e-7 | 7e-6 | 1.3e-4 |
| The same, 96,476 panels | 1.2e-6 | 5e-5 | 4.4e-3 |
| Faces and vertices shuffled, 6,524 panels | 1e-7 | 5e-6 | 9e-5 |
| Moved 10 chords along x, 6,524 panels | 1e-7 | 1.4e-5 | 5e-4 |
| Portable vs AVX2 or AVX-512 kernels (CI's bound) | 2e-6 | 2e-5 | 5e-4 |

Lift is relative; Cp is absolute. The largest Cp differences sit at trailing edges, and most of
all where they meet the tips, whose surface-gradient stencils amplify rounding. Per-vertex
gradients, which cancel large terms, agree to about 1e-4 of their largest entry on the 6,524-panel
wing, and less closely on finer meshes (as between backends, below).

CI checks repeats, thread counts, solver history, instruction sets and the mesh's order on Linux
x86, Linux ARM and macOS (`tests/test_reproducibility.cpp`), and compares lift, induced drag,
moment and a gradient's norm with values stored from macOS. Where a GPU is present,
`tests/test_gradient.cpp` checks that Metal's or CUDA's solves, flow fields and gradients repeat
bit for bit.

GPUs compile their kernels for the device present: Metal at run time, CUDA through its driver
unless `POTFLOW_CUDA_ARCHS` names architectures. Another GPU model or driver may therefore round
differently.

## Within the tolerance

GMRES stops at a relative residual of `tolerance` (1e-6 by default), and two computations that
round differently stop at slightly different solutions. Two such cases:

- **Backends.** CPU and Metal agree on a 9,756-panel wing to 4e-7 in lift, 1.5e-5 RMS in Cp
  and 2e-4 of the largest entry in lift's gradient, and on a 96,476-panel wing to 9e-6, 9e-5 and
  4e-3.
- **Memory.** Where a backend's block preconditioner would not fit in memory (a quarter of it on
  CPUs, half the GPU's working set on Apple GPUs), the host's ILU stands in. It solves to the
  same tolerance by another path, so the same problem can give slightly different results on a
  machine with less memory. `Stats.preconditioner` says which one ran.

A tighter `tolerance` brings both closer. Changing the options (`tolerance`, `tree_theta`,
`far_field`, wakes, sheets) changes the problem, and so may a new version of potflow.

## What to record

To reproduce a result, record with it:

- `potflow.build_info()`: version, compiler, standard library, target and backends;
- `Stats.backend`: the instruction set or GPU, and `-tree` with the treecode;
- `Stats.preconditioner`;
- the options given.

The CLI's and MCP tools' results include the first three as `build`, `backend` and
`preconditioner`.
