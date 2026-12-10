# Language, Build, Packaging and Integration Choices for a Multi-Backend (CUDA / Metal / SIMD-CPU) Potential-Flow Panel Solver (research as of 2026-12-08)

Scope note: these notes cover language/toolchain choice, Python bindings, wheel/distribution design, C/C++ API and CLI, MCP integration, mesh I/O, and engineering practice. Solver numerics (BEM formulation, FMM/H-matrix, preconditioners) are out of scope. All dates are as reported by the cited source; "late 2026" means research date 2026-12-08.

---

## Q1. Which language/toolchain? (CUDA, Metal, SIMD-CPU kernels; FFI; dispatch; BLAS/LAPACK access; Rust GPU maturity; Julia; Warp/Triton/JAX/Taichi; Mojo; head-to-head benchmarks)

### Takeaway
Use a **C++20 core** with **CUDA C++ kernels**, **Metal Shading Language kernels driven by Apple's header-only metal-cpp**, and **multi-ISA CPU SIMD with runtime dispatch** (the ggml/llama.cpp pattern). As of December 2026 every alternative fails at least one hard requirement. Rust's CUDA-kernel tooling is officially "not production-ready" (NVIDIA, Sep 2026). Julia's AOT/embedding is still experimental and produces 100+ MB bundles. Warp and JAX have no Apple-GPU path. Mojo only became open source in August 2026 and its Python packaging is immature. Taichi is in maintenance mode.

### Cited Findings

**C++ / CUDA / Metal (incumbent path)**
- metal-cpp is Apple's official header-only C++ interface to Metal. Apple claims "No measurable overhead compared to calling Metal Objective-C headers, due to inlining of C++ function calls" and "No usage of wrapper containers that require additional allocations". It requires C++17 at minimum. You link the Foundation, QuartzCore and Metal frameworks. Objects follow Cocoa allocation rules and get no ARC, so memory management is manual. — [Apple: Getting started with Metal-cpp](https://developer.apple.com/metal/cpp/)
- A precompiled `.metallib` can be loaded from in-memory bytes with `newLibraryWithData:error:`, which "takes a binary blob containing code for the functions in a library and returns a MTLLibrary". The API needs a `dispatch_data_t` wrapper around the bytes. — [Apple Metal Programming Guide: Functions and Libraries](https://developer.apple.com/library/archive/documentation/Miscellaneous/Conceptual/MetalProgrammingGuide/Prog-Func/Prog-Func.html); [wgpu-hal library_from_metallib.rs (Firefox searchfox)](https://searchfox.org/comm-central/source/third_party/rust/wgpu-hal/src/metal/library_from_metallib.rs); [Apple: Metal shader converter](https://developer.apple.com/metal/shader-converter)
- llama.cpp/ggml offers `GGML_METAL_EMBED_LIBRARY`, which embeds the Metal shader library in the compiled binary, so "no external .metallib file is required at runtime". The option came over from whisper.cpp. These are secondary/mirror sources, not the official build docs. — [Mintlify mirror of ggml Metal backend docs](https://www.mintlify.com/ggml-org/ggml/backends/metal); [llama.cpp commit mirror](https://app.semanticdiff.com/gh/ngxson/llama.cpp/commit/890559ab28e354052e16e770155ad007fd0856e8)
- ggml also supports CPU SIMD runtime dispatch. `GGML_BACKEND_DL` builds backends as dynamic libraries, and `GGML_CPU_ALL_VARIANTS` (which requires `GGML_BACKEND_DL`) builds one CPU module per ISA level (e.g., sse42, haswell/AVX2, AVX-512, AMX). Apps call `ggml_backend_load_all()`. The best CPU variant is picked automatically (PR #10606, "automatic selection of best CPU backend"). Unloading is not yet safe. — [llama.cpp PR #10469 commit mirror](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/5931c1f233c616083d64e41a228249d58e039aa5); [PR #10606 commit mirror](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/3420909dffa50e70660524797a1e715a717684d2); [llama-cpp-python issue #2069 (wheel contains libggml-cpu-haswell.so, -sse42.so, ...)](https://github.com/abetlen/llama-cpp-python/issues/2069); [DeepWiki llama.cpp CUDA backend](https://deepwiki.com/ggml-org/llama.cpp/4.2-cuda-backend); [Gentoo USE flag note: GGML_NATIVE incompatible with GGML_BACKEND_DL](https://arran4.github.io/gentoo-packages/uses/dynamic-backends)

**Apple CPU matrix hardware (M4: SME, successor to AMX) and Accelerate**
- M4 exposes ARM SME, the successor to Apple's undocumented AMX. Apple's AMX ISA on M1–M3 "is undocumented". — [Hello SME! (arXiv 2409.18779)](https://arxiv.org/pdf/2409.18779); [tzakharko/m4-sme-exploration](https://github.com/tzakharko/m4-sme-exploration)
- FP32 SME throughput exceeds 2.3 TFLOPS on M4, 3.6x the multi-core NEON rate. But "the SME performance of other datatypes (FP64, FP16, BF16, I8) on M4 is comparatively low". — [tzakharko/m4-sme-exploration](https://github.com/tzakharko/m4-sme-exploration)
- On one P-core, Accelerate BLAS reaches 1825 FP32 GFLOPS at M=N=K=512, about 91% of measured peak. JIT-generated SME kernels beat Accelerate for small GEMMs in almost all tested configurations. A 2025 MPGEMM library reports a 1.23x average speedup over Accelerate. — [Hello SME! (arXiv 2409.18779)](https://arxiv.org/pdf/2409.18779); [Demystifying ARM SME (arXiv 2512.21473)](https://arxiv.org/html/2512.21473v1); [Uni Jena SME GEMM notes](https://scalable.uni-jena.de/opt/sme/gemm.html)

**Rust GPU options (status late 2026)**
- NVIDIA announced "CUDA Rust" on 2026-09-08 with two tracks. **cuda-oxide** (SIMT) is a custom `rustc` codegen backend going Rust MIR → Pliron IR → LLVM IR → PTX, and is "early alpha". **cutile-rs** (tile model) JIT-compiles through CUDA Tile IR. NVIDIA says: "Both projects are early-stage and neither is production-ready... Coverage is incomplete and APIs will move." The post gives no performance comparison against CUDA C++. — [NVIDIA Technical Blog: Introducing CUDA Rust](https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels/)
- cuda-oxide v0.1 shipped in May 2026. v0.3 was covered on 2026-10-31. — [Phoronix: CUDA-Oxide 0.1](https://phoronix.com/news/nvidia-cuda-oxide-0.1); [Phoronix: CUDA Oxide 0.3](https://phoronix.com/news/CUDA-Oxide-0.3)
- The community Rust-CUDA project (NVVM IR target) was "rebooted" in 2025 after 3+ years dormant. It is still labelled early development, and its maintainers asked for more maintainers. — [rust-gpu blog, Mar 2025](https://rust-gpu.github.io/blog/2025/03/18/rust-cuda-update); [rust-gpu blog, Aug 2025](https://rust-gpu.github.io/blog/2025/08/11/rust-cuda-update)
- cudarc (0.19.x) is a host-side crate: safe wrappers over the CUDA driver, NVRTC, cuBLAS, cuDNN, etc. NVIDIA's ecosystem page describes it as complementary to cuda-oxide. — [cudarc README (docs.rs 0.19.6)](https://docs.rs/crate/cudarc/0.19.6/source/README.md); [NVIDIA cuda-rust ecosystem appendix](https://nvidia.github.io/cuda-rust/appendix/ecosystem.html)
- CubeCL compiles one `#[cube]` Rust function to CUDA, HIP, Metal (via a C++/MSL compiler path), SPIR-V, WGSL, or CPU SIMD, with runtime autotuning. It is at 0.10 stable / 0.11 pre-release, and its kernel libraries now live in a separate "cubek" repo. I found no independent CubeCL vs native CUDA/Metal benchmarks. — [tracel-ai/cubecl](https://github.com/tracel-ai/cubecl); [docs.rs cubecl 0.11.0-pre.1](https://docs.rs/crate/cubecl/0.11.0-pre.1/source/README.md)
- metal-rs is deprecated: "Use of this crate is deprecated as the objc ecosystem of mac system bindings are unmaintained. For new development, please use objc2 and objc2-metal". wgpu's migration to objc2-metal (PR #5641) was merged on 2026-01-28. — [docs.rs metal crate](https://docs.rs/crate/metal/latest); [wgpu PR #5641](https://www.github.com/gfx-rs/wgpu/pull/5641)
- kifmm-rs (Rust kernel-independent FMM, JOSS June 2025) offers a C API via Rust's C ABI plus Python bindings via maturin. It is Unix-only and part of the Bempp project. Its design relies on CPU BLAS operations with high operational intensity, and no GPU support was found. — [JOSS paper](https://joss.theoj.org/papers/10.21105/joss.07124); [bempp/kifmm](https://github.com/bempp/kifmm); [bempp-rs on PyPI](https://pypi.org/project/bempp-rs)

**Julia**
- Julia 1.12 (Oct 2025) introduced an *experimental* `--trim` feature for juliac static compilation. — [Julia 1.12 highlights](https://julialang.org/blog/2025/10/julia-1.12-highlights/)
- Users report problems. `--trim` broke for non-trivial code because of dynamic `ccall` library names (issue #57707). Julia could not call a juliac-compiled library. Thread-safety questions remain for embedded `jl_*` calls. A Windows bundle on 1.12.2 was 117 MB, and one thread is titled "Is it normal for juliac to still produce 280 MB of libraries for a 'println' example?" — [Discourse: self-contained library](https://discourse.julialang.org/t/creating-fully-self-contained-and-pre-compiled-library/131374/14); [Discourse: juliac demo 117MB](https://discourse.julialang.org/t/self-contained-juliac-demonstration/134366/2); [Discourse: 280 MB thread](https://discourse.julialang.org/t/is-it-normal-for-juliac-to-still-produce-280-mb-of-libraries-for-a-println-example/133140)

**Python-embedded kernel DSLs**
- NVIDIA Warp is Apache-2.0. Its macOS wheels "support CPU execution but not Metal acceleration". Default PyPI Linux/Windows wheels use CUDA 13.x and need R580+ drivers and sm_75+. CUDA 12 builds (`+cu12`) are only on GitHub Releases. — [Warp installation docs](https://nvidia.github.io/warp/latest/user_guide/installation.html); [NVIDIA/warp README](https://github.com/Nvidia/warp)
- JAX: "JAX is not supported on Mac/OSX GPU; instead use the standard CPU installation commands". The same page's support table lists Apple GPU as "experimental", so the page contradicts itself. — [JAX installation](https://docs.jax.dev/en/latest/installation.html)
- Taichi's last noted release is v1.7.1 (April 2024). Maintainers said development "has slowed" because of a pivot to a commercial GenAI product. A contributor reported it is in "maintenance/bugfix mode" (hearsay). — [taichi-dev/taichi discussion #8506](https://github.com/taichi-dev/taichi/discussions/8506)

**Mojo (late 2026)**
- "Mojo🔥 is now open source!" was posted 2026-08-18 (Apache 2.0 with LLVM extensions). Modular 26.6 (2026-09-17) opened compiler contributions and refers to "Mojo 1.1". MAX became source-available on 2026-10-22. Modular's site footer now reads "A Qualcomm Company". — [Modular blog index](https://www.modular.com/blog); a third-party source says outside contributions were targeted for end of year — [Better Stack guide](https://betterstack.com/community/guides/ai/mojo/); [Jon Peddie Research](https://www.jonpeddie.com/news/qualcomm-opens-mojo-to-challenge-cuda/)
- Apple-GPU support: Modular 25.7 (2025-11-20) ran 20 GPU puzzles on Apple silicon. A EuroLLVM 2026 talk lists support for Apple GPU M2–M5 via AIR bitcode, Metal 3.2. — [Modular 25.7 post](https://www.modular.com/blog/modular-25-7-faster-inference-safer-gpu-programming-and-a-more-unified-developer-experience); [Modular forum: Apple Silicon GPU support](https://forum.modular.com/t/apple-silicon-gpu-support-in-mojo/2295); [EuroLLVM 2026 slides](https://www.llvm.org/devmtg/2026-04/slides/quick_talk/quick_talk_panchenko.pdf)
- Calling Mojo from Python works through `PythonModuleBuilder` / a `PyInit_<module>` export, and was described as beta in late 2025. A forum thread asking how to build a *pre-built* Python extension from a Mojo package suggests that wheel workflow is not well documented. — [Mojo manual: Calling Mojo from Python](https://docs.modular.com/mojo/manual/python/mojo-from-python); [Modular forum: pre-built extension](https://forum.modular.com/t/how-to-create-a-pre-built-python-extension-from-a-mojo-package/2072); [Deep Engineering #21](https://deepengineering.substack.com/p/deep-engineering-21-mojopython-interop)

**Published head-to-head comparisons**
- Godoy et al. (IPDPSW 2023) ran a GEMM benchmark on Frontier's Crusher testbed (MI250X) and on A100 nodes. "Julia and Kokkos perform comparably with C/OpenMP on CPUs, while Julia implementations are competitive with CUDA and HIP on GPUs". Gaps showed up for Julia FP32 and Kokkos on A100, and "for Python/Numba in all scenarios". — [arXiv 2303.06195](https://arxiv.org/pdf/2303.06195)
- In a related Frontier Gray-Scott stencil workflow, Julia showed a "nearly 50% performance difference" against native HIP on GPUs. — [ORNL: Julia as a unifying end-to-end workflow language on Frontier](https://www.ornl.gov/publications/julia-as-a-unifying-end-to-end-workflow-language-on-the-frontier-exascale-system/)
- Rust vs C++: "Rewrite it in Rust: A Computational Physics Case Study" (Oct 2024, Univ. Rochester, laser-plasma code) found "Rust can offer better performance than C++, with some test cases showing as much as a 5.6× performance increase". It is a single case study and the abstract gives no compiler or flag details. — [arXiv 2410.19146](https://arxiv.org/abs/2410.19146)
- "Is Rust C++-fast?" (Michigan State) found Rust's overall performance similar to C++, "with only minor disadvantage". — [arXiv 2209.09127](https://arxiv.org/pdf/2209.09127)

### Inferences
- **Decision: C++20 (not C++23) core.** Every kernel language here is C++-family: CUDA C++, MSL (C++-based), and host-side metal-cpp (C++17+). Choosing C++ for the host removes an FFI boundary and a second build system. C++20 rather than C++23 keeps nvcc, AppleClang and manylinux GCC toolchains on safe ground; this is my inference, since I did not verify per-compiler C++23 support.
- **Rust would add a language, not remove one.** Production CUDA kernels in Rust are not ready (NVIDIA's own words, Sep 2026), and Metal kernels would still be MSL. A Rust core therefore means Rust host + CUDA C++ + MSL + FFI. Rust's real benefits (safety, cargo, maturin) apply to host orchestration, which in a panel solver is small next to the kernels. Reconsider in 2027–2028 if cuda-oxide/cutile-rs mature, or if CubeCL publishes credible parity benchmarks.
- **Julia is disqualified by distribution, not speed.** Its kernel performance is credible (Godoy). But juliac `--trim` is experimental, bundles run 100+ MB, and embedding has open issues. That conflicts directly with "pip install in minutes" and lean MCP servers.
- **Warp and JAX are disqualified on Apple GPU.** Warp is CPU-only on macOS and JAX does not support Mac GPU, so neither can drive the M4 Max GPU. Taichi's maintenance status makes it a dependency risk. Numba lags native code on GPUs (Godoy).
- **Mojo is the one to watch, not adopt.** It has been open source since Aug 2026 and covers NVIDIA, AMD and Apple GPUs. But Apple-GPU support is new (Metal 3.2 / AIR), the Python-extension wheel workflow is underdocumented, and governance just changed (Qualcomm). The risk is too high for a library whose top non-speed goal is frictionless adoption.
- **Mixed precision is likely needed on M4.** FP64 SME throughput on M4 is low and the Metal GPU path is FP32 (see Gaps). A practical M4 design is FP32 operator evaluation/factorization with FP64 iterative refinement or FP64 accumulation where needed. This is an algorithmic inference that the numerics researcher should validate.
- **The rule of thumb behind "peak performance".** The ggml pattern (backend plugins, CPU ISA variants chosen at runtime, embedded metallib) is the most battle-tested open-source template for exactly this CPU+CUDA+Metal triad. Copy its architecture.

### Gaps
- I did not verify, in a fetched source during this session, that Metal Shading Language lacks FP64 (`double`) support on Apple GPUs. This is widely understood but should be confirmed, because it drives the precision design.
- I found no independent CubeCL vs CUDA C++ / MSL benchmark, and no head-to-head of Rust (cudarc + PTX) vs CUDA C++ kernels.
- I found no published Triton Metal backend status. Triton's Apple support was not verified.
- An arXiv preprint (2609.24628) reportedly gives a Rust/C++ geometric-mean runtime ratio of 0.37. I could not verify its content or peer-review status, so it is excluded.
- I did not research Linux CPU BLAS/LAPACK choices for wheels (OpenBLAS vs MKL vs AOCL vs ArmPL on Graviton) or cuSOLVER usage.
- I did not research C++ SIMD libraries (Google Highway, xsimd, `std::simd`) during this session.

---

## Q2. Python bindings: nanobind vs pybind11 vs PyO3 (overhead, size, abi3, zero-copy, free-threading)

### Takeaway
**nanobind** is the clear choice for a C++ core. Its binaries are ~3–5x smaller than pybind11's and compile up to ~4x faster. Call overhead is ~3x lower (~10x for class passing). It has first-class DLPack/ndarray zero-copy to NumPy/CuPy/PyTorch/JAX/MLX, has supported free-threaded CPython since v2.2.0, and from v3.0 (Aug 2026) has a stable-ABI "split mode" that cuts the wheel matrix. PyO3 is the equivalent only if the core is Rust.

### Cited Findings
- nanobind vs pybind11 benchmarks: compiles ~2.7–4.4x faster than pybind11, size-optimized binaries ~3–5x smaller, ~3x less overhead for simple calls and ~10x less for class passing. Measured on a Ryzen 9 7950X with clang 15, nanobind 1.2.0, median of 5 runs. — [nanobind benchmarks](https://nanobind.readthedocs.io/en/latest/benchmark.html)
- nanobind release history:
  - **v2.2.0 (2024-10-03):** "nanobind can now target free-threaded Python", explicit nvcc support tested in CI, `nb::device::cuda`, and `nb::ndarray` rework.
  - **v2.10.1 (2025-12-08):** `nb::array_api` and legacy DLPack import/export.
  - **v2.13.0 (2026-06-18):** returning arrays up to ~58% faster, consuming up to ~21% faster, can return arrays to Apple MLX, object construction 1.42–3.2x faster, dispatch 1.2–1.5x faster, free-threaded race fixes.
  - **v3.0.0 (2026-08-22, yanked → 3.0.1 on 2026-08-28):** "split mode", where the frontend targets the Python 3.10 stable ABI and ships as one wheel per platform; requires Python ≥3.10.
  - **v3.1.0:** 2026-09-28.
  - Source: [nanobind changelog](https://nanobind.readthedocs.io/en/latest/changelog.html)
- In nanobind 2.11 docs, "there currently is no stable ABI for free-threaded Python, hence the STABLE_ABI parameter will be ignored in free-threaded extensions builds". — [nanobind free_threaded.rst (Debian 2.11.0)](https://sources.debian.org/src/nanobind/2.11.0-3/docs/free_threaded.rst)
- PEP 803 ("abi3t", Stable ABI for free-threaded builds) targets CPython 3.15, and an SC member posted an approval in the round-two thread. The 3.15 stable ABI is not compatible with 3.14. Wheels may carry tags such as `abi3.abi3t`. Initial testing indicated PyO3, CFFI and Cython work with patched packaging tools. — [PEP 803](https://peps.python.org/803); [Discourse: PEP 803 round two](https://discuss.python.org/t/pep-803-round-two-abi3t-stable-abi-for-free-threaded-builds/106181); [CPython 3.15 abi3t migration HOWTO](https://docs.python.org/3.15/howto/abi3t-migration.html)
- PyO3 has supported free-threaded builds since 0.23, as opt-in via `gil_used = false`. From 0.28 the default assumes modules are thread-safe, with opt-out via `#[pymodule(gil_used = true)]`. `abi3`/`abi3-pyXY` features set the minimum Python version for multi-version wheels. — [PyO3 guide: free-threading (0.28)](https://docs.rs/crate/pyo3/0.28.0/source/guide/src/free-threading.md); [PyO3 0.28 features](https://docs.rs/crate/pyo3/0.28.0/source/guide/src/features.md)

### Inferences
- **Recommendation: nanobind ≥3.1, with `nb::ndarray`/DLPack as the only array-crossing mechanism.** Accept arrays from NumPy, CuPy, PyTorch, JAX and MLX without copying, and return device arrays (CUDA pointers, Metal-shared buffers) as DLPack-capable objects.
- **Build matrix per platform:** one stable-ABI wheel (cp310-abi3 or nanobind split mode), plus one `cp314t` free-threaded wheel until abi3t (3.15+) is usable. That is roughly two wheels per OS/arch instead of ~6.
- Binding overhead barely matters for a solver whose calls take milliseconds to seconds. nanobind's real wins here are binary size, compile time, ndarray quality, and alignment with MLX (nanobind 2.13 added MLX return support).
- pybind11 remains acceptable, but it is the worse choice on every measured axis.

### Gaps
- I did not fetch the pybind11 3.x release notes for its current free-threading/stable-ABI status, so no pybind11 version is dated here.
- I did not confirm whether nanobind 3.x added abi3t support. The changelog read did not mention `abi3t`.

---

## Q3. Wheels and distribution (scikit-build-core, cibuildwheel, macOS Metal wheels, manylinux CPU dispatch, CUDA wheels, PyPI limits, conda-forge, how major projects do it)

### Takeaway
Ship **one base package** (CPU everywhere, plus Metal on macOS arm64 with the metallib embedded) and **separate CUDA backend wheels per CUDA major** (`<pkg>-cuda12`, `<pkg>-cuda13`). Expose them as extras (`pip install pkg[cuda13]`), following MLX and JAX, and load the CUDA backend lazily so the base wheel never needs CUDA. Wheel variants (PEP 817/825) are the future: PyTorch 2.10 shipped them in Feb 2026, but PEP 817 is still Draft. Plan for them without depending on them.

### Cited Findings

**PyPI and standards**
- PyPI default limits are 100 MB per file and 10 GB per project; increases are by request. — [PyPI docs: storage limits](https://docs.pypi.org/project-management/storage-limits)
- PEP 817 "Wheel Variants: Beyond Platform Tags" is **Draft (Informational)**, created 2025-12-10, last post-history 2026-10-20. It defines variant providers (plugins), a `variant.json` metadata file inside the wheel, a filename label (e.g., `-cu130`), and an `nvidia` namespace with `cuda_version_lower_bound` and `sm_arch`. Its format component, PEP 825, "has been provisionally accepted". — [PEP 817](https://peps.python.org/pep-0817/); [PEP 825](https://peps.python.org/pep-0825/)
- PyTorch 2.10 published variants on 2026-02-05 (CUDA 12.6/12.8/13.0, ROCm, XPU, CPU). They install via a variant-enabled uv (`INSTALLER_DOWNLOAD_URL=https://wheelnext.astral.sh/v0.0.3`). Variant wheels are "functionally identical" to regular wheels and covered by PyTorch CI. — [PyTorch dev-discuss](https://dev-discuss.pytorch.org/t/wheel-variants-for-pytorch-release-2-10-published/3305); [Astral: wheel variants](https://astral.sh/blog/wheel-variants)
- NVIDIA's variant provider ranks first by detected CUDA user-mode driver version, then by GPU SM architecture, and falls back to a "null variant" when no CUDA is present. It frames the current `nvidia-<pkg>-cu{11-12}` package naming as the workaround that variants replace. — [NVIDIA blog (2025-08-13)](https://developer.nvidia.com/blog/streamline-cuda-accelerated-python-install-and-packaging-workflows-with-wheel-variants)
- scikit-build-core has an *experimental* preview of variant builds (`experimental = true`). — [scikit-build-core: Building wheel variants](https://scikit-build-core.readthedocs.io/en/stable/configuration/variants.html)

**cibuildwheel**
- 3.0 added the `enable` option and CPython 3.14 behind `cpython-prerelease`. 3.1 builds 3.14 wheels by default and says free-threading is "no longer experimental in 3.14", so you must skip `cp31?t-*` explicitly if unsupported. 3.4.1 (April 2026) deprecates the 3.13t / `cpython-freethreading` enable. — [cibuildwheel changelog](https://cibuildwheel.pypa.io/en/stable/changelog/); [cibuildwheel 3.1.0 on PyPI](https://pypi.org/project/cibuildwheel/3.1.0/)

**CUDA build-only in CI and the no-GPU import path**
- The official pybind example `pybind/cuda_example` uses scikit-build-core and cibuildwheel with CUDA-toolkit manylinux images (`quay.io/manylinux_cuda/manylinux_2_28_x86_64_cuda13_1`, also `cuda12_9`). It links cudart statically (`CUDA_RUNTIME_LIBRARY Static`), so the wheel has no `libcudart` dependency, "can be imported on machines without a GPU", and exposes `cuda_available()`. — [pybind/cuda_example](https://github.com/pybind/cuda_example)

**How comparable projects distribute**
- **CuPy:** a separate package per CUDA major (`cupy-cuda12x`, `cupy-cuda13x`). The `[ctk]` extra pulls NVIDIA's CUDA pip packages, so "only the driver is required". Library lookup order is cuda-pathfinder → `CUDA_PATH` → nvcc on PATH → `/usr/local/cuda`. Only one CuPy package may be installed at a time. conda-forge has `cupy`/`cupy-core`. — [CuPy install docs](https://docs.cupy.dev/en/stable/install.html)
- **JAX:** extras `jax[cuda12]` / `jax[cuda13]` (plugin packages `jax-cuda13-plugin`, `jax-cuda13-pjrt`), plus `-local` variants for system CUDA. "The JAX team strongly recommends installing CUDA and cuDNN using the pip wheels". Drivers: ≥525 for CUDA 12, ≥580 for CUDA 13. CUDA 13 needs SM 7.5+. Linux only. — [JAX installation](https://docs.jax.dev/en/latest/installation.html)
- **MLX:** `pip install mlx` on Apple silicon (macOS ≥14, Python ≥3.10). On Linux, `pip install mlx[cuda12]` / `mlx[cuda13]` (CUDA 13 needs driver ≥580), shipped as separate projects (`mlx-cuda-12`, `mlx-cuda-13`; manylinux glibc 2.35 x86-64/ARM64). There is also an `mlx-cpu` project. — [MLX install docs](https://ml-explore.github.io/mlx/build/html/install.html); [mlx-cuda-12 on PyPI](https://pypi.org/project/mlx-cuda-12/0.30.1/); [mlx-cpu on PyPI](https://pypi.org/project/mlx-cpu/)
- **MLX's Metal payload:** a separate `mlx-metal` wheel (v0.32.5, 2026-11-25), tagged per macOS version, 45.8 MB (macOS 14/15) to 80.3 MB (macOS 26/27), 252 MB per release in total. — [mlx-metal on PyPI](https://pypi.org/project/mlx-metal/)
- **Warp:** default PyPI wheels are CUDA 13. CUDA 12 builds are on GitHub Releases with a `+cu12` suffix. macOS is CPU-only. With no driver, "CUDA devices [are] unavailable, but the CPU can still be used". — [Warp installation](https://nvidia.github.io/warp/latest/user_guide/installation.html)
- **FAISS (community wheels):** `faiss-gpu-cu12` "dynamically link[s] to the CUDA Runtime and cuBLAS shared libraries" from NVIDIA pip packages, needs driver ≥R530, and is described by its author as unofficial. — [faiss-gpu-cu12 on PyPI](https://pypi.org/project/faiss-gpu-cu12); [faiss-wheels repo](https://github.com/kyamagu/faiss-wheels)
- **llama.cpp:** backend `.so` plugins loaded at runtime (`GGML_BACKEND_DL`) plus per-ISA CPU variant libraries. See Q1 for sources.
- **Domain peers:**
  - FMM3D is built with gfortran and make; `make python` builds the wrapper. `fmm3dpy` 1.0.0 shows limited prebuilt wheels (e.g., macOS universal2 cp310). — [FMM3D install docs](https://fmm3d.readthedocs.io/en/latest/install.html); [fmm3dpy on PyPI](https://pypi.org/project/fmm3dpy)
  - bempp-cl ships a pure-Python wheel and points to an external install page for dependencies. — [bempp-cl on PyPI](https://pypi.org/project/bempp-cl/)
  - kifmm-rs uses maturin/uv and is Unix-only. — [bempp/kifmm](https://github.com/bempp/kifmm)

### Inferences
- **Concrete distribution design** (package name placeholder `pfx`):
  1. **`pfx` (base wheel), built with scikit-build-core + cibuildwheel.**
     - Linux x86_64/aarch64 (manylinux_2_28): CPU backend compiled for several ISA levels (x86-64-v2/v3/v4 including AVX-512; aarch64 NEON/SVE for Graviton), picked at runtime ggml-style.
     - macOS arm64: CPU (NEON + Accelerate) plus Metal backend, with the `.metallib` embedded in the extension (`newLibraryWithData`) so there are no loose shader files.
     - Windows x64: CPU (optional).
     - Use a stable-ABI wheel plus a `cp314t` wheel per platform.
  2. **`pfx-cuda12` and `pfx-cuda13` (backend-only wheels).** Each contains `libpfx_cuda.so` (fatbin for sm_75…sm_120 plus PTX for forward-compat), linked statically to cudart. Depend on `nvidia-cublas-cu1X` / `nvidia-cusolver-cu1X` pip packages, or statically link if size allows. Users install `pip install pfx[cuda13]`, as with MLX/JAX. The base package `dlopen`s the plugin only if it is importable *and* a driver is present (cuda_example's `cuda_available()` pattern). Keep each wheel under the 100 MB per-file limit by trimming SM targets.
  3. **Later:** publish PEP 825 variant metadata once it is final and pip supports it. Keep the extras path working permanently.
  4. **conda-forge feedstock** for HPC/cluster users. It matters less for the "minutes" target, which `uvx`/pip covers.
- Do not copy CuPy's "one package per CUDA, mutually exclusive" model for the *base* package. MLX's extras model is friendlier because the base install always works.
- Do not ship the Metal payload as a separate wheel unless it exceeds ~50 MB. A panel solver's shader set should be tiny compared with MLX's.

### Gaps
- I did not research Open3D's or PyTorch's current nvidia-* dependency pinning in detail, or llama-cpp-python's wheel matrix.
- I found no source on whether Apple's `.metallib` built with a newer Xcode loads on older macOS. MLX's per-macOS-version tags (14/15 vs 26/27) suggest the target OS matters.
- There is no data here on cuBLAS/cuSOLVER pip package sizes or the size of a fatbin for a given set of SMs.

---

## Q4. C API / C++ API for embedding, CLI design, single static binary

### Takeaway
Put a small, versioned **C ABI** (opaque handles, plain-old-data structs, explicit error codes) over the C++20 core. Python (nanobind), Rust, Julia and other platforms' backends can all bind to it. Ship two CLIs. A Python console script is the zero-friction `uvx` path. A statically linked native binary (CPU + embedded Metal on macOS, with the CUDA plugin loaded if present) serves HPC/AWS batch use.

### Cited Findings
- ggml exposes backend registration/loading through a C API (`ggml_backend_load_all`, `ggml_backend_load`, `ggml_backend_unload`), which is how bindings in many languages consume llama.cpp. — [llama.cpp PR #10469 mirror](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/5931c1f233c616083d64e41a228249d58e039aa5); [DeepWiki](https://deepwiki.com/ggml-org/llama.cpp/4.2-cuda-backend)
- kifmm-rs exposes a C API through Rust's C ABI compatibility "plus full Python bindings for non-specialist users". This is a domain precedent for a C ABI as the hub. — [JOSS kifmm-rs](https://joss.theoj.org/papers/10.21105/joss.07124)
- Static cudart linking (`CUDA_RUNTIME_LIBRARY Static`) removes the `libcudart` runtime dependency. — [pybind/cuda_example](https://github.com/pybind/cuda_example)
- A self-contained native runtime is still costly for Julia: 117 MB bundles and an experimental trim. — [Discourse](https://discourse.julialang.org/t/self-contained-juliac-demonstration/134366/2)
- `uvx` "invokes a tool without installing it" in temporary isolated environments. It supports `uvx --from 'pkg[extra]==ver' cmd`, and `uv tool install` gives persistent installs. — [uv docs: tools](https://docs.astral.sh/uv/guides/tools/)

### Inferences
- **C ABI sketch:**
  - Lifecycle: `pfx_context_create(backend_hint, &ctx)`, `pfx_mesh_create_from_arrays(ctx, verts, nv, tris, nt, &mesh)`, `pfx_solve(ctx, mesh, &freestream, &opts, &result)`, `pfx_result_get_cp(result, out, n)`, `pfx_*_destroy`.
  - Errors and versioning: every function returns `pfx_status`, with `pfx_last_error_message(ctx)`; `pfx_version()` and `PFX_ABI_VERSION` define versioning.
  - Memory and threads: no C++ types, exceptions or STL containers cross the boundary. Caller-allocated or library-owned buffers come with explicit length. Thread-safety is documented per handle.
- The **C++ API** can be a header-only RAII wrapper over the C ABI, or the internal C++ API used directly by nanobind. Keep nanobind on the C++ layer (zero-copy ndarray) rather than double-wrapping through C.
- **CLI:**
  - Subcommands: `pfx solve mesh.stl --alpha 5 --mach 0 --out result.vtp`, `pfx info` (backends, devices, ISA picked), `pfx bench`, `pfx mcp` (starts the MCP server).
  - Output: machine-readable `--json` on every command, which agents need.
  - Two forms: a Python entry point (`[project.scripts]`) gives `uvx pfx solve ...`, and the same CLI is compiled natively for releases on GitHub/Homebrew.
- **Single static binary:**
  - macOS: Metal/Accelerate are system frameworks and always dynamically linked. That is fine because they are always present, so with an embedded metallib the binary is self-contained.
  - Linux: fully static (musl) is incompatible with `dlopen`'ing a CUDA plugin and the driver's `libcuda.so`. Build glibc-based "mostly static" binaries (static libstdc++ and cudart) and treat the CUDA plugin as optional. This is my inference and was not verified in a source.

### Gaps
- I found no authoritative 2025–2026 guide on C ABI design for scientific libraries (beyond ggml/kifmm practice).
- I did not research static-linking caveats for cuBLAS/cuSOLVER (license and size of `libcublas_static`).

---

## Q5. MCP server: exposing the solver to Claude Desktop/Code, ChatGPT desktop, Codex (late 2026)

### Takeaway
Write the server in **Python** with the official SDK v2 or FastMCP 4 (both support the 2026-07-28 stateless spec). Ship it as an optional extra of the same PyPI package with a console script, so every client launches it as `uvx --from 'pfx[mcp]' pfx-mcp` over **stdio**. Use **Streamable HTTP** for hosted deployments. Return structured JSON plus images (Cp/pressure plots) and file resources (VTP). Run solves longer than about 60 s as **background tasks** (`io.modelcontextprotocol/tasks` extension) or with explicit job handles, because Codex's default tool timeout is 60 s.

### Cited Findings

**Protocol**
- The MCP spec 2026-07-28 (latest) changed several things:
  - **Stateless protocol:** removes the `initialize` handshake and `Mcp-Session-Id` sessions; cross-call state uses "explicit, server-minted handles passed as ordinary tool arguments".
  - **Tasks:** moved into the extension `io.modelcontextprotocol/tasks` (polling via `tasks/get`, `tasks/update`, unsolicited task handles allowed).
  - **Server-initiated requests:** replaced by Multi Round-Trip Requests.
  - **Progress:** `notifications/progress` still flows on the request's response stream.
  - **Deprecations:** Roots, Sampling and Logging (log to stderr on stdio); HTTP+SSE transport (use Streamable HTTP).
  - **Schemas:** loosened to full JSON Schema 2020-12, and `structuredContent` may be any JSON value.
  - Source: [MCP changelog (2026-07-28)](https://modelcontextprotocol.io/specification/latest/changelog)
- Tasks were first introduced as experimental in spec 2025-11-25 (SEP-1686). SEP-2663 later called that a stopgap. — [SEP-1686](https://modelcontextprotocol.io/seps/1686); [SEP-2663](https://modelcontextprotocol.io/seps/2663); [AAIF blog: tasks extension](https://aaif.io/blog/handle-long-running-mcp-tool-calls-with-the-mcp-tasks-extension)

**Python SDK and FastMCP**
- The official MCP Python SDK 2.0.0 is stable and supports the 2026-07-28 revision. Protocol types moved to a standalone `mcp_types` package and fields are snake_case. — [mcp 2.0.0 on PyPI](https://pypi.org/project/mcp/2.0.0/); [SDK migration guide](https://py.sdk.modelcontextprotocol.io/migration/)
- FastMCP 4 targets "MCP's sessionless protocol" on SDK v2. "Modern clients get the sessionless protocol while handshake-era clients continue working unchanged".
  - Background tasks come via the optional `fastmcp-tasks` package and `@mcp.tool(task=True)`, which "accept the call and return a handle immediately". The default backend is in-memory; Redis/Valkey is recommended for durability.
  - FastMCP 3.x is a maintenance branch on SDK v1.
  - Source: [FastMCP v4 notes](https://gofastmcp.com/development/v4-notes.md); [FastMCP releases](https://github.com/PrefectHQ/fastmcp/releases)
- FastMCP tool features:
  - Media: return `Image`, `Audio` or `File` (→ `ImageContent` / `AudioContent` / embedded resource).
  - Structured output: dataclasses and Pydantic models produce `structuredContent` and `output_schema` automatically.
  - Progress: `await ctx.report_progress(progress=50, total=100)`.
  - Timeouts: `@mcp.tool(timeout=30.0)` exists, but sync threads cannot be interrupted. For long work the docs recommend `task=True`.
  - Source: [FastMCP tools docs](https://gofastmcp.com/servers/tools)

**Clients**
- **Claude Code:**
  - Add servers with `claude mcp add [opts] <name> -- <command> [args...]` (stdio) or `claude mcp add --transport http <name> <url>`.
  - Scopes: local, project (`.mcp.json`, checked in) and user.
  - Plugins can bundle MCP servers (`${CLAUDE_PLUGIN_ROOT}`).
  - Timeouts: `MCP_TOOL_TIMEOUT` defaults to ~28 h. The idle timeout defaults to 30 min for stdio and 5 min for HTTP.
  - Source: [Claude Code MCP docs](https://code.claude.com/docs/en/mcp)
- **Claude Desktop (MCPB):**
  - An MCP Bundle (`.mcpb`) is a zip with `manifest.json` that runs a local stdio server. Node.js is "strongly recommended" because Desktop bundles it.
  - "Desktop extension listings in the directory are deprecated, and the directory no longer accepts MCPB submissions"; local servers should be distributed inside a plugin instead.
  - Source: [Claude docs: Build a desktop extension with MCPB](https://claude.com/docs/connectors/building/mcpb)
  - Real Python servers ship thin MCPB manifests that launch `uvx <pkg>` from PyPI. The most common failure is uvx not being on PATH. — [Zscaler MCP server: Claude Desktop extension guide](https://zscaler-mcp-server.readthedocs.io/en/latest/guides/claude-desktop-extension.html); [mcp2mcpb](https://pypi.org/project/mcp2mcpb/)
- **Codex CLI / IDE / ChatGPT desktop:**
  - Config goes in `~/.codex/config.toml` (or project `.codex/config.toml`) under `[mcp_servers.<name>]`, with `command`/`args`/`env` for stdio or `url` for Streamable HTTP. `codex mcp add <name> -- <cmd>` also works.
  - Defaults: **`startup_timeout_sec = 10`, `tool_timeout_sec = 60`**.
  - The ChatGPT desktop app, Codex CLI and IDE extension "share the same MCP configuration". ChatGPT web does not read local config and uses plugins instead.
  - Source: [OpenAI/ChatGPT docs: MCP (Codex)](https://learn.chatgpt.com/docs/extend/mcp?surface=cli)
- `uvx --from 'pkg[extra]' cmd` runs a tool with extras in an isolated environment without installing it. — [uv docs](https://docs.astral.sh/uv/guides/tools/)

### Inferences
- **Packaging:**
  - Add `[project.optional-dependencies] mcp = ["fastmcp>=4,<5"]` (or `mcp>=2`) and `[project.scripts] pfx-mcp = "pfx.mcp:main"`.
  - One-line installs:
    - Claude Code: `claude mcp add pfx -- uvx --from 'pfx[mcp]' pfx-mcp`.
    - Codex/ChatGPT desktop: `codex mcp add pfx -- uvx --from 'pfx[mcp]' pfx-mcp`.
    - Claude Desktop: a tiny `.mcpb` whose manifest runs the same `uvx` command, also shipped inside a Claude Code/Desktop plugin for directory distribution.
  - For CUDA hosts: `uvx --from 'pfx[mcp,cuda13]' pfx-mcp`.
- **Tool surface (keep it small and deterministic):**
  - `load_mesh(path|url) -> mesh_id`
  - `mesh_info(mesh_id)`
  - `solve(mesh_id, alpha, beta, mach, reference_area, backend="auto") -> {CL, CD_i, CM, run_id, ...}`, structured, with `task=True`
  - `get_surface_field(run_id, field="cp") -> Image + VTP file resource`
  - `export(run_id, format="vtp|gltf|csv")`
  - `list_backends()`
  - Use server-minted handles (mesh_id/run_id), which is exactly the 2026-07-28 stateless model.
- **Long solves:** under the 60 s Codex default, either finish inside it (most panel solves on GPU will) or return a task/job handle. Do not rely on progress notifications to extend timeouts across clients.
- **Logging:** log to stderr only on stdio, since the Logging feature is deprecated.
- **Hosted platforms:** run the same server over Streamable HTTP behind a load balancer. Statelessness makes horizontal scaling trivial. Persist meshes and results in object storage keyed by handle, and use FastMCP's Redis-backed tasks for durability.
- **Why Python, not a native MCP server:** every target client can launch `uvx`. Python MCP SDKs are first-class. The heavy lifting stays in the native core. A Node MCPB would add a second runtime for little gain.

### Gaps
- I did not verify how each client currently renders `ImageContent` or embedded file resources: Claude Desktop vs ChatGPT desktop vs Codex CLI.
- I did not verify which clients implement the `io.modelcontextprotocol/tasks` extension as of Dec 2026. If a client lacks it, the server must fall back to polling-style tools (`get_run_status(run_id)`).
- `MAX_MCP_OUTPUT_TOKENS` (Claude Code output cap) default was not captured. Large fields should be returned as files/resources, not inline JSON.
- ChatGPT web/"developer mode" connector requirements (remote HTTPS plus OAuth) were not researched in depth.

---

## Q6. Mesh I/O: STL/OBJ/PLY input; VTK (.vtp/.vtu) and glTF output

### Takeaway
Keep mesh I/O **inside the C++ core with minimal, dependency-free code**. Write STL ascii/binary and OBJ (triangles/quads) readers yourself (a few hundred lines), vendor **happly** or **tinyply** for PLY, and write VTK XML `.vtp` with a small hand-written writer. In Python, offer optional interop (trimesh/meshio/PyVista) as soft dependencies only, because meshio's maintenance signals are weak.

### Cited Findings
- **happly:** header-only C++ PLY reader/writer, MIT, ASCII and binary "with same API". Writing inf/nan in ASCII mode is unsupported. Available via Bazel registry and ConanCenter. — [nmwsharp/happly (docsearch mirror)](https://docsearch.algolia.com/mcp/docs/repo/nmwsharp/happly); [Bazel registry: happly](https://registry.bazel.build/modules/happly/); [ConanCenter: happly](https://conan.io/center/recipes/happly)
- **tinyply:** single-header, zero-dependency (STL only), public-domain PLY implementation. **miniply** is a fast *read-only* PLY parser (one header plus one .cpp). — [tinyply](https://awesome.ecosyste.ms/projects/github.com%2Fddiakopoulos%2Ftinyply); [miniply](https://github.com/ssh4net/miniply)
- **meshio:** Snyk rated its maintenance "Inactive". The latest PyPI version seen was 5.3.5 (released 2024-01-31), though that may be a stale mirror. Debian still packages it but flagged autoremoval over an h5py dependency issue. — [Snyk advisor: meshio](https://snyk.io/advisor/python/meshio); [CERN PyPI mirror: meshio](https://simple-repository.app.cern.ch/project/meshio); [Debian tracker](https://tracker.debian.org/pkg/python-meshio)

### Inferences
- **STL:**
  - Binary STL is trivial: an 80-byte header, a uint32 count, then 50-byte records.
  - ASCII STL is a short tokenizer.
  - Detect ASCII vs binary by checking that file size equals 84 + 50·n, not by looking for the "solid" prefix, since many binary files start with "solid".
  - Panel methods need a watertight, consistently oriented mesh. STL is a triangle soup, so the reader must weld vertices (hash on quantized coordinates) and check orientation and manifoldness. That matters more than parser choice.
- **OBJ:** support `v`/`f` with negative indices, and triangulate or keep quads. Quads are often used in panel codes. Ignore materials.
- **Output:** VTK XML PolyData (`.vtp`) with cell data (Cp, σ, μ, velocity) is enough for ParaView. Write it as raw or base64 binary appended data (no zlib dependency), or offer optional compression.
- **glTF 2.0:** a minimal `.glb` writer (JSON chunk plus binary buffer) with per-vertex colors mapped from Cp is enough for web viewers. That avoids a full glTF library.
- **Python layer:** accept any object exposing vertices/faces arrays (trimesh, PyVista, meshio) via duck typing or DLPack, without hard-depending on them.

### Gaps
- I did not fetch primary sources for the tinyobjloader, trimesh, VTK XML format or glTF 2.0 specs in this session. Those claims above are inference or common knowledge and should be cited by another pass.
- I did not research reading CAD (STEP/IGES) or Plot3D/PLOT3D-style structured panel inputs common in aero (e.g., VSPAERO/OpenVSP formats).

---

## Q7. Engineering practice: repo layout, CMake presets, testing, CI (CUDA without GPU; Metal on macOS), benchmarking, license, versioning

### Takeaway
Use a monorepo:
- **Build and test:** CMake (presets per backend) and scikit-build-core, C++ unit tests with doctest or Catch2, Python tests with pytest.
- **CI:** cibuildwheel on GitHub Actions. CUDA is build-only in CUDA-toolkit manylinux containers. Metal compiles and runs on macOS arm64 runners, with GPU *execution* tests treated as best-effort or run on self-hosted M-series and GPU runners.
- **License:** **Apache-2.0**, for its express patent grant.

### Cited Findings
- CUDA build without a GPU is possible because nvcc runs inside CUDA-toolkit manylinux containers in CI, and the resulting wheel imports on GPU-less machines. — [pybind/cuda_example](https://github.com/pybind/cuda_example)
- Metal on GitHub macOS runners: GitHub stated in 2023 that "The M1 macOS runner comes with GPU hardware acceleration enabled by default" (larger runners). A PyTorch issue reports `macos-14.xlarge` claiming MPS is available when it is not, so CI then fails. Arm64 macOS runners reportedly do not support nested virtualization. — [GitHub blog: M1 larger runner](https://github.blog/news-insights/product-news/introducing-the-new-apple-silicon-powered-m1-macos-larger-runner-for-github-actions/); [pytorch/pytorch#125197](https://www.github.com/pytorch/pytorch/issues/125197); [actions/runner-images#9254](https://github.com/actions/runner-images/issues/9254)
- **License:**
  - Apache-2.0 includes an express patent license from contributors that terminates if the recipient files patent litigation over the work. MIT is silent on patents, so permission is only implied. — [FOSSA: Apache 2.0](https://fossa.com/blog/open-source-licenses-101-apache-license-2-0/); [Snyk: Apache license](https://snyk.io/articles/apache-license/)
  - The CNCF recommends ASLv2 for its projects. — [CNCF blog (2017)](https://cncf.io/blog/2017/02/01/cncf-recommends-aslv2)
  - The Rust ecosystem convention is "MIT OR Apache-2.0" dual licensing. — [Rust internals: rationale of dual licensing](https://internals.rust-lang.org/t/rationale-of-apache-dual-licensing/8952)
  - Comparable projects: Warp and Mojo are Apache-2.0. — [Warp](https://github.com/Nvidia/warp); [Modular blog](https://www.modular.com/blog)
- The scikit-build-core paper (SciPy Proceedings) describes it as a modern build backend for CPython C/C++/Fortran/Cython extensions. — [SciPy Proceedings: scikit-build-core](https://proceedings.scipy.org/articles/FMKR8387)

### Inferences
- **Repository layout:**
```
pfx/
  CMakeLists.txt, CMakePresets.json        # presets: cpu-release, cpu-native-dev, cuda, metal, asan, bench
  include/pfx/pfx.h                        # stable C ABI
  include/pfx/pfx.hpp                      # C++ RAII wrapper
  src/core/                                # mesh, geometry, influence-coefficient assembly API, solver driver
  src/backends/cpu/                        # SIMD kernels, built per ISA variant, runtime-selected
  src/backends/cuda/                       # .cu kernels -> libpfx_cuda (dlopen plugin)
  src/backends/metal/                      # .metal kernels -> embedded metallib, metal-cpp host
  src/io/                                  # stl.cpp, obj.cpp, ply (vendored happly/tinyply), vtp_writer.cpp, glb_writer.cpp
  apps/pfx_cli/                            # native CLI
  python/pfx/                              # nanobind module, CLI entry point, mcp/ server
  tests/cpp/ (doctest|Catch2), tests/python/ (pytest), tests/data/ (sphere, ellipsoid, wing meshes w/ analytic refs)
  bench/ (Google Benchmark or nanobench) + python/asv
  .github/workflows/ (wheels.yml via cibuildwheel; cpp.yml; cuda-build.yml; macos-metal.yml)
  LICENSE (Apache-2.0), CITATION.cff
```
- **Testing:**
  - Use analytic potential-flow references: sphere Cp = 1 − (9/4)sin²θ, ellipsoids, and thin-wing/lifting-line limits. These are the gold standard regression tests, and every backend must match the CPU reference within a tolerance, which also covers FP32-vs-FP64 checks.
  - doctest compiles fastest. Catch2 has richer matchers and benchmarking. Either is fine. This is not verified with sources this session.
- **CI matrix:**
  - Linux x86_64 and aarch64: CPU build and tests.
  - CUDA: build-only in `manylinux_cuda` images for cuda12_9 and cuda13_x.
  - macOS arm64: build plus CPU tests, and Metal tests marked "may skip if no device".
  - Nightly or weekly on self-hosted or cloud GPU runners: AWS g5/g6 for CUDA, a Mac mini/Studio for Metal.
- **Versioning:** SemVer, with the C ABI version tracked separately (`PFX_ABI_VERSION`). Conventional Commits with an automated changelog (release-please or similar). Publish to PyPI via trusted publishing.
- **License: Apache-2.0** rather than MIT or BSD-3. The patent grant and its retaliation clause matter for a numerical method with industrial aerospace users. It matches the ecosystem (Warp, Mojo, LLVM-adjacent tooling) and stays permissive for commercial use. Add a CITATION.cff and a Zenodo DOI for academic credit.

### Gaps
- I did not fetch primary sources for Catch2/doctest/GoogleTest, Google Benchmark/nanobench, Conventional Commits, SemVer, CMake presets, or GitHub trusted publishing in this session. The recommendations above are inference.
- The current state of GPU access on GitHub-hosted macOS (M1/M2 standard vs larger) runners is unverified for late 2026. The sources conflict (GitHub's 2023 claim vs the 2024 PyTorch issue).
- I found no info on AWS GPU instance FP64 throughput (e.g., A10G/L4 vs A100/H100). It matters because panel methods are traditionally FP64 and the consumer-class GPUs common on AWS have weak FP64. This should be covered by the hardware/numerics researcher.
