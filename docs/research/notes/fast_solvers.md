# Fast solvers for dense Laplace-kernel BEM (3D potential-flow panel methods) on GPUs and CPUs

Scope: solution strategies for the Morino/Dirichlet doublet system `(1/2 I + D) mu = -S sigma` (second kind, typically 10–30 GMRES iterations, several right-hand sides), N from ~1e3 to 1e6+ panels. Targets: NVIDIA H100/H200/B200 (strong FP64), A10G/L4/L40S (weak FP64), x86/Graviton CPUs, Apple M4 Max.
Notes compiled 2026-12-08. Hardware dates are given next to each number because many published benchmarks use older GPUs (8800 GTX 2006, K20 2012, P100 2016, Titan V 2017, V100 2017). Labels used below: **[measured]** = number taken from a source; **[estimate]** = my arithmetic from specs or scaling, not measured.

---

## Q1. Dense approaches: stored LU, mixed-precision LU + iterative refinement (IR), FP64 emulation, stored-matrix GMRES, matrix-free on-the-fly evaluation

### Takeaway
Dense methods are simple and robust, but memory limits them to N ≲ 3–5e4 in FP64 on a single 80–192 GB GPU (8N² bytes per matrix). Within that range a GPU LU is fast, and mixed-precision LU-IR (cuSOLVER `IRSXgesv`, documented speedups of up to 2× with an FP32 factor and 3–5× with FP16/TF32) makes it faster still. On Blackwell, FP64 emulation through INT8 tensor cores (Ozaki) is now exposed in cuBLAS/cuSOLVER math modes. On weak-FP64 GPUs (L40S/RTX-class) the emulation gives large speedups, but on B200 only above about 4096². A matrix-free, on-the-fly N-body-style evaluation has no memory cost. It is the natural dense option for 1e4 ≲ N ≲ 5e4 on GPUs. Its throughput runs from about 1e10 interactions/s (2006 GPU) to a reported, unverified 7e11/s (2023 consumer GPU) for point kernels. Analytic panel influence coefficients are several times more expensive than point kernels.

### Cited Findings
**Stored dense LU / cuSOLVER mixed-precision IR**
- cuSOLVER `cusolverDn<t1><t2>gesv` precision pairs: an FP64 main precision with `DD`, `DS` (FP32 factor), `DH` (FP16), `DB` (BF16), `DX` (TF32), and an FP32 main precision with `SS/SH/SB/SX`. Complex equivalents also exist. `IRSXgesv` sets the lowest precision through a params struct. [documentation] — [NVIDIA cuSOLVER docs](https://docs.nvidia.com/cuda/cusolver/index.html)
- Documented speedups: TF32 "provides up to 4X and 5X speedup for real and complex systems". An FP64 main with an FP32 lowest precision gives "at most 2X for large problem sizes". FP16 lowest gives about 3×–4×. The GEMM-rate ratio sets the upper bound. — [NVIDIA cuSOLVER docs](https://docs.nvidia.com/cuda/cusolver/index.html)
- IR in cuSOLVER falls back to a main-precision factorization and solve if it fails to converge (fallback is on by default). ITERMAX defaults to 50. The refinement modes are classical IR, GMRES-IR, and nested variants, and the docs say "Most of our experimentation shows that CUSOLVER_IRS_REFINE_GMRES is the best option." GMRES-based refinement in `IRSXgesv` is limited to `nrhs = 1`. The solvers need compute capability ≥ 7.5, and BF16/TF32 need ≥ 8.0. — [NVIDIA cuSOLVER docs](https://docs.nvidia.com/cuda/cusolver/index.html)
- Haidar, Tomov, Dongarra & Higham (SC18), V100 (2017 hardware): FP16-tensor-core LU with FP64 refinement gives "up to 4X speedup" and about 5× better energy use. A survey reports that the worst case (indefinite matrices with κ ≈ 1e5) still achieved about 3×. — [ICL/UTK SC18 paper](https://hpcg.icl.utk.edu/files/publications/2018/icl-utk-1197-2018.pdf); [ORNL record](https://impact.ornl.gov/en/publications/harnessing-gpu-tensor-cores-for-fast-fp16-arithmetic-to-speed-up-/); [Mixed-precision survey arXiv 2412.19322](https://arxiv.org/pdf/2412.19322)
- The 2020 Proc. Roy. Soc. A paper (Haidar, Bayraktar, Tomov, Dongarra, Higham) says the refinement works "if the condition number of A is not too large". It cites a V100 FP16-TC peak of 120 TFLOP/s against 7.5 TFLOP/s FP64. — [PMC7735315](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7735315/)
- A MAGMA forum thread from the V100 era says cuSOLVER's `dhgesv/Xgesv` uses essentially the same method as MAGMA's mixed-precision solver, and that MAGMA can be a few percent faster because it uses the CPU. — [MAGMA forum](https://icl.utk.edu/magma/forum/viewtopic.php%3Ft=4073.html)
- On H200 (2026 paper), cuSOLVER FP64 Cholesky reaches about 65% of the FP64 tensor-core peak, and mixed-precision variants exceed 5× the cuSOLVER FP64 rate. This is Cholesky, not LU. — [arXiv 2601.08082](https://arxiv.org/pdf/2601.08082)

**FP64 emulation (Ozaki scheme) on tensor cores**
- NVIDIA blog (Oct 24, 2025), CUDA 13.0 Update 2: cuBLAS emulates FP64 on INT8 tensor cores (Ozaki with automatic dynamic precision, ADP) and FP32 via BF16x9. GEMM speedups over native FP64 reach 2.3× on GB200 NVL72 and 13× on RTX PRO 6000 Blackwell Server Edition. ADP picks parameters for accuracy "equal to or better than native FP64", and small problems fall back to native FP64. The post does not mention LU/cuSOLVER. — [NVIDIA blog](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/)
- A later NVIDIA post (from the search excerpt): DGEMM with Ozaki-II runs 3.9× faster than native FP64 on GB200, 5.5× on Vera Rubin NVL72, and 2× faster than Ozaki-I on GB200. — [NVIDIA blog: Faster scientific simulations with new FP64 algorithms in cuBLAS](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/)
- cuSOLVER now has math modes `CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH`, `CUSOLVER_FP32_EMULATED_BF16X9_MATH` and `CUSOLVER_FP32_FP64_EMULATED_MATH`, set with `cusolverDnSetMathMode()`. These are handle-wide, so they cover `cusolverDnXgetrf`. The documentation example runs `Xgetrf` under BF16x9 emulation. — [NVIDIA cuSOLVER docs](https://docs.nvidia.com/cuda/cusolver/index.html)
- Independent measurement (arXiv 2611.13332, "FP64 Performance and the Limits of Ozaki Emulation"): INT8 Ozaki-II beats native GEMM only for matrices of 4096×4096 and larger on AMD MI355X and NVIDIA B200. B200 is quoted at about 4.5 POPS INT8/FP8 against 40 TFLOPS FP64 GEMM. — [arXiv 2611.13332](https://arxiv.org/pdf/2611.13332)
- Ozaki-on-INT8 lineage: Ootomo et al. released ozIMMU. Uchino, Ozaki & Imamura accelerated it (arXiv 2409.13313), then extended it to DGEMM/SGEMM emulation (arXiv 2508.03984). Ozaki Scheme II uses the Chinese Remainder Theorem (arXiv 2504.08009). — [arXiv 2409.13313](https://arxiv.org/html/2409.13313v1); [arXiv 2508.03984](https://arxiv.org/html/2508.03984); [arXiv 2504.08009](https://arxiv.org/html/2504.08009v1)
- A RIKEN FugakuNEXT seminar deck (Dec 2025) reports, per the search excerpt, a 7× Cholesky speedup over native FP64 on L40S with emulation. — [FugakuNEXT slides](https://www.r-ccs.riken.jp/assets/uploads/sites/2/2025/12/FugakuNEXT_4th_ApplicationSeminar.pdf)
- Carson & Ma (Nov 2026) study adaptive Ozaki splitting applied to block LU. The abstract gives no speedup numbers. — [arXiv 2611.03158](https://arxiv.org/abs/2611.03158)

**GPU FP64 capability (spec-sheet numbers; sources conflict)**
- B200 is listed at about 37 TFLOPS FP64 / FP64-TC in vendor comparison tables, and arXiv 2611.13332 uses 40 TFLOPS. H200 is listed at 34 TFLOPS FP64 and 67 TFLOPS FP64-TC in one table, and 30/60 in another (the gap is likely SXM vs NVL). A10G is about 0.985 TFLOPS FP64 (1:32 of FP32). Supermicro's L40S datasheet lists FP64 as N/A. — [Exxact comparison](https://www.exxactcorp.com/blog/hpc/comparing-nvidia-tensor-core-gpus); [fpsbench A10G vs H200 NVL](https://fpsbench.com/compare/gpu/nvidia-a10g-vs-nvidia-h200-nvl); [Supermicro L40S datasheet](https://www.supermicro.com/datasheet/datasheet_NVIDIA_L40S_Systems.pdf); [arXiv 2611.13332](https://arxiv.org/pdf/2611.13332)
- NVIDIA's H100 page lists 67 TFLOPS FP32 for H100 and 60 for A100 (the A100 figure appears to be TF32 marketing, not CUDA-core FP32). — [NVIDIA H100 page](https://www.nvidia.com/en-us/data-center/h100.html)

**Matrix-free on-the-fly ("N-body style") evaluation: throughput**
- GPU Gems 3, ch. 31 (Nyland, Harris, Prins; GeForce 8800 GTX, 2006): more than 10 billion pairwise interactions/s at N = 16,384. At 20 flops per interaction that is >200 GFLOPS sustained, "close to the theoretical peak". — [GPU Gems 3 ch. 31](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda)
- The CUDA `nbody` sample on an RTX 4070 (2023) reportedly reached about 742 billion interactions/s with 2,048,000 bodies, or about 14.8 TFLOP/s at 20 flops per interaction. The poster flags that the flop count is not uniform because rsqrt runs on SFUs. [unverified forum post] — [NVIDIA forum](https://forums.developer.nvidia.com/t/about-cuda-nbody-sample-performance-comparison/261469)
- Mac mini M1 (2020) on Metal: about 37.5 billion body-body interactions/s, including Euler integration. [unverified GitHub README] — [AppleNumericalComputing 06_nbody](https://github.com/ShoYamanishi/AppleNumericalComputing/blob/main/06_nbody)
- CPU direct Laplace sums (Green Kernels library, from Kailasa et al.), multithreaded, N = 100,000 sources and targets: FP32 takes 820 ms on an Apple M1 Pro and 148 ms on an AMD 3790X (32-core Threadripper). FP64 takes 2.2 s and 308 ms. That is about 1.2e10 and 6.8e10 interactions/s in FP32 [derived]. — [Kailasa, Betcke, El Kazdadi arXiv 2408.07436, Table 1](https://arxiv.org/pdf/2408.07436)
- Gumerov et al. (Tesla K20, 2012 hardware): brute-force MVP on the GPU levels off at about 87× (FP32) and 33× (FP64) over a single-core CPU reference. FP32 was 2.6× faster than FP64. — [Gumerov et al., GPU FMM-BEM bubble dynamics, arXiv 1905.01341, Table 2](https://arxiv.org/pdf/1905.01341)
- Early GPU direct summation reached 25× over an optimized CPU implementation and 250× over portable C. — [Vaughn, Wilson, Krasny arXiv 2003.01836](https://arxiv.org/pdf/2003.01836)

### Inferences
- **[estimate] Memory of a stored dense matrix** is 8N² B in FP64 and 4N² B in FP32. Examples: N = 1e4 → 0.8 / 0.4 GB; 3e4 → 7.2 / 3.6 GB; 5e4 → 20 / 10 GB; 1e5 → 80 / 40 GB; 1e6 → 8 TB. Morino needs D (and S if the RHS is assembled as a matrix), so the footprint can double unless `S sigma` is computed matrix-free (it is needed only once per RHS). On an 80 GB H100, the largest FP64 LU is about N ≈ 9.5e4 with nothing else resident, and about 6–7e4 is practical. H200 (141 GB) reaches about 1.3e5, B200 (~180–192 GB) about 1.5e5, and M4 Max (64 GB unified) about 8e4 in FP64 or 1.1e5 in FP32 (minus OS and workspace).
- **[estimate] LU flop count** is (2/3)N³. N = 1e4 → 0.67 TFLOP; 3e4 → 18 TFLOP; 5e4 → 83 TFLOP; 1e5 → 667 TFLOP. Assuming about 40–50 TFLOP/s sustained FP64 getrf on H100/H200/B200 (65% of FP64-TC peak, per the H200 Cholesky data), that is ≈ 15–20 ms at 1e4, ≈ 0.4 s at 3e4, ≈ 2 s at 5e4 and ≈ 15 s at 1e5. FP32/TF32 IR may cut this 2–4× per the cuSOLVER docs. These are estimates, not measured getrf numbers.
- **[estimate] Stored-matrix GMRES is bandwidth-bound.** One FP64 GEMV reads 8N² B. N = 5e4 → 20 GB → ≈ 6 ms at ~3.35 TB/s (H100 HBM3, spec, not from these sources), so 30 iterations take ≈ 0.2 s. That is less than one LU, but the O(N²) panel-influence assembly dominates both. With k RHS, a block/GEMM product reads the matrix once for k vectors, so the per-RHS matvec cost falls about k-fold until it becomes compute-bound.
- **[estimate] On-the-fly matrix-free cost** is N² kernel evaluations per matvec. At 1e5 panels that is 1e10 per matvec. At ~3–7e11 point interactions/s on a modern GPU in FP32 (extrapolated from the RTX 4070 figure), one matvec takes 15–35 ms and 30 matvecs about 0.5–1 s. Exact analytic quadrilateral doublet/source influences (Hess–Smith/Newman-type formulas with atan/log) likely cost several times a point kernel. A hybrid is natural: analytic near field plus point-kernel (or multipole) far field (see Q3). At N = 1e6, 1e12 interactions per matvec gives ≈ 2–3 s per matvec on a high-end GPU, or ≈ 1 min for 30 iterations. That is still viable on one big GPU, but it loses to FMM by 1–2 orders of magnitude (see Q8).
- On weak-FP64 GPUs (A10G about 1 TFLOPS, L40S/L4 negligible), native FP64 LU is not viable. Practical options are FP32/TF32 LU with FP64 refinement (residual computed in FP64 or emulated), or an FP32 solve if FP32 accuracy is acceptable (see Q6). Ozaki emulation becomes attractive there, as the 13× RTX PRO 6000 and 7× L40S Cholesky figures suggest.
- On B200 (native ~37–40 TFLOPS FP64), Ozaki emulation gains are modest and apply only at ≥ 4096² GEMM sizes. That fits the trailing updates of LU for N ≳ 1e4, but not the panel factorizations.

### Gaps
- I found no published measured cuSOLVER/MAGMA `dgetrf` TFLOP/s on H100, H200 or B200. The estimates above rest on the H200 Cholesky 65%-of-peak figure.
- I found no published LU speedup numbers using cuSOLVER's FP64 emulated fixed-point math mode, only GEMM speedups.
- I found no measured throughput for analytic panel influence-coefficient kernels (flops per panel pair) on GPUs.
- I found no verified A100/H100/B200 all-pairs N-body interactions/s figure from a primary source.

---

## Q2. Fast summation: FMM, treecodes, H/H² matrices, pFFT. Cost, accuracy, GPU support, maturity, setup

### Takeaway
At N = 1e6 a well-optimized multicore CPU kernel-independent FMM evaluates a Laplace matvec in about 0.13–0.4 s at 1e-3 to 1e-8 accuracy (kifmm-rs on a 32-core AMD, 2024). Setup costs about 1–2 s, which is significant when only 10–30 matvecs are needed. GPU treecodes and FMMs are about 30–100× faster than a few CPU cores, but published single-GPU numbers are mostly from the P100/Titan V era. H² matrices on GPU (H2Opus) give the fastest per-matvec time, below 29 ms at 1e6 on a P100. They are memory-bound at about 78% of peak bandwidth, but construction cost is high and accuracy in 3D was only ~1e-3 in that benchmark. For BEM, quadrature-heavy setup dominates H-matrix runtimes on CPU.

### Cited Findings
**kifmm-rs (Rust kernel-independent FMM; Kailasa, Betcke, El Kazdadi; 2024–2025)**
- Benchmark: 1e6 and 8e6 uniformly random points in a unit box, sources equal to targets, Laplace kernel. Mean end-to-end evaluation time at N = 1e6 on an AMD 3790X (32-core), best of BLAS/FFT M2L: FP32 with ε ~ 1e-3 takes 121–126 ms; FP32 with ε ~ 1e-4 takes 130 ms; FP64 with ε ~ 1e-6 takes 299 ms; FP64 with ε ~ 1e-8 takes 433 ms; FP64 with ε ~ 1e-10 takes 816 ms. P2P alone is 110 ms in FP32 and about 221 ms in FP64. — [arXiv 2408.07436, Table 3](https://arxiv.org/pdf/2408.07436)
- Same benchmark at N = 1e6 on an Apple M1 Pro (2021, 8P+2E): FP32 with ε ~ 1e-3 takes 152 ms (FFT-M2L); FP32 with ε ~ 1e-4 takes 203 ms (BLAS-M2L, 10 vectors, per vector); FP64 with ε ~ 1e-6 takes 686 ms (BLAS, 5 vectors); 1e-8 takes 1286 ms; 1e-10 takes 1502 ms. At N = 8e6 on the M1 Pro, FP32 with ε ~ 1e-3 takes 1235 ms, and FP64 takes 10.2 s (1e-6) and 13.1 s (1e-10). — [arXiv 2408.07436, Table 2](https://arxiv.org/pdf/2408.07436)
- Setup (tree, buffers, maps, M2L precomputation) at N = 1e6 with FFT-M2L: about 1.14–1.15 s on AMD (FP32), 1.36–3.45 s on AMD (FP64, ε 1e-6 to 1e-10), about 1.2 s on M1 Pro (FP32) and 1.45–2.4 s on M1 Pro (FP64). BLAS-M2L setup on the M1 Pro in FP64 grows to 6.7 s at ε ~ 1e-8 because of SVD compression. Tree construction alone takes about 0.36–0.56 s at 1e6. — [arXiv 2408.07436, Tables 6–7](https://arxiv.org/pdf/2408.07436)
- The authors find FFT-M2L best at low accuracy and BLAS-M2L best at high accuracy for static point distributions, where its higher setup cost is amortized. FFT-M2L saturates bandwidth once the M2L data exceed L2. On the M1 Pro, Apple Accelerate's use of the matrix coprocessor "significantly reduce[s] setup times" relative to OpenBLAS. Highly non-uniform distributions cost about 47% (FFT) or about 8% (BLAS) more than uniform ones. — [arXiv 2408.07436](https://arxiv.org/pdf/2408.07436)
- kifmm-rs (crate `kifmm`, v2.x) supports shared- and distributed-memory (MPI) 3D FMM with Laplace and Helmholtz kernels, a C API and Python bindings. It is a core library of the Bempp BEM project. The JOSS paper lists no GPU backend. — [JOSS 07124](https://www.theoj.org/joss-papers/joss.07124/10.21105.joss.07124.pdf); [lib.rs kifmm](https://lib.rs/crates/kifmm)

**exafmm-t (Wang, Yokota, Barba; JOSS 2021)**
- Laplace, 1 million random particles on a 14-core Intel i9-7940X: 0.95 s for 7 digits and 1.48 s for 10 digits of accuracy in the potential. It has C++ and Python (pybind11) interfaces, about 6,000 lines of core code, depends on BLAS/LAPACK/FFTW3, uses PVFMM-style M2L optimizations, and is described as "competitive" with PVFMM. It is used in Bempp. Earlier ExaFMM versions were GPU-capable; exafmm-t is CPU-only. — [JOSS 03145](https://joss.theoj.org/papers/10.21105/joss.03145.pdf)

**Barycentric Lagrange treecode / dual tree traversal (BaryTree: Vaughn, Wilson, Krasny)**
- BLDTT and BLTC on one NVIDIA P100 (2016), Coulomb kernel, random points in a cube, θ = 0.7, degree n = 8, FP64: N = 1e5 takes 0.219 s (error 1.6e-8); 1e6 takes 3.56 s (3.7e-8); 1e7 takes 44 s; 1e8 takes 482 s. BLTC at 1e6 takes 4.71 s (1.4e-7). BLDTT is about 2× faster than BLTC at large N and 30–40× faster than 8 CPU cores (Xeon E5-2680v3). — [Wilson, Vaughn, Krasny arXiv 2012.06925, Tables 2–3](https://arxiv.org/pdf/2012.06925)
- BLTC on a Titan V against a 6-core Xeon X5650, at 1e6 particles: the GPU is at least 100× faster than the CPU, and the BLTC beats direct summation at every accuracy up to machine precision. The GPU direct sum is faster than the CPU treecode at this size. Weak scaling reaches 1.024e9 particles on 32 P100s in 345 s (error 7.6e-6). Strong scaling of 64M particles on 32 GPUs takes 16.2 s at 83–84% efficiency, with 5–6 digit accuracy. — [Vaughn, Wilson, Krasny arXiv 2003.01836](https://arxiv.org/pdf/2003.01836)
- BaryTree is implemented in MPI + OpenACC and needs the PGI (now NVHPC) compiler for GPU builds. It is kernel-independent: only kernel evaluations are needed. — [BaryTree GitHub](https://www.github.com/Treecodes/BaryTree); [RTSandberg fork](https://github.com/RTSandberg/BaryTree)

**Classic GPU FMM**
- Gumerov & Duraiswami (JCP 2008, GeForce 8800 GTX): 30–60× speedup of a Laplace FMM over serial CPU, and about 1 s for 1M sources. A later analysis cites 0.68 s at N = 1,048,576, p = 4, error ~2e-4 (secondary source). — [UMIACS record](https://umiacs.umd.edu/node/13976); [arXiv 1112.4539](https://arxiv.org/pdf/1112.4539)
- Gumerov et al. (FMM-BEM bubble dynamics, K20 + 12-core Xeon, ~2019): a hybrid FMM with the near-field sparse product on the GPU and translations via OpenMP on the CPU. At p_fmm = 12 the MVP speedup over a serial brute-force CPU reference is 667× for FMM (CPU), 2896× (FMM + GPU FP32) and 2309× (FMM + GPU FP64) at N = 1,048,576. The authors note that 2–10× GPU acceleration of translations "can be easily achieved on a multicore CPU", so they put only the near field on the GPU. — [arXiv 1905.01341](https://arxiv.org/pdf/1905.01341)
- Yokota et al. (2010): an FMM-BEM for biomolecular electrostatics with 1 billion unknowns in about 1 minute on 512 GPUs, at 0.8 parallel efficiency on 256 GPUs. — [arXiv 1007.4591](https://arxiv.org/abs/1007.4591)
- A GPU FMM with MPI: below 10 ns per particle, six digits, 48M non-uniform particles on 192 GPUs. — [CACM, massively parallel adaptive FMM](https://cacm.acm.org/research/a-massively-parallel-adaptive-fast-multipole-method-on-heterogeneous-architectures)
- Stock (~2011): a GPU-accelerated BEM treecode solved problems of up to 1.4M unknowns in about 1 min on a commodity desktop. — [academia.edu copy](https://www.academia.edu/30489752/Graphics_Processing_Unit_Accelerated_Boundary_Element_Method_and_Vortex_Particle_Method)
- skelFMM (2023): a kernel-independent skeleton-based FMM for Laplace and low-frequency Helmholtz. After precomputation its GPU matvec uses batched BLAS. — [arXiv 2310.16668](https://arxiv.org/pdf/2310.16668)

**H² matrices on GPU (H2Opus; Boukaram, Turkiyyah, Keyes)**
- HMV (H² matvec) on one P100: work-optimal O(n). It reaches >550 GB/s, about 78% of the theoretical peak and above STREAM, and takes under 29 ms for a problem above 1M unknowns. Compression exceeds 850 GFLOP/s. The test used 3D exponential covariance kernels with leaf size 64 and uniform rank 64 (4×4×4 Chebyshev). Approximation error was below 1e-7 in 2D but only below 1e-3 in 3D. Both FP32 and FP64 were benchmarked. — [arXiv 1902.01829](https://arxiv.org/pdf/1902.01829)
- Distributed H2Opus scales near-ideally up to 1024 V100s on Summit, at more than 2.3 TFLOP/s per GPU for matvec and 670 GFLOP/s per GPU for compression. — [arXiv 2109.05451](https://arxiv.org/pdf/2109.05451)
- A 2025 GPU H² construction method reports up to 1000× faster construction than H2Opus's top-down sketching construction, which shows construction is the weak point. — [arXiv 2506.16759](https://www.arxiv.org/pdf/2506.16759)

**H² matrices on CPU for BEM (Börm; HCA/GCA)**
- Galerkin BEM on the unit sphere, 8,388,688 triangles, on a 2 × 24-core server with 1.5 TB RAM: setup of the single-layer, double-layer and hypersingular matrices took 7,096 s, 9,937 s and 23,752 s with GCA. The preconditioner took 4,898 s (coarsening) plus 2,244 s (factorization). PCG solves took about 500–750 s. "Setup of the matrices dominates the runtime" because of near-field Sauter–Schwab quadrature. Storage grows roughly as O(n log n). On the 1,647,616-triangle crank shaft, matrix setup took 15,167, 11,488 and 10,164 s. — [Börm, arXiv 2001.05523](https://arxiv.org/pdf/2001.05523)
- An H-matrix BEM code has been ported to GPUs, Laplace and Helmholtz included. — [arXiv 1711.01897](https://ar5iv.arxiv.org/html/1711.01897)

**Precorrected FFT / panel-method-specific**
- FastAero (Willis, Peraire, Drela, White; MIT, 2004–2006) is a GMRES panel method whose matvec is accelerated by a precorrected FFT plus a fast multipole tree (pFFT-FMT). It handles arbitrary 3D bodies, with vortex-particle wakes in the unsteady version. It is an in-house research code with no public release. — [FastAero page](https://www.mit.edu/~djwillis/MIT_LAYOUT/FastAero.htm); [Willis PhD thesis](https://dspace.mit.edu/handle/1721.1/35592)
- Anderson & Ning (BYU, AIAA Aviation 2024) wrote a Julia FMM for source panels with O(1) recursive multipole coefficients per panel (Gumerov). Tuned parameters for absolute tolerance 1e-3, 1e-6 and 1e-9 were expansion order 5, 7 and 12, MAC 0.65, 0.4 and 0.4, and leaf size 20, 30 and 100. — [Anderson & Ning, AIAA 2024-4018](https://par.nsf.gov/servlets/purl/10584983)

### Inferences
- **[estimate] Per-matvec time at N = 1e5 (FMM, CPU):** FMM cost is roughly linear in N, so kifmm-rs at 1e5 would take about 15–50 ms on a 32-core CPU. At 1e5, though, a direct FP32 sum on the same CPU takes 148 ms (measured), so FMM wins only modestly there. Setup (~0.1–0.3 s at 1e5) is comparable to 10 matvecs.
- **[estimate] Per-matvec time at N = 1e6 (GPU):** BLDTT on a P100 takes 3.56 s at 4e-8 accuracy in FP64. A Hopper/Blackwell GPU has about 5–7× the FP64 throughput of a P100, and lower accuracy (1e-4 to 1e-6, θ = 0.8, n = 4–6) would cut cost a further few-fold, giving ~0.1–0.5 s per matvec. That is comparable to a 32-core CPU kifmm at matching accuracy. GPU FMMs are not a large win over a strong many-core CPU FMM unless they are heavily optimized, consistent with the Gumerov et al. remark.
- **Setup amortization:** with only 10–30 matvecs, a 1–2 s FMM setup at 1e6 is comparable to 3–10 matvecs. H²/H-matrix construction is much more expensive (minutes to hours in Börm's Galerkin runs, dominated by near-field quadrature). It pays off only if the matrix is reused for many RHS, or for an H-LU preconditioner or direct solver. For a collocation panel method with constant-strength panels the near-field quadrature is much cheaper than Galerkin Sauter–Schwab, so H² setup would be far cheaper than Börm's times, but no published numbers were found.
- **Implementation complexity ranking (lowest to highest), based on code size and the described algorithms:** dense on-the-fly GPU kernel < treecode (BaryTree-style barycentric, kernel-independent) < kernel-independent FMM (exafmm-t is about 6k LOC) < analytic spherical-harmonic FMM with GPU translations < H²-matrices with GPU construction (H2Opus).
- **Practical library choices:**
  - FMM3D (Flatiron) is a mature, widely used multicore CPU FMM.
  - exafmm-t is CPU-only, BSD-licensed per its repo (not verified here), with Python bindings.
  - kifmm-rs is Rust with C/Python bindings, has MPI support, and runs on Apple Silicon via Accelerate. It has no GPU support.
  - BaryTree uses OpenACC on GPU and is simple and kernel-independent.
  - H2Opus covers GPU H² matrices and is the most complex of these.

### Gaps
- I found no published FMM3D throughput table, so I have no FMM3D numbers at 1e5/1e6.
- I found no published A100/H100/B200 single-GPU Laplace FMM timings at 1e6 from 2023–2026. Available GPU numbers are P100/Titan V/K20 era.
- I did not extract published timings for PVFMM, ScalFMM, TBFMM, Gadget-4/PKDGRAV3/Bonsai-style Cartesian FMMs or fmmgpu.
- I found no H2Opus memory footprint or matvec time for the Laplace 1/r kernel specifically, only the exponential covariance kernel.
- I could not confirm the software licenses of kifmm-rs, exafmm-t, BaryTree or H2Opus from primary pages in this pass.

---

## Q3. Combining fast summation with analytic near-field panel integrals; required far-field accuracy

### Takeaway
The standard architecture splits the operator: A = (sparse near-field correction with analytic or high-order panel integrals) + (far field from a black-box point FMM/treecode on quadrature points). The sparse correction is assembled once per geometry. Far-field accuracy only needs to sit below the discretization error. Krylov theory also allows relaxing matvec accuracy as the residual drops, but for second-kind problems that converge in very few iterations the gain is small (1.1–1.35×).

### Cited Findings
- Gumerov et al. split A = A(dense) + A(sparse). A(sparse) holds interactions between receivers and sources in a neighbourhood, and A(dense) the rest, computed by FMM. Low-order approximations of non-singular integrals "can use black box FMMs without any modifications". The authors cite a method with "correction matrices", the difference between high- and low-order quadrature BEM matrices, which are sparse. The data structure is built once for a fixed mesh. — [arXiv 1905.01341](https://arxiv.org/pdf/1905.01341)
- Wang, Layton & Barba wrote a panel-based FMM (spherical expansions, panels as sources and targets, k = 4 Gauss points per panel for the far field) in multithreaded C++, MIT-licensed. With relaxed (inexact) GMRES, p can drop to 2 after 4–9 iterations. Speedups were 2.1–3.3× for first-kind Laplace and 1.1–1.35× for second-kind, because second-kind problems needed only 3 or fewer iterations to 1e-6 on a sphere. When using relaxation, "the far field should be bloated", meaning near and far fields should not be balanced. — [arXiv 1506.05957](https://arxiv.org/pdf/1506.05957)
- Bouras & Frayssé theory, as summarized by Wang et al.: matvec perturbations can grow as the residual decreases, while keeping final accuracy η. — [arXiv 1506.05957](https://arxiv.org/pdf/1506.05957)
- Börm targets matrix-approximation accuracy of O(h³) to preserve the O(h²) L2 convergence of the Galerkin BEM. In practice the tolerance was reduced 10× per mesh halving. — [arXiv 2001.05523](https://arxiv.org/pdf/2001.05523)
- Anderson & Ning tuned the FMM to a target absolute error and found the solver crossover depends strongly on it: 7k panels at 1e-3, 30k at 1e-6 and 50k at 1e-9 (see Q8). — [AIAA 2024-4018](https://par.nsf.gov/servlets/purl/10584983)

### Inferences
- For constant-strength flat panels, discretization error in surface quantities is typically O(h) to O(h²). Relative errors around 1e-3 to 1e-4 are typical at engineering resolution [estimate]. A far-field FMM/treecode tolerance of about 1e-5 to 1e-6 (relative) is then adequate. That is within FP32 FMM capability (see Q6) and costs only about 2–3× the 1e-3 time (kifmm-rs 1e6: 126 ms in FP32 at 1e-3 vs 299 ms in FP64 at 1e-6 on AMD).
- Recommended structure: (1) analytic influence coefficients (Hess–Smith/Newman/Morino formulas) for panel pairs within a few panel diameters, stored as a sparse CSR matrix. (2) Point-source/point-doublet approximations, or 1–4 Gauss points per panel, fed to a point FMM/treecode for the far field. (3) Subtract the point-kernel contribution for near pairs that the FMM's P2P already included (the "precorrection" idea in pFFT and the correction matrices above).
- With 10–30 iterations, relaxing FMM order across iterations (Wang et al.) gives only about 1.1–1.35× for second-kind problems. It is a low priority compared with good FP32 kernels and preconditioning.

### Gaps
- I found no published study quantifying the required FMM tolerance relative to discretization error specifically for the Morino doublet panel method, for example on Cp or CL convergence.
- I found no quantitative data on near-field correction sparsity (non-zeros per row) for panel methods.

---

## Q4. Preconditioners for second-kind BEM with GMRES; expected iteration counts

### Takeaway
Second-kind Laplace BEM on smooth closed bodies converges in very few iterations (≤3 to 1e-6 on a sphere), so preconditioning often adds more cost than it saves. Lifting-body panel methods with wakes, thin trailing edges and multi-body configurations are less benign. Published evidence on preconditioners for these is sparse: block-Jacobi/leaf-cluster LU (FMM + Gauss–Seidel), ILU on the near field, deflation, and H-matrix factorization preconditioners.

### Cited Findings
- Second-kind Laplace on a sphere took 3 or fewer GMRES iterations to 1e-6 (8k–131k panels). First-kind took 11–22. Preconditioned cases took fewer iterations but more time because larger residuals forced a higher FMM order p, so the experiments were run unpreconditioned. — [Wang, Layton, Barba arXiv 1506.05957](https://arxiv.org/pdf/1506.05957)
- Anderson & Ning's "Fast Gauss–Seidel" (FGS) evaluates the far field by FMM once per iteration, then performs block Gauss–Seidel sweeps over leaf clusters using LU-factorized leaf-cluster self-blocks and near-field blocks. The cost is O(M) and the performance is similar to matrix-free GMRES. Cold-started MF-GMRES converges fast initially and then flattens, while FGS converges at a constant slope. Warm-starting from the previous timestep cut cost by about 20%, and Taylor-series extrapolated initial guesses by about 10×. "Adding preconditioners … is left for future work." All runs were serial on an Apple M2. — [AIAA 2024-4018](https://par.nsf.gov/servlets/purl/10584983)
- MARIN's industrial panel code strategy is a direct solver or GMRES with incomplete LU. The TU Delft study compares GMRES against IDR(s) and block-Jacobi against deflation preconditioning. — [Ang, TU Delft presentation](https://homepage.tudelft.nl/d2b4e/numanal/ang_presentation1.pdf); [Ang thesis](https://homepage.tudelft.nl/d2b4e/numanal/ang_scriptie.pdf)
- The FMMSCHUR preconditioner costs O(N log N) work. Its iteration counts grow much more slowly with N than unpreconditioned GMRES, in a different integral-equation setting. — [arXiv 1308.1937](https://arxiv.org/pdf/1308.1937)
- In Börm's Galerkin BEM, an H²-coarsening plus factorization preconditioner took about 7,100 s to build for 8.4M triangles, and PCG solves then took about 500–750 s. — [arXiv 2001.05523](https://arxiv.org/pdf/2001.05523)
- Gumerov et al. found unpreconditioned GMRES converges "in a few iterations" for their bubble BEM, with the initial guess taken from the previous time step. — [arXiv 1905.01341](https://arxiv.org/pdf/1905.01341)

### Inferences
- For the Morino doublet formulation (second kind, with ½I on the diagonal), expect about 10–30 iterations to 1e-6 to 1e-8 for wing/body/car geometries without a preconditioner [estimate consistent with the task statement; not measured here]. A cheap block-Jacobi preconditioner (leaf-cluster LU of the near-field self-block, reused from the FMM tree as in FGS) is the best cost/benefit first step. It is embarrassingly parallel on GPUs as batched LU (cuBLAS/cuSOLVER `getrfBatched`) and on CPUs.
- Sparse ILU on the near-field correction matrix is a natural second step, but triangular solves parallelize poorly on GPUs.
- H-LU is worthwhile only for many RHS or repeated solves on the same geometry.
- Deflation or recycling (e.g., GCRO-DR) helps sequences of related solves.

### Gaps
- No VSPAERO-specific source on its matrix-free multigrid/agglomeration preconditioner turned up in this search.
- I found no published iteration-count tables for Morino panel methods on complex geometries (cars, buildings) with and without preconditioners.
- I found no SPAI results for panel methods.

---

## Q5. Multiple right-hand sides

### Takeaway
LU makes extra RHS almost free (O(N²) per RHS via getrs). For iterative solvers, the cheapest win is batching RHS through the matvec: GEMM instead of GEMV for stored matrices, and multi-density FMM evaluation, which reuses tree traversal and kernel evaluations. Block GMRES is an option, but cuSOLVER's GMRES-IR does not support nrhs > 1.

### Cited Findings
- kifmm-rs BLAS-M2L evaluates multiple source-density vectors at once. On the Apple M1 Pro, per-vector time at N = 1e6 (FP32, 1e-3) falls from 196 ms with 1 vector to 162 ms with 5 and 153 ms with 10. On AMD, larger data sizes "often lead to deteriorating performance by increasing the number of source density vectors". — [arXiv 2408.07436, Tables 2–3](https://arxiv.org/pdf/2408.07436)
- cuSOLVER `IRSXgesv` with GMRES-based refinement is limited to `nrhs = 1`. — [NVIDIA cuSOLVER docs](https://docs.nvidia.com/cuda/cusolver/index.html)
- Anderson & Ning: FGS cost does not depend on the RHS (angle of attack) because its inner iterations use LU of the blocks. MF-GMRES cost does depend on the RHS. Warm starts from previous solutions give 20% to 10× savings. — [AIAA 2024-4018](https://par.nsf.gov/servlets/purl/10584983)

### Inferences
- With k = 3–6 RHS (unit freestreams x, y, z plus rotations), a fused on-the-fly kernel that evaluates the influence of each source/doublet pair once and applies it to k density vectors amortizes the expensive geometry and transcendental math k-fold. Arithmetic intensity rises about k× [estimate].
- For a stored matrix, GEMM with k columns reads the matrix once [estimate].
- For FMM, P2M/M2M/M2L/L2L work on k-vector expansions (BLAS-3).
- LU reuse: once factored, each additional RHS costs about 2N² flops (memory-bound triangular solves), negligible next to the factorization.
- Block GMRES shares one Krylov space across RHS and typically cuts total matvecs versus k separate runs, though gains are problem-dependent. Running k independent GMRES with batched matvecs is simpler and gets most of the hardware benefit.

### Gaps
- I found no published panel-method or BEM benchmark of block GMRES against batched independent GMRES.

---

## Q6. GPU specifics: FP32 vs FP64 accuracy, mixed-precision GMRES, bandwidth vs compute bounds, multi-GPU

### Takeaway
FP32 is adequate for FMM/matvec accuracy down to about 1e-6 to 1e-7 relative error (published FMM tables). FP64 should be kept for residuals and the solution update: GMRES needs double only there. This makes FP32 matvec plus FP64 outer refinement the natural design for weak-FP64 GPUs and Apple GPUs. Stored-matrix solvers are bandwidth-bound. On-the-fly and FMM P2P kernels are compute- or SFU-bound. Multi-GPU scaling is good for treecodes and H² matrices at ≥ millions of unknowns.

### Cited Findings
- FMM relative error, FP32 vs FP64 (Gumerov et al., K20), at N = 131,072 and 1,048,576: p = 4 gives 5–7e-4 for both precisions; p = 8 gives ~8e-6 vs 1e-5; p = 12 gives 4–5e-7 for both; p = 16 gives FP32 2e-7 and 6e-8 vs FP64 3e-8; p = 20 gives FP32 2e-7 and 5e-8 vs FP64 4e-9. "Up to values p_fmm = 12 the accuracy of the MVP practically is not affected by the precision of GPU computing." On K20, FP32 brute force was 2.6× faster than FP64. — [arXiv 1905.01341, Tables 1–2](https://arxiv.org/pdf/1905.01341)
- kifmm-rs FP32 on the Apple M1 Pro saturated at an L2 relative error of O(1e-3) for N = 8e6. The authors attribute this to aggressive single-precision optimizations in Accelerate, roundoff accumulation, and SIMD reduction ordering. — [arXiv 2408.07436](https://arxiv.org/pdf/2408.07436)
- Mixed-precision GMRES: double precision is needed only for the residual computation and the solution update to reach double accuracy, with a restart after each improvement of single-precision accuracy. It measured 19% (MGS) and 24% (CGSR) faster than FP64 GMRES. Storing the Krylov basis in FP32 while computing in FP64 generally reaches the same residual. — [arXiv 2011.01850](https://arxiv.org/pdf/2011.01850); [GMRES survey arXiv 2110.04017](https://arxiv.org/pdf/2110.04017)
- H2Opus HMV is bandwidth-bound: >550 GB/s on a P100, about 78% of theoretical peak. — [arXiv 1902.01829](https://arxiv.org/pdf/1902.01829)
- In the GPU N-body kernel, reciprocal square root runs on special-function units, so the flops-per-interaction accounting is not uniform. — [NVIDIA forum](https://forums.developer.nvidia.com/t/about-cuda-nbody-sample-performance-comparison/261469)
- Multi-GPU scaling: H2Opus scales near-ideally to 1024 V100s. BaryTree strong-scales 64M particles at 83–84% efficiency on 32 P100s, though at smaller per-GPU loads setup and precompute phases dominate as communication grows. — [arXiv 2109.05451](https://arxiv.org/pdf/2109.05451); [arXiv 2003.01836](https://arxiv.org/pdf/2003.01836)

### Inferences
- **Recommended precision design [inference]:**
  - FP32 for kernel evaluation, FMM/treecode and Krylov basis storage.
  - FP64 (native, or double-float / emulated on Apple and weak-FP64 GPUs) for the outer residual r = b − A x, computed with an FP32 matvec whose accuracy is roughly 1e-6 to 1e-7. FP64 also for solution accumulation.
  - Result: an FGMRES/GMRES-IR loop with an FP32 inner solve.
- Achievable final accuracy is limited by the FP32 matvec accuracy (~1e-6 to 1e-7 relative). That is usually well below panel-method discretization error. If 1e-10 is truly needed, the outer residual matvec itself must be FP64 or compensated.
- **Stored matrix + GEMV:** time ≈ 4N²/BW (FP32). At 1e5 that is 40 GB per matvec, or about 8–12 ms on 3.35–4.8 TB/s HBM [estimate]. FP32 storage halves both memory and time versus FP64. This favours GPUs with large HBM (H200 141 GB, B200 ~180 GB) for N up to about 1.5e5 in FP32 on a single GPU.
- **On-the-fly kernels:** compute- and SFU-bound. Consumer and L-class GPUs (A10G/L4/L40S) have strong FP32 and are well suited to FP32 matrix-free or FMM approaches. FP64 there is about 1/32–1/64 rate, so FP64 belongs only in small outer-loop reductions.

### Gaps
- I found no published study of FP32 vs FP64 GMRES convergence specifically for Morino panel systems (for example, wake-induced near-singularity at sharp trailing edges).

---

## Q7. Apple Silicon (M4 Max): Metal, Accelerate/SME, unified memory

### Takeaway
On the M4 family, Accelerate's matrix unit (SME/AMX) delivers about 2 TFLOPS FP32 and about 0.5 TFLOPS FP64 per P-cluster unit, measured on the base M4. The 40-core M4 Max GPU has roughly 16–17 TFLOPS FP32 theoretical, but the Metal GPU has no FP64. Large dense FP64 LU therefore belongs on the CPU via Accelerate (N ≲ 2–3e4 for interactive times). FP32 matrix-free/FMM kernels suit the Metal GPU, with FP64 refinement on the CPU. Unified memory (64 GB) removes host-device copies, so CPU and GPU can share the panel arrays.

### Cited Findings
- **M4 SME single-core throughput (base M4):**

  | Unit | FP32 FMOPA | FP64 FMOPA | BF16/FP16→FP32 | INT8 |
  |---|---|---|---|---|
  | P-core | 2008 GFLOPS | 503 GFLOPS | ~2010 | 4020 GOPS |
  | E-core | 357 GFLOPS | 89 GFLOPS | — | — |

  The base M4 appears to have two SME units, one shared by P-cores and one by E-cores. Four threads share one unit. One P thread plus one E thread reached 2371 GFLOPS FP32. On P-cores, Neon FP32 FMLA reaches 107 GFLOPS per core, against 31 GFLOPS for streaming-SVE FMLA. — [Uni Jena SME microbenchmarks](https://scalable.uni-jena.de/opt/sme/micro.html)
- Accelerate SGEMM on an M4 P-core: 1825 GFLOPS at M = N = K = 512 (B transposed), about 91% of measured peak. On an E-core it reached 81.7 GFLOPS. LIBXSMM SME kernels reach about 1755–1833 GFLOPS. — [Uni Jena SME GEMM](https://scalable.uni-jena.de/opt/sme/gemm.html); [Hello SME! arXiv 2409.18779](https://arxiv.org/pdf/2409.18779)
- Accelerate SGEMM on an M4 Pro: about 1535 GFLOPS with default threading and about 3040 GFLOPS with two threads, at k = 14336. — [arXiv 2511.13450](https://arxiv.org/pdf/2511.13450)
- "Apple vs. Oranges" (M1–M4 base chips): the M4 GPU (10-core) peaks at 2.9 TFLOPS FP32 via MPS, and the M4 CPU at 1.5 FP32 TFLOPS. The M1 reached 1.36 TFLOPS. CUTLASS-style hand-written Metal shaders reached only about 0.15 TFLOPS on the M1. The M4 reaches close to its ~100–120 GB/s theoretical bandwidth. "M-Series GPUs lack native FP64 support (which can be emulated)". Efficiency exceeded 200 GFLOPS/W. — [arXiv 2502.05317](https://arxiv.org/pdf/2502.05317)
- M4 Max 40-core GPU: CPU-Monkey lists 17,040 GFLOPS FP32 (theoretical; method unstated). — [CPU-Monkey](https://www.cpu-monkey.com/en/benchmark-apple_m4_max_16_cpu_40_gpu-bench_11)
- kifmm-rs on the M1 Pro: unified memory and the matrix coprocessor let BLAS-M2L gain from multiple density vectors. Accelerate "significantly reduce[s] setup times" versus OpenBLAS. Multithreaded direct Laplace sums at 1e5 took 820 ms in FP32 and 2.2 s in FP64 on the M1 Pro CPU. — [arXiv 2408.07436](https://arxiv.org/pdf/2408.07436)
- Accelerate now aligns with LAPACK 3.12.0 (OS 26 releases) and offers an ILP64 interface (`ACCELERATE_NEW_LAPACK`, `ACCELERATE_LAPACK_ILP64`). MATLAB R2025a reports about 2× faster LU with Accelerate versus OpenBLAS on an M2 MacBook Pro. — [Apple BLAS docs](https://developer.apple.com/documentation/accelerate/blas-library.md); [MathWorks discussion](https://mathworks.com/matlabcentral/discussions/general/878867-faster-linear-algebra-for-apple-silicon-users-in-the-r2025a-pre-release-available-now)
- Metal N-body on an M1 Mac mini: about 37.5e9 interactions/s (unverified). — [AppleNumericalComputing](https://github.com/ShoYamanishi/AppleNumericalComputing/blob/main/06_nbody)
- Anderson & Ning's panel benchmarks ran serially on an M2 MacBook Pro (see Q8 crossovers). — [AIAA 2024-4018](https://par.nsf.gov/servlets/purl/10584983)

### Inferences
- **[estimate] M4 Max FP64 dense LU on CPU:**
  - The M4 Max has 12 P-cores, probably in two P-clusters, so possibly two P-side SME units. That gives ≈ 1 TFLOPS FP64 FMOPA peak (2 × 503), unverified for the Max.
  - At about 50–70% LU efficiency: N = 1e4 (0.67 TFLOP) takes about 1–1.5 s; N = 2e4 (5.3 TFLOP) about 8–10 s; N = 3e4 (18 TFLOP) about 25–35 s.
  - In FP32 (≈ 4 TFLOPS SME peak, est.) these drop about 4×. FP32 LU plus FP64 refinement via `sgesv` then `dgemv` residuals is attractive.
  - Memory: FP64 N = 5e4 needs 20 GB, which fits in 64 GB.
- **[estimate] M4 Max GPU for matrix-free FP32:** assuming 30–50% of the ~16–17 TFLOPS peak at ~20–30 flops per point interaction, throughput is about 2–4e11 interactions/s. That gives about 25–50 ms per matvec at 1e5, or about 1–1.5 s for 30 iterations with direct summation, and roughly 30–60 s at 1e6 with direct summation. Beyond about 1e5 an FMM or treecode is required: a GPU treecode via Metal, or kifmm-rs on the CPU with Accelerate.
- **Unified memory (~546 GB/s on M4 Max):** a stored FP32 matrix of 1e5 (40 GB) can be streamed by GEMV in about 75–100 ms per matvec [estimate], with no PCIe copies. CPU (Accelerate) and GPU (Metal) can work on the same buffers, for example GPU far field with CPU near-field sparse correction and FP64 residual.
- **FP64 on the Metal GPU** requires software emulation (double-float, i.e. two FP32 values). Keep FP64 work on the CPU.

### Gaps
- I found no published M4 Max-specific measurements of Accelerate `dgetrf`/`dgesv`/`sgemv` GFLOPS or of the number of SME units on the Max die.
- I found no published Metal FMM or treecode implementation with benchmark numbers. The ~37.5e9 interactions/s M1 N-body figure is unverified.

---

## Q8. Crossover points: dense (stored or on-the-fly) vs FMM, treecode or H-matrix

### Takeaway
Published crossovers cluster at N ≈ 1e4–5e4. On GPUs (K20 era), brute-force direct matvec matches or beats FMM below about 30,000 unknowns. For a serial M2 CPU panel solver, matrix-free FMM-GMRES beats LU and stored GMRES above about 7k panels at 1e-3 tolerance, 30k at 1e-6 and 50k at 1e-9. At 1e5 on a 32-core CPU, a direct FP32 Laplace sum takes 0.15 s, versus an estimated tens of milliseconds for FMM. Above about 1e5, fast methods win decisively everywhere.

### Cited Findings
- Gumerov et al. (Tesla K20 + 12-core Xeon): "for problem sizes N ≲ 30,000 the use of a such complex algorithm as the FMM is not justified since the brute-force use of a GPU delivers the same or better accelerations". MVP speedups over a serial CPU brute-force reference were:

  | N | GPU brute force FP32 | FMM (CPU) | FMM + GPU FP32 |
  |---|---|---|---|
  | 16,384 | 111× | 13× | 66× |
  | 65,536 | 86× | 31× | 157× |
  | 262,144 | 87× | 125× | 395× |
  | 1,048,576 | 87× | 667× | 2896× |

  — [arXiv 1905.01341](https://arxiv.org/pdf/1905.01341)
- Anderson & Ning (source-panel wing, serial on Apple M2, cold start, no preconditioner): iterative matrix-free methods (MF-GMRES with FMM, and FGS) become cheaper than LU and stored GMRES at about 7,000 panels for ε = 1e-3, about 30,000 for 1e-6 and about 50,000 for 1e-9. "This crossover size would be much smaller in the presence of a good preconditioner". Dense methods' scaling jumped from O(M²) to ≥ O(M³) at the largest size, attributed to the matrix no longer fitting in RAM. — [AIAA 2024-4018](https://par.nsf.gov/servlets/purl/10584983)
- BaryTree (Titan V, 1e6 particles): the GPU direct sum is faster than the CPU treecode at this size, but the GPU treecode is ≥ 100× faster than the CPU treecode and faster than the GPU direct sum at all accuracies. — [arXiv 2003.01836](https://arxiv.org/pdf/2003.01836)
- BLDTT on a P100 at N = 1e5 took 0.219 s at 1.6e-8 error (FP64). — [arXiv 2012.06925](https://arxiv.org/pdf/2012.06925)
- Kailasa et al.: "on commodity CPUs we can now compute the interaction of one hundred thousand points in under a second in single precision" by direct summation (148 ms on 32-core AMD). — [arXiv 2408.07436](https://arxiv.org/pdf/2408.07436)

### Inferences
- **[estimate] Crossovers for this solver (one matvec, FP32, relative tolerance ~1e-5 to 1e-6):**
  - Modern GPU (H100/B200/L40S), on-the-fly direct vs GPU treecode/FMM: ~2–5e4. Direct is about 1–5 ms per matvec at 1e4 and about 0.1–0.4 s at 1e5, versus an estimated tens of ms for a tuned GPU FMM at 1e5. The crossover moves up with expensive analytic near-field panel kernels and down for treecodes at lower accuracy.
  - Modern GPU, stored dense LU vs iterative fast method (whole solve, few RHS): LU wins up to ~2–5e4 while it fits in memory. At 5e4 an FP64 LU is about 2 s, compared with about 1 s of FMM work at ~30 matvecs × ~30 ms. Above 5e4 memory and O(N³) both rule LU out.
  - 32–96-core x86/Graviton CPU: direct vs FMM ~1–3e4, and LU vs FMM-GMRES ~1–2e4 at relevant tolerances (consistent with Anderson & Ning's serial 7k–30k).
  - M4 Max: CPU LU via Accelerate up to ~1–2e4. GPU on-the-fly FP32 matvec up to ~5e4. CPU kifmm-rs FMM, or a Metal treecode, above that.
- At N = 1e6, direct on-the-fly costs ~1e12 interactions per matvec (≈ 2–5 s on a top GPU, est.) against ~0.1–0.5 s for FMM. Over 30 iterations that is 1–2.5 min against seconds, so FMM or treecode is mandatory.
- Including setup: the FMM's 1–2 s setup at 1e6 is small compared with the 30-matvec solve. H² setup (minutes or more) and dense assembly at 1e6 (8 TB) are prohibitive.

### Gaps
- I found no published crossover measured on Hopper/Blackwell or on Apple M4 hardware. All crossovers above come from K20 (2012) or serial M2 measurements, plus my estimates.

---

## Q9. Recommended strategy per hardware target and problem size (synthesis)

### Takeaway
Use dense methods below about 2–3e4 panels, since they are simplest and fastest there. From about 3e4 to 1e5, use a GPU on-the-fly FP32 matvec with FP64-refined GMRES. Above about 1e5, use FMM or a treecode with a sparse analytic near-field correction plus block-Jacobi preconditioning. Batch all RHS through every matvec. FP64 is needed only in outer residuals and solution accumulation.

### Cited Findings
- Crossover evidence: [arXiv 1905.01341](https://arxiv.org/pdf/1905.01341); [AIAA 2024-4018](https://par.nsf.gov/servlets/purl/10584983).
- CPU FMM performance: [arXiv 2408.07436](https://arxiv.org/pdf/2408.07436); [JOSS 03145](https://joss.theoj.org/papers/10.21105/joss.03145.pdf).
- GPU treecode performance: [arXiv 2012.06925](https://arxiv.org/pdf/2012.06925).
- Mixed precision: [NVIDIA cuSOLVER docs](https://docs.nvidia.com/cuda/cusolver/index.html); [arXiv 2011.01850](https://arxiv.org/pdf/2011.01850); [arXiv 1905.01341](https://arxiv.org/pdf/1905.01341).
- Emulation: [NVIDIA blog Oct 2025](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/); [arXiv 2611.13332](https://arxiv.org/pdf/2611.13332).
- Apple: [Uni Jena SME](https://scalable.uni-jena.de/opt/sme/micro.html); [arXiv 2502.05317](https://arxiv.org/pdf/2502.05317).

### Inferences
All recommendations below are my synthesis and estimates.

**N ≲ 5e3 (simple wing), all hardware**
- Assemble the dense matrix with analytic influence coefficients and solve with LU in FP64 on the CPU (MKL/AOCL/ArmPL/Accelerate), or `cusolverDnXgetrf` on the GPU.
- Factorization takes milliseconds to about 100 ms. Extra RHS are nearly free (getrs).
- GPU launch and transfer overheads make CPU LU competitive here.

**5e3 ≲ N ≲ 3e4**
- **H100/H200/B200:** dense GPU assembly plus `cusolverDnIRSXgesv` with TF32 or FP32 factorization and GMRES-IR (fallback on). Alternatively plain FP64 getrf. On B200 the FP64 emulation math mode can be tried for N ≳ 1e4. Estimated LU cost is about 0.02–0.5 s.
- **A10G/L4/L40S:** FP32/TF32 LU plus FP64 iterative refinement. The residual can run in FP64 on the GPU (slow but O(N²)) or on the CPU. Alternatively, run FP32 GMRES on a stored FP32 matrix (≤ 3.6 GB at 3e4) with FP64 outer refinement. Ozaki-emulated FP64 GEMM is attractive on L40S and RTX-class cards.
- **x86/Graviton CPUs:** FP64 LU via MKL/AOCL/ArmPL up to about 1–2e4. Beyond that, stored-matrix GMRES with block-Jacobi, or FMM.
- **M4 Max:** Accelerate `dgetrf` up to about 1–2e4 (est. ≤ 10 s). Alternatively, use `sgetrf` plus FP64 refinement for about 4× less time.

**3e4 ≲ N ≲ 1.5e5**
- **GPU (any):** use a matrix-free on-the-fly FP32 kernel tiled like GPU Gems 3. Use analytic panel formulas for near pairs and point-kernel (or a few Gauss points) for far pairs. All k RHS should be fused in one pass. Solve with FGMRES/GMRES-IR: FP32 inner and FP64 outer residual and accumulation. Add a block-Jacobi preconditioner (batched LU of spatial-cluster diagonal blocks).
- On H200/B200 with 141–192 GB, a stored FP32 matrix (≤ 90 GB at 1.5e5) plus GEMM over k RHS is a simpler alternative. Assembly still costs N² influence evaluations.
- **CPU:** kifmm-rs, FMM3D or exafmm-t far field plus a sparse near-field correction, then GMRES.
- **M4 Max:** use the Metal FP32 on-the-fly kernel up to about 5e4–1e5, or kifmm-rs on the CPU via Accelerate.

**N ≳ 1e5 to 1e6+ (cars, buildings)**
- **GPU:** use a GPU treecode or FMM (barycentric Lagrange treecode or BLDTT style for simplicity) at a relative tolerance of 1e-5 to 1e-6 in FP32. Add a precomputed sparse near-field correction matrix (CSR, analytic panel integrals) and block-Jacobi or near-field ILU preconditioning. Expect an estimated ~0.1–0.5 s per matvec at 1e6 on Hopper/Blackwell, so a 30-iteration solve takes seconds.
- **Multi-GPU:** domain decomposition as in BaryTree or H2Opus, only needed beyond about 1e7.
- **CPU:** kifmm-rs (Rust, MPI, Apple-capable) or FMM3D/exafmm-t. kifmm-rs at 1e6 measured 0.13–0.43 s per matvec on a 32-core AMD at 1e-3 to 1e-8, plus about 1–2 s setup.
- **M4 Max:** kifmm-rs with Accelerate on the CPU (measured 0.15–0.7 s per matvec at 1e6 on an M1 Pro; M4 Max likely faster), or a custom Metal treecode. FP64 refinement goes on the CPU.
- **H² matrices (H2Opus):** only if many solves are needed on one geometry (amortizing construction) or a direct or H-LU solver is wanted.

**Memory priority**
- Matrix-free (FMM, treecode, or on-the-fly) needs O(N) memory plus the sparse near-field matrix, roughly 100–1000 nonzeros per row (est.). At 1e6 panels that is about 1–10 GB in FP32 (est.).
- Dense stored matrices are capped near 1e5 even on 192 GB GPUs.

### Gaps
- None of these recommendations has been validated by a published Morino-panel benchmark on Hopper/Blackwell or M4 hardware. They should be confirmed by prototyping:
  - analytic panel-kernel throughput;
  - FP32 accuracy near sharp trailing edges and wakes;
  - iteration counts with and without block-Jacobi on car and building geometries.
