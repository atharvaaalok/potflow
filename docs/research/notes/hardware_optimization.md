# Hardware-Specific Optimization for a 3D Potential-Flow BEM Solver (NVIDIA GPUs, AWS Linux CPUs, Apple M4 Max)

Research date: 2026-12-08. All AWS prices are from Vantage's instance pages showing "Updated 12/8/2026" (Linux on-demand, shown as the "starting" price, usually us-east-1) unless stated otherwise. Vendor performance claims are labeled as such. Anything computed here (ratios, $/TFLOP-hr, throughput bounds) is marked **[estimate]** or appears under Inferences.

Kernel model used throughout: (a) panel-influence / Green's-function evaluation, about 20–100 flops plus 1–4 transcendentals (rsqrt, log, atan2) per source-target pair, which is compute-bound and N-body-like; (b) mat-vec, which is bandwidth-bound; (c) dense LU, which is GEMM-bound; (d) FMM/treecode, whose near field (P2P) is N-body-like and whose far field is small dense algebra.

---

## Q1. NVIDIA GPUs on AWS (late 2026): instance families, FP32/FP64/tensor throughput, memory, prices, FP64 weakness

### Takeaway
On FP32 SIMT throughput per dollar, the best AWS NVIDIA options in Dec 2026 are the single-GPU G-family boxes. g7e (RTX PRO 6000 Blackwell Server, 120 TFLOPS FP32, 96 GB, 1.6 TB/s) is about $3.36/hr and g6e (L40S, 91.6 TFLOPS FP32, 48 GB) is about $1.86/hr. Both have very weak native FP64. If the solver needs native FP64 (dense FP64 LU, FP64 accumulation everywhere), use H100-class p5 or B200-class p6-b200, which have far higher FP64 rates. Avoid B300 (p6-b300 / GB300) for FP64: its FP64 is cut to about 1.2 TFLOPS per GPU.

### Cited Findings
**Instance families, availability and prices (dated)**
- **G7e** (NVIDIA RTX PRO 6000 Blackwell Server Edition). GA announced January 2026 ([AWS What's New, 2026-01](https://aws.amazon.com/about-aws/whats-new/2026/01/amazon-g7e-instances-generally-available)). Sizes run from g7e.2xlarge (1 GPU, 8 vCPU, 64 GiB) to g7e.48xlarge (8 GPUs, 768 GB GPU memory, 192 vCPU, 2048 GiB, 1600 Gbps EFA). Each GPU has 96 GB GDDR7 at 1597 GB/s. The host CPU is 5th-gen Xeon (Emerald Rapids). AWS claims up to 4x CPU-to-GPU and GPU-to-GPU bandwidth vs G6e and "up to 1.27x TFLOPS" for training ([AWS G7e page](https://aws.amazon.com/ec2/instance-types/g7e/)).
- g7e.2xlarge price: **$3.363/hr on-demand, $2.856/hr spot** (Vantage, 2026-12-08) ([Vantage g7e.2xlarge](https://instances.vantage.sh/aws/ec2/g7e.2xlarge)).
- RTX PRO 6000 Blackwell Server Edition specs: **FP32 120 TFLOPS**, TF32 tensor 234 TFLOPS, FP16/BF16 tensor 1 PFLOP, FP8 2 PFLOPS, FP4 4 PFLOPS, 24,064 CUDA cores, 96 GB GDDR7 ECC, 512-bit bus, 1597 GB/s, up to 600 W, MIG up to 4 instances. **FP64 is not listed** ([NVIDIA RTX PRO 6000 Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition.md)).
- **G6e** (L40S): g6e.xlarge is **$1.861/hr on-demand, $1.752/hr spot**, 48 GiB GPU memory, AMD EPYC 7R13 host (Vantage, 2026-12-08) ([Vantage g6e.xlarge](https://instances.vantage.sh/aws/ec2/g6e.xlarge)).
- L40S specs (Ada Lovelace): **FP32 91.6 TFLOPS**, TF32 tensor 183 dense / 366 sparse, BF16/FP16 tensor 362 dense, 18,176 CUDA cores, 48 GB GDDR6 ECC, **864 GB/s**, 350 W. **FP64 is not listed** ([NVIDIA L40S](https://www.nvidia.com/en-us/data-center/l40s.md)).
- **P5** (H100): p5.48xlarge is 8× H100 (640 GiB total), 192 vCPU (AMD EPYC 7R13). **$55.04/hr on-demand, $28.97/hr spot, $23.78/hr 3-yr reserved** (Vantage, 2026-12-08) ([Vantage p5.48xlarge](https://instances.vantage.sh/aws/ec2/p5.48xlarge)).
- H100 SXM specs: **FP64 34 TFLOPS, FP64 tensor 67, FP32 67**, TF32 tensor 989 (with sparsity, so about 495 dense), 80 GB, **3.35 TB/s**, up to 700 W. H100 NVL: FP64 30, FP64 tensor 60, FP32 60, 94 GB, 3.9 TB/s ([NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100.md)).
- **P6-B200**: p6-b200.48xlarge is 8× B200 (1440 GiB total), 192 vCPU (Emerald Rapids). **$113.93/hr on-demand, $75.25/hr spot** (Vantage, 2026-12-08) ([Vantage p6-b200.48xlarge](https://instances.vantage.sh/aws/ec2/p6-b200.48xlarge)). B200 FP64 is **37 TFLOPS** ([Glenn Klockwood, B300 notes](https://glennklockwood.com/garden/processors/B300)).
- **P6-B300** (Blackwell Ultra): GA 2025-11-18. p6-b300.48xlarge has 8× B300 (2,144 GB HBM3e), 192 vCPU, 4 TB system memory, 6.4 Tbps EFA. It is sold through **EC2 Capacity Blocks and Savings Plans; for on-demand, "reach out to your account manager"** ([AWS What's New 2025-11](https://aws.amazon.com/about-aws/whats-new/2025/11/amazon-ec2-p6-b300-instances-nvidia-blackwell-ultra-gpus-available); [AWS blog](https://aws.amazon.com/blogs/aws/accelerate-large-scale-ai-applications-with-the-new-amazon-ec2-p6-b300-instances)). Regions expanded through 2026, with the latest announcement in August 2026 ([AWS What's New 2026-08](https://aws.amazon.com/about-aws/whats-new/2026/08/amazon-ec2-p6-b300-instances-available-additional-regions)).
- **P6e-GB300 UltraServers** (GB300 NVL72): GA December 2025 ([AWS What's New 2025-12](https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-ec2-p6e-gb300-ultraservers-nvidia-gb300-nvl72-generally-available)).

**The FP64 cliff on Blackwell Ultra and on graphics-class parts**
- B300 per-GPU numbers: **FP64 (vector) 1.2 TFLOPS, FP64 tensor 1.2, FP32 75**, TF32 dense 1100, BF16 dense 2250, 288 GB HBM3e (270 GB usable), 8 TB/s, 160 SMs. The page calls the FP64 drop from B200's 37 TF to 1.2 TF "dramatically lower" ([Glenn Klockwood B300](https://glennklockwood.com/garden/processors/B300)).
- Tom's Hardware reports that Blackwell Ultra gained NVFP4 tensor throughput "at the cost of INT8 and FP64 performance" ([Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-shares-blackwell-ultras-secrets-nvfp4-boost-detailed-and-pcie-6-0-support)). In December 2025 NVIDIA said it is "not abandoning 64-bit computing" and that next-gen GPUs will bring HPC improvements ([HPCwire 2025-12-09](https://www.hpcwire.com/2025/12/09/nvidia-says-its-not-abandoning-64-bit-computing/); [TechPowerUp 2025-12-11](https://www.techpowerup.com/343989/nvidia-reaffirms-support-for-fp64-next-gen-gpu-to-bring-hpc-improvements)).
- NVIDIA reports that Ozaki-II emulated DGEMM on RTX PRO 6000 reaches **up to 37 TFLOPS, which is "10x to 23x over native FP64"** ([NVIDIA blog, 2026-11-13](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/)). That implies native FP64 DGEMM on RTX PRO 6000 is only about 1.6–3.7 TFLOPS **[estimate derived from the vendor ratio]**.

### Inferences
- **[estimate] Peak FP32 cost per TFLOP-hour (on-demand, 2026-12-08):**
  - g6e.xlarge (L40S): $1.861 / 91.6 TF ≈ **$0.020** per TF-hr.
  - g7e.2xlarge (RTX PRO 6000): $3.363 / 120 TF ≈ **$0.028** per TF-hr.
  - p5.48xlarge (8× H100): $55.04 / 536 TF ≈ **$0.103** per TF-hr.

  So FP32 SIMT is about 4–5x cheaper per peak flop on the G-family than on P5.
- **[estimate] Peak FP64 cost per TFLOP-hour:**
  - p5.48xlarge: $55.04 / (8 × 34 TF vector) ≈ $0.20. With FP64 tensor (DGEMM/LU) at 8 × 67 TF it is about $0.10.
  - p6-b200.48xlarge: $113.93 / (8 × 37 TF) ≈ $0.385.
  - g7e with native FP64 at about 1.6–3.7 TF: about $0.9–2.1 per TF-hr, 5–20x worse than P5. With Ozaki-II emulated DGEMM (37 TF) it is about $0.09, competitive with P5, **but only for GEMM-shaped work** (Q2).
- **[estimate] Memory bandwidth per on-demand dollar** is similar across families: about 464 GB/s per $/hr (g6e), 475 (g7e) and 487 (p5, 8 × 3.35 TB/s). Bandwidth-bound mat-vecs therefore do not favor any one family per dollar. Capacity matters more.
- **[estimate] Dense-matrix capacity (memory is the second priority).** An N×N dense matrix with no workspace needs 8N² bytes in FP64 or 4N² in FP32. That limits N to about:

  | GPU | Memory | Max N (FP64) | Max N (FP32) |
  |---|---|---|---|
  | L40S | 48 GB | ~77k | ~110k |
  | RTX PRO 6000 | 96 GB | ~110k | ~155k |
  | H100 | 80 GB | ~100k | — |
  | B200 | ~180 GB per GPU | ~150k | — |

  Beyond that, matrix-free FMM/treecode or a distributed/out-of-core LU is required.
- **Recommendation logic.** The dominant cost is O(N²) or near-field kernel evaluation in FP32 with transcendentals, which is FP32 SIMT and SFU work, not tensor-core work. So g6e/g7e give the most throughput per dollar. Reserve p5/p6-b200 for runs that need native FP64 everywhere or very large dense LU. Do not choose B300/GB300 for this code.

### Gaps
- I did not retrieve current prices or specs for **g6 (L4), g5 (A10G), p5e/p5en (H200), p6e-GB200** or g7e multi-GPU sizes. Vantage per-instance pages would give them.
- **Native FP64 TFLOPS for L40S and RTX PRO 6000** is not on NVIDIA's product pages. The CUDA compute-capability appendix references FP32:FP64 ratios in "Table 33", but the extraction did not return the values ([CUDA compute capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)). The commonly quoted 1:64 ratio for Ada/consumer Blackwell is **not verified** here.
- The FP32 (non-tensor) TFLOPS figure for B200 itself was not retrieved. B300 is 75 TF.
- Spot availability and interruption rates for G-family vs P-family were not researched.

---

## Q2. NVIDIA kernel engineering: N-body tiling, fast-math intrinsics, atan2/log cost, occupancy, architecture targets, cuBLAS/cuSOLVER, tensor-core FP32/FP64 emulation

### Takeaway
The classic GPU Gems 3 recipe still applies: shared-memory tiling of source panels, one or more targets per thread, float4 SoA-friendly packing, an unrolled inner loop, and hardware rsqrt. Most of the remaining work is managing transcendentals. rsqrt and log2 map to fast SFU instructions; atan2f is a software routine containing a division, so minimize atan2 calls per panel. Ship a fatbinary with SASS for every deployed architecture plus PTX for the newest one. Use cuBLAS for GEMM and LU. On Blackwell, BF16x9 FP32 emulation and Ozaki-II FP64 emulation can multiply dense-algebra throughput.

### Cited Findings
**N-body tiling reference (GPU Gems 3, ch. 31)**
- Each gravitational interaction counts as **20 flops**, with rsqrt counted as 1 flop even though it costs about 4x a simple op (about 16 cycles per warp vs 4) ([GPU Gems 3 ch.31](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda)).
- On the 8800 GTX (172.8 GFLOPS peak) it reached **>200 GFLOPS sustained** (MADs fuse 2 flops) and **>10 billion interactions/s** at N = 16,384 ([GPU Gems 3](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda)).
- The tile scheme: p×p tiles with one body per thread. Load p positions to shared memory, `__syncthreads`, compute, then sync again. Global traffic scales as N²/p. Broadcast reads of the same shared address do not bank-conflict ([GPU Gems 3](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda)).
- Store bodies as `float4` with mass in `.w` for coalesced loads; use `float3` locals to save registers. A 4× unrolled loop produced 60 instructions for 80 flops ([GPU Gems 3](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda)).
- Performance drops sharply for N < 4096. Splitting each body's sum over q threads (p·q ≤ 256) gave **+44% at N = 1024** ([GPU Gems 3](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda)).
- A softening ε² term removes the i≠j branch ([GPU Gems 3](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda)).

**Intrinsics and precision flags**
- CUDA single-precision intrinsics ([CUDA Math API intrinsics](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html)):
  - `__frsqrt_rn` computes 1/√x with round-to-nearest.
  - `__fdividef` is a fast x/y that **returns 0 (or NaN) when 2^126 < |y| < 2^128**.
  - `__expf`, `__logf`, `__log2f`, `__sinf`, `__cosf` are fast approximations. `__sinf` and `__sincosf` flush denormals to zero.
  - `__fmaf_ieee_*` variants ignore `-ftz=true`.
  - Accuracy bounds are in the Programming Guide's math appendix.
- The CUDA C++ Best Practices Guide (v13.5) has dedicated sections ([Best Practices TOC](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/contents.html)):
  - 12.1.4 Division/Modulo, 12.1.6 Reciprocal Square Root, 12.1.9 Math Libraries, 12.1.10 Precision-related Compiler Flags
  - 11.1 Occupancy, 10.2.7.1 Register Pressure, 10.2.3.1 Shared Memory Banks
  - 16.3 Binary Compatibility, 16.4.1.2 Using PTX, 17.3 Building for Maximum Compatibility
- **atan2f cost and accuracy** (NVIDIA forum, Juffa):
  - The built-in CUDA `atan2f` had **2.93 ulp** worst-case error; a re-tuned implementation gets **1.62 ulp** "with no negative impact on performance" on sm_75. Because atan2f contains a division it is **sensitive to `-prec-div`** ([NVIDIA forums](https://forums.developer.nvidia.com/t/implementation-of-atan2f-with-improved-accuracy-no-negative-impact-on-performance/244226)).
  - A re-tuned `atanf` built around **MUFU.RCP** cut error from 2.05 to 1.32 ulp and ran **6–13% faster** on a Turing GPU ([NVIDIA forums](https://forums.developer.nvidia.com/t/more-accurate-and-somewhat-faster-implementation-of-atanf/214453)).
  - So atan2f is a multi-instruction software sequence (polynomial plus reciprocal), not a single SFU op.

**Architecture resources and targets**
- Shared memory per SM ([CUDA compute capabilities appendix](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)):

  | Compute capability | Shared mem per SM | Max per block (opt-in) |
  |---|---|---|
  | 8.0 | 164 KB | 163 KB |
  | 8.6 | 100 KB | 99 KB |
  | 9.0 | 228 KB | 227 KB |
  | 10.x | 228 KB (as parsed) | 227 KB |
  | 12.x | 100 KB | 99 KB |

  All of these have 64K 32-bit registers per SM and at most 255 registers per thread. Shared memory above 48 KB per block needs dynamic allocation with explicit opt-in.
- CUDA 12.9 introduced **family-specific architecture targets**, which is where sm_103 and sm_121 appeared ([CUDA features archive](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-features-archive/index.html)).
- CUDA 13.0 **removed offline compilation and library support for a set of older architectures**; 12.x toolkits are still needed for those ([CUDA features archive](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-features-archive/index.html)). CUDA 13.0 supports "Turing through Grace Blackwell" ([NVIDIA CUDA 13.0 blog](https://developer.nvidia.com/blog/whats-new-and-important-in-cuda-toolkit-13-0/)).
- CUDA 13.1 renumbered **SM101 to SM110** ([CUDA 13.1 features archive](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-features-archive/index.html)). Vera Rubin (VR NVL72) is **compute capability 10.7** per NVIDIA ([NVIDIA cuBLAS FP64 blog](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/)).

**Tensor-core use for FP32-ish and FP64 dense algebra**
- **BF16x9 FP32 emulation (cuBLAS 12.9+)** on Blackwell BF16 tensor cores runs matmuls **3–4x faster than native FP32** at M=N=K=32,768 on B200 vs B200/H200 native ([NVIDIA cuBLAS 12.9 blog](https://developer.nvidia.com/blog/boosting-matrix-multiplication-speed-and-flexibility-with-nvidia-cublas-12-9)). A 2026 arXiv paper reports up to **3.0x speed with 40% power savings** vs FP32 SGEMM and says the size crossover is still under study ([arXiv 2605.16617](https://arxiv.org/pdf/2605.16617)).
- **FP64 emulation (Ozaki scheme).** CUDA 13.0 Update 2 added opt-in Ozaki-scheme DGEMM emulation on Blackwell INT8 tensor cores with fallback to native ([NVIDIA blog](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/)). **CUDA 13.4.2 (blog dated 2026-11-13)** added **Ozaki-II** and a "2M" complex algorithm ([NVIDIA blog](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/)):
  - DGEMM reaches up to **175 TF on VR NVL72 (5.5x native)**, **147 TF on GB200 (3.9x)** and **37 TF on RTX PRO 6000 (10–23x)**.
  - It is automatic for DGEMM/ZGEMM "with no application code changes" and controllable through `cublasSetEmulationStrategy` and mantissa-bit control.
  - It falls back to native FP64 when the needed mantissa bits exceed the limit. The smallest shapes are routed to native FP64.
  - All of these are vendor figures.

### Inferences
- **BEM panel kernels on CUDA (one-pass design):**
  1. Use one target (collocation point) per thread, or 2–4 targets per thread for register blocking and ILP.
  2. Stream source panels through shared memory in tiles of 64–256. Store panel geometry as SoA or `float4` (centroid plus strength; corners/normals in extra float4s).
  3. Keep accumulators in registers and use `__launch_bounds__` to cap registers.
  4. Branch on the far/near distance criterion at **warp granularity**: sort or cluster targets spatially (Morton order) so warps mostly take the same path (point-source approximation vs exact panel formula).
- **Transcendental budget.** `rsqrtf` and `__logf` (which lowers to MUFU.LG2 plus a multiply) are cheap. `atan2f` is not, because it needs a division plus a polynomial. For exact quadrilateral and triangle source/doublet panels, combine the per-edge atan2 terms into a **single atan2 per panel** by summing angles as the argument of a product of complex numbers. For flat triangles, the Van Oosterom–Strackee solid-angle formula needs one atan2 per triangle. These are known identities, not sourced in this session; validate branch-cut handling. Use `__fdividef` only where |denominator| < 2^126 is guaranteed.
- **Compile flags.** Do not enable `-use_fast_math` globally: it sets `-ftz=true -prec-div=false -prec-sqrt=false` (standard nvcc behavior, not re-verified here), and that changes atan2f accuracy because of the `-prec-div` sensitivity above. Instead, use intrinsics explicitly in the hot loop and keep IEEE elsewhere.
- **[estimate] Fat binary.** SASS for sm_80 (A100), sm_86 (A10G), sm_89 (L4/L40S), sm_90 (H100/H200), sm_100 (B200/GB200), sm_103 (B300) and sm_120 (RTX PRO 6000 / RTX 50), plus `compute_120` PTX (or the newest) for JIT forward compatibility. The CC-to-product mapping is standard but **not re-verified** in this session. Avoid `sm_90a`/`sm_100a` arch-specific features unless using CUTLASS tensor-core paths, since those features are not forward compatible.
- **Dense LU.** FP32 `getrf` followed by FP64 iterative refinement on the residual exploits BF16x9/TF32 tensor cores and FP32 SIMT. Ozaki-II may speed up FP64 `getrf` trailing-update GEMMs on Blackwell. This is plausible because LU's trailing update is GEMM, but **NVIDIA's post does not mention cuSOLVER/getrf**.
- **[estimate] Throughput target for a P2P/Green's kernel on H100.** 67 TF FP32 × about 70% efficiency / 20 flops ≈ 2.3 × 10^12 point-point interactions/s. A full panel formula at about 80 flops plus atan2/log would be about 4–6x slower per pair. Rough only; measure.

### Gaps
- I could not extract the CUDA **per-SM arithmetic throughput table** (FP64 and SFU ops per clock for CC 8.6/8.9/9.0/10.0/12.0). The CUDA 13 appendix page points to the Best Practices Guide, which I did not reach.
- The exact list of architectures dropped in CUDA 13.0 was not retrieved. It is commonly reported as Maxwell/Pascal/Volta but is unverified here.
- I did not research **CUDA Graphs** (launch-overhead savings for many small FMM kernels), cuSOLVER's mixed-precision IRS API, or atan2f cycle counts on Hopper/Blackwell.
- I did not research 3xTF32 (CUTLASS) vs BF16x9 accuracy or throughput on Ada/Hopper (BF16x9 appears to be CC 10.x only per a forum reading of the cuBLAS docs, [NVIDIA forum](https://forums.developer.nvidia.com/t/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/348861); unverified).

---

## Q3. AWS CPU instances (late 2026): families, cores, SIMD width, memory bandwidth, prices

### Takeaway
Current-generation choices are:
- **c8i** (custom Granite Rapids Xeon 6, AVX-512 + AMX-FP16/BF16)
- **c8a / hpc8a** (EPYC Turin Zen 5 with a full 512-bit datapath, 1 vCPU = 1 physical core)
- **c8g** (Graviton4, Neoverse V2, 4×128-bit SVE2/NEON)
- **Graviton5 C9g/M9g/R9g** (192 Neoverse V3 cores, 4×128-bit SVE)

For FP32/FP64 SIMD throughput per dollar, Zen 5 instances (c8a, and especially hpc8a at about $7.92/hr for 192 physical cores) look strongest. Graviton has the lowest price per core but half the SIMD width.

### Cited Findings
- **C8i / C8i-flex** (custom Intel Xeon 6, Granite Rapids):
  - GA 2025-10-06. AWS claims up to 15% better price-performance and **2.5x more memory bandwidth** vs previous Intel instances ([AWS What's New](https://aws.amazon.com/about-aws/whats-new/2025/10/amazon-ec2-c8i-and-c8i-flex-instances-generally-available); [AWS blog](https://aws.amazon.com/blogs/aws/introducing-new-compute-optimized-amazon-ec2-c8i-and-c8i-flex-instances)).
  - c8i.48xlarge: 192 vCPU, 384 GiB, 3.9 GHz, **$8.996/hr on-demand, $3.873/hr spot** (Vantage, 2026-12-08) ([Vantage c8i.48xlarge](https://instances.vantage.sh/aws/ec2/c8i.48xlarge)).
  - Granite Rapids supports AVX-512 and **AMX with INT8/BF16/FP16** ([StorageReview](https://www.storagereview.com/review/intel-xeon-658x-review-24-cores-into-intels-new-workstation-platform?amp); [Next Platform](https://www.nextplatform.com/compute/2025/02/24/intel-rounds-out-granite-rapids-xeon-6-with-a-slew-of-chips/1650986)).
- **C8a** (EPYC "Turin", 5th gen):
  - GA 2025-12-02, max 4.5 GHz. **Each vCPU is a physical core (no SMT)**, 2 GiB/vCPU, **33% higher memory bandwidth than C7a**, and up to 30% more performance than C7a (AWS claim) ([AWS What's New](https://aws.amazon.com/about-aws/whats-new/2025/12/compute-optimized-amazon-ec2-c8a-instances)).
  - c8a.48xlarge: 192 vCPU (EPYC 9R45), 384 GiB, **$10.346/hr on-demand, $3.323/hr spot** (Vantage, 2026-12-08) ([Vantage c8a.48xlarge](https://instances.vantage.sh/aws/ec2/c8a.48xlarge)).
- **Hpc8a** (Turin):
  - GA 2026-02-16 in Ohio and Stockholm; Tokyo and GovCloud-West added 2026-03-13. hpc8a.96xlarge has **192 physical cores, 768 GiB, 300 Gbps EFA**, SMT off ([AWS blog](https://aws.amazon.com/blogs/aws/amazon-ec2-hpc8a-instances-powered-by-5th-gen-amd-epyc-processors-are-now-available); [AWS What's New 2026-03](https://aws.amazon.com/about-aws/whats-new/2026/03/amazon-ec2-hpc8a-additional-regions)).
  - **42% greater memory bandwidth** (vs Hpc7a, AWS claim) ([AWS](https://aws.amazon.com/ec2/instance-types/c8a)).
  - Price **about $7.92/hr (Ohio), $8.50 (Stockholm), $10.23 (Tokyo)** per third-party aggregator data ([Sparecores](https://sparecores.com/server/aws/hpc8a.96xlarge)). This is not AWS's own price list.
- **Zen 5 SIMD:** Zen 5 is AMD's first core with **full-width 512-bit datapaths**. It does **two 512-bit FMAs per cycle (64 FP32 FLOP/cycle)** and two 512-bit loads per cycle ([Chips and Cheese](https://old.chipsandcheese.com/?p=35152); [AMD Hot Chips 2024](https://www.hc2024.hotchips.org/assets/program/conference/day2/24_HC2024.AMD.Cohen.Subramony.final.pdf)). Turin server parts have the full 512-bit path, vs Zen 4's double-pumped 256-bit ([The Register](https://www.theregister.com/2024/10/10/amd_epyc_turin/); [AMD blog](https://www.amd.com/en/blogs/2026/understanding-avx-512---validating-usage-on-amd-epyc-.html)). Phoronix measured 1.12x for 512-bit vs 256-bit datapath mode on EPYC 9755 across its suite ([Phoronix](https://www.phoronix.com/review/amd-epyc-9755-avx512/7)).
- **C8g** (Graviton4): c8g.48xlarge has 192 vCPU, 384 GiB, 2.7 GHz, **$7.657/hr on-demand, $2.841/hr spot** (Vantage, 2026-12-08) ([Vantage c8g.48xlarge](https://instances.vantage.sh/aws/ec2/c8g.48xlarge)).
- **Graviton generations** ([AWS Graviton Getting Started](https://github.com/aws/aws-graviton-getting-started/blob/main/README.md)):

  | Generation | Core | Clock | SIMD | Memory | Cores |
  |---|---|---|---|---|---|
  | Graviton3 | Neoverse V1 | 2.6 GHz | 4×128 NEON / 2×256-bit SVE | 8× DDR5 | 64 |
  | Graviton4 | Neoverse V2 | 2.8 GHz (2.7 at 48xl) | 4×128-bit NEON/SVE, SVE2 | 12× DDR5 per socket | 96 per socket; 48xlarge is 2-socket / 192 cores |
  | Graviton5 | Neoverse V3 | 3.3 GHz | 4×128-bit NEON/SVE | 12× DDR5 | 192 |

- **Graviton4 microarchitecture** ([Chips and Cheese](https://chipsandcheese.com/p/arms-neoverse-v2-in-awss-graviton-4)):
  - Four 128-bit FP/vector pipes that match Zen 4's FMA rate per cycle.
  - 64 KB L1D (3×128-bit loads/cycle), 2 MB L2, 36 MB L3.
  - 12-channel DDR5-5600 per socket; local DRAM latency 114 ns.
  - **Remote-socket latency >250 ns and cross-socket bandwidth only about 77 GB/s.**
  - AnandTech confirms V1 used 2×256-bit SVE pipes and V2 moved to 4×128-bit ([AnandTech](https://www.anandtech.com/show/17575)).
- **Graviton5:** 192 Neoverse V3 cores on 3 nm, 5x larger L3, up to 33% lower inter-core latency ([The Register](https://www.theregister.com/2025/12/04/amazon_graviton_5/); [About Amazon](https://aboutamazon.com/news/aws/aws-graviton-5-cpu-amazon-ec2)). R9g uses **DDR5-8800** vs 5600 on Graviton4 ([Tom's Hardware](https://www.tomshardware.com/pc-components/cpus/amazon-unveils-192-core-graviton5-cpu-with-massive-180-mb-l3-cache-in-tow-ambitious-server-silicon-challenges-high-end-amd-epyc-and-intel-xeon-in-the-cloud)). C9g/C9gd instances are available ([AWS blog](https://aws.amazon.com/blogs/aws/amazon-ec2-c9g-and-c9gd-instances-powered-by-aws-graviton5-processors-are-now-available/)).

### Inferences
- **[estimate] Price per physical core-hour (on-demand, 2026-12-08):**

  | Instance | Price/hr | Physical cores | $/core-hr |
  |---|---|---|---|
  | c8g.48xlarge | $7.657 | 192 | $0.040 |
  | hpc8a.96xlarge | $7.92 (Ohio, third-party) | 192 | $0.041 |
  | c8a.48xlarge | $10.346 | 192 | $0.054 |
  | c8i.48xlarge | $8.996 | 96 (assuming 2 vCPU per core) | $0.094 |

- **[estimate] Peak FP32 per instance:**
  - c8a (192 Zen 5 cores × 64 FLOP/cycle × an assumed 3.5–4.5 GHz all-core): **about 43–55 TFLOPS**.
  - c8g (192 × 4 pipes × 4 lanes × 2 × 2.7 GHz): **about 16.6 TFLOPS**.

  FP64 is half of each. Per FP32 peak flop, hpc8a/c8a are about 2.5–3x better per dollar than c8g. They are still about 10x worse than g6e/g7e (Q1), so CPUs are for portability and FP64, not for raw kernel throughput.
- **Intel AMX** (FP16/BF16/INT8 tiles) is not directly useful for FP32/FP64 influence coefficients. It could only help a BF16-split emulation scheme. Rely on AVX-512 FP32/FP64 on Intel.
- **NUMA.** c8g.48xlarge (2-socket Graviton4) and other large sizes have strong NUMA penalties. Use first-touch initialization in the same OpenMP schedule as the compute loops, pin threads (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`), and partition the panel/target sets per socket.

### Gaps
- Absolute measured STREAM bandwidth (GB/s) for c8i, c8a, hpc8a, c8g and c9g was not found. Only AWS relative claims were found; the hpc8a deep-dive blog body did not load.
- Granite Rapids per-core FMA count (2×512-bit) and AVX-512 all-core clocks were not verified.
- C9g sizes and prices, Graviton5 SVE2 details, and hpc7g/hpc7a prices were not retrieved.

---

## Q4. One CPU codebase at peak on x86 (AVX2/AVX-512) and Arm (NEON/SVE/SVE2): dispatch, math libraries, compilers, threading, BLAS

### Takeaway
Write the hot kernels once against **Google Highway** using `HWY_EXPORT`/`HWY_DYNAMIC_DISPATCH`. It compiles per-target variants (AVX2, AVX3/AVX-512, AVX3_ZEN4, AVX3_SPR, AVX10_2, NEON, NEON_BF16, SVE, SVE2, SVE_256, SVE2_128) and picks one at runtime. Pair it with a vector math library that has known ULP bounds (SLEEF 1.0/3.5-ULP, or Highway contrib/math) for log/atan2. Alternatives: compiler function multiversioning (`target_clones`, which works on both x86 levels and AArch64 sve/sve2) for simple auto-vectorized loops, or ISPC.

### Cited Findings
- **Highway** ([Highway README](https://github.com/google/highway)):
  - Targets: x86 SSE2…AVX2, AVX3, AVX3_DL, AVX3_ZEN4, AVX3_SPR, AVX10_2; Arm NEON, NEON_BF16, SVE, SVE2, SVE_256, SVE2_128; RVV; WASM; and more.
  - `foreach_target.h` recompiles a module per target. `HWY_EXPORT` builds a function-pointer table and `HWY_DYNAMIC_DISPATCH` calls the best entry. The first call pays CPU detection, which can be avoided by calling `hwy::GetChosenTarget().Update(...)` up front.
  - contrib/math has 16 functions, "mostly trigonometry".
  - Used by NumPy, Chromium, Firefox, libjxl and others. Claims "5–10x" typical speedups.
- **SVE_256 vs SVE2_128** targets map directly to Graviton3 (2×256-bit SVE) vs Graviton4/5 (4×128-bit SVE2) ([Graviton guide](https://github.com/aws/aws-graviton-getting-started/blob/main/README.md); [Highway](https://github.com/google/highway)).
- **SLEEF** offers 1-ULP and 3.5-ULP variants for most functions (3.5-ULP is faster), MPFR-validated, with performance "comparable to Intel SVML". glibc's libmvec (derived from SVML) has 4-ULP bounds ([SLEEF paper, arXiv 2001.09258](https://arxiv.org/pdf/2001.09258)).
- **GCC function multiversioning** supports AArch64 with ACLE version strings, e.g. `target_clones("sve","sve2")` ([GCC manual](https://gcc.gnu.org/onlinedocs/gcc/Function-Multiversioning.html)). GCC 12 added `arch=x86-64-v2/v3/v4` levels and Clang 18 added them too; x86 dispatch uses GNU ifuncs ([MaskRay](https://maskray.me/blog/2023-02-05-function-multi-versioning)). Arm's 2025 LLVM talk covers runtime-dispatched FMV on AArch64 ([LLVM 2025 slides](https://www.llvm.org/devmtg/2025-04/slides/technical_talk/lamprineas_function_multi-versioning.pdf)).
- **Graviton guidance:** use `-mcpu=neoverse-512tvb` for Graviton3/4/5 and consult **HWCAPS** for runtime SIMD selection ([Graviton guide](https://github.com/aws/aws-graviton-getting-started/blob/main/README.md)).
- **ISPC** has runtime ISA detection mapping to targets such as `avx512skx_x16` and `neon_i32x4` (from ISPC source, [gitverse mirror v1.28.1](https://gitverse.ru/redgpu/ispc/tag/v1.28.1/src/ispc.cpp)). A non-peer-reviewed 2024 student study found ISPC vs hand intrinsics in llama.cpp "inconclusive" to slightly slower ([U. Rochester report](https://www.cs.rochester.edu/~sree/courses/csc-290-571/fall-2024/static/final-reports/MLS_ProjectReport-2.pdf)).

### Inferences
- **Recommended CPU kernel stack:**
  1. Highway for the P2P/panel-influence loops: SoA panel data and a target-block × source-block register tile, e.g. 4 targets × 1 vector of sources.
  2. Highway's own math or SLEEF for `log`/`atan2`. Prefer `rsqrt` estimate plus one Newton step in FP32 where 2^-22 relative accuracy suffices.
  3. OpenMP `parallel for schedule(static)` over target blocks, plus first-touch.
  4. Vendor BLAS/LAPACK for dense algebra, selected at build time: MKL or OpenBLAS on Intel; AOCL-BLIS/libFLAME or OpenBLAS on AMD; ArmPL or OpenBLAS on Graviton. MKL's performance on AMD is historically uneven; not verified here.
- **Compilers.** Highway makes code quality less compiler-dependent. Recent GCC/Clang are the portable default. icpx/AOCC/ACfL are optional. Their auto-vectorization of `log`/`atan2` loops (via SVML, AMD libm, ArmPL libamath) could rival SLEEF, but this was **not verified** here.
- **Threading.** OpenMP is the lowest-friction choice and is available on all three platforms (on macOS through Homebrew libomp, see Q5). TBB helps with irregular FMM task graphs. std::thread is too low-level. (Inference; not benchmarked.)

### Gaps
- I did not fetch the documentation for xsimd, SIMDe, or Highway's contrib/math function list and ULP accuracy (whether Atan2 and Log are present).
- No head-to-head benchmarks were found for compilers (GCC vs Clang vs icpx vs AOCC vs ACfL) or BLAS libraries (MKL vs AOCL vs OpenBLAS vs ArmPL) on c8i/c8a/c8g.
- ArmPL/libamath and SVML ULP and throughput data for atan2/log were not retrieved.

---

## Q5. Apple M4 Max CPU: P/E cores, NEON, SME/SME2, Accelerate, OpenMP

### Takeaway
The M4 Max has 12 P-cores and 4 E-cores with 128-bit NEON. It also has a per-cluster **SME unit** (512-bit streaming vector length) that delivers about 2 TFLOPS FP32 and about 0.5 TFLOPS FP64 outer-product throughput per P-cluster (measured on base M4). Plain streaming-SVE vector ops on that unit are *slower* than NEON. So write N-body/panel kernels in NEON (via Highway) and reach SME only through Accelerate BLAS/LAPACK (dense LU, GEMM). OpenMP works with Apple clang plus Homebrew libomp.

### Cited Findings
- **M4 Max:** up to 16 CPU cores (12P + 4E), up to a 40-core GPU, **up to 546 GB/s**, up to 128 GB unified memory. Apple claims CPU up to 2.2x and GPU up to 1.9x vs M1 Max ([Apple Newsroom, 2024-10](https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/)).
- **SME on M4** ([tzakharko, m4-sme-exploration](https://raw.githubusercontent.com/tzakharko/m4-sme-exploration/main/reports/01-sme-overview.md)):
  - **SVL = 512 bits**, with one SME block per CPU cluster (P-cluster block shared by its P-cores, plus a smaller E-cluster block).
  - The P-cluster SME sustains **about 2 TFLOPS FP32** on outer products.
  - Base streaming-SVE `FMLA` reaches only **about 31 GFLOPS FP32**, and the ZA-accumulating `FMLA` about 250 GFLOPS.
  - Peak chip throughput needs both P and E clusters.
- **SME FP64:** FP64 `FMOPA` is about **502 GFLOPS vs about 2010 for FP32 (1/4)**. SVE instructions outside streaming mode raise **EXC_BAD_INSTRUCTION** on M4 ([Jena SME microbenchmarks](https://scalable.uni-jena.de/opt/sme/micro.html)). An SC-W 2024 paper reports M4 SME is FP32-centric at **>2.3 FP32 TFLOPS** ([SC-W 2024](https://conferences.computer.org/sc-wpub/pdfs/SC-W2024-6oZmigAQfgJ1GhPL0yE3pS/555400b443/555400b443.pdf)).
- An informal forum measurement on a single M4 P-core: about **111 GFLOPS FP32 with NEON**, 31 with SVE `fmla`, and >2000 with SME `fmopa` ([AnandTech forums](https://forums.anandtech.com/threads/apple-silicon-soc-thread.2587205/post-41211723)). Treat as unverified.
- **Hübner et al. 2025** ("Apple vs. Oranges", KTH; base M1–M4 only) ([arXiv 2502.05317](https://arxiv.org/html/2502.05317v1)):
  - **Base M4** STREAM: CPU 103 GB/s, GPU 100 GB/s, of 120 GB/s theoretical.
  - SGEMM: Accelerate (CPU/AMX) **1.49 TFLOPS**, MPS (GPU) **2.9 TFLOPS** (about 68% of 4.26 TF peak), naive Metal 0.54 TF.
  - CPU and AMX support FP16/FP32/FP64; **GPUs lack native FP64**.
  - The paper has internal inconsistencies in its efficiency figures; one example is M4 GPU at 330 GFLOPS/W vs a stated 2.9 TF at about 20 W.
- **Accelerate BLAS/LAPACK:** define `ACCELERATE_NEW_LAPACK` (and `ACCELERATE_LAPACK_ILP64` for 64-bit ints) before including headers. macOS 13.3 updated to LAPACK 3.9.1 with ILP64; **macOS 26 follows LAPACK 3.12.0** ([Apple BLAS docs](https://developer.apple.com/documentation/accelerate/blas-library.md); [Apple dev forums](https://developer.apple.com/forums/thread/653440)).
- **OpenMP on macOS:** Apple clang supports OpenMP but Apple does not ship `libomp`. Use `-Xpreprocessor -fopenmp` with `-lomp` ([R-project macOS OpenMP](https://mac.r-project.org/openmp/)). Homebrew `libomp` is **keg-only** (current stable 23.1.3), so paths must be explicit; with CMake set `OpenMP_ROOT=$(brew --prefix)/opt/libomp` ([Homebrew libomp](https://formulae.brew.sh/formula/libomp); [CMake discourse](https://discourse.cmake.org/t/how-to-find-openmp-with-clang-on-macos/8860)). Xcode 16.3 (Apple clang 1700+) needs a matching libomp build ([R-project](https://mac.r-project.org/openmp/)).
- **N-body on M1 CPU** ([ShoYamanishi/AppleNumericalComputing](https://github.com/ShoYamanishi/AppleNumericalComputing/blob/main/06_nbody)):
  - **SoA NEON, 4 threads: 2.87 × 10^9 interactions/s**. SoA beats AoS on CPU.
  - Unrolling NEON loops gave no gain.
  - Threading pays off for N ≥ 256.

### Inferences
- **[estimate] CPU-side FP32 kernel throughput.** 12 P-cores × about 100 GFLOPS NEON gives about 1.2 TFLOPS, plus E-cores. That is an order of magnitude below the GPU (Q6). Use the CPU for FP64 work and as a fallback.
- **FP64 dense LU on the M4 Max:** use Accelerate `dgetrf`, which uses AMX/SME. At about 0.5 TF FP64 per SME block, this is the fastest FP64 path on the machine, since the GPU has none. The number of SME blocks on M4 Max (likely more P-clusters than base M4) is unverified.
- **Do not hand-write streaming-SVE kernels for the influence loops.** Streaming `FMLA` is about 3.5x slower than NEON per core, and `smstart`/`smstop` switching has overhead.
- **Threading alternatives.** OpenMP via libomp keeps one code path with Linux. `dispatch_apply` (GCD) is a zero-dependency alternative on macOS (general knowledge, not verified here). Apple's P/E heterogeneity favors `schedule(dynamic, chunk)` or GCD over static schedules (inference).

### Gaps
- No **M4 Max-specific** CPU measurements were found (STREAM, Accelerate DGEMM/SGEMM, SME block count). Hübner et al. tested base chips only.
- **vForce/vDSP** (e.g., `vvatan2f`, `vvlogf`, `vvrsqrtf`) throughput and accuracy were not retrieved.
- An Eigen merge request adds SME2 acceleration for real vector ops ([Eigen MR 3161](https://gitlab.com/libeigen/eigen/-/merge_requests/3161)), and arXiv 2512.21473 covers SME GEMM optimization ([arXiv 2512.21473](https://arxiv.org/html/2512.21473v1)). Neither was read in detail.

---

## Q6. Apple M4 Max GPU: Metal, simdgroups, threadgroup tiling, fast math, MLX, unified memory, measured N-body performance

### Takeaway
The 40-core M4 Max GPU has about 16–18 TFLOPS FP32 (third-party estimates; Apple publishes none), 546 GB/s, and **no FP64**. On Apple GPUs, rsqrt costs about 8 FMA slots, log2/exp2 about 4, and precise division about 30. Fast-vs-precise variants differ by about 2–5x for div/sqrt/sin. A naive one-thread-per-body Metal N-body kernel reached about 37.5 G interactions/s on an 8-core M1. Scaling suggests about 200+ G/s on M4 Max **[estimate]**.

### Cited Findings
- **M4 Max GPU FP32 peak** (third-party, clock-dependent): **16.16 TF** (1.58 GHz, [HMC-Tech](https://hmc-tech.com/gpu/apple-32-core-m4-max-vs-apple-40-core-m4-max)), **17.2 TF** (1.68 GHz, 5120 ALUs, [EatYourBytes](https://www.eatyourbytes.com/applecpu-detail/apple-m4-max-40-core-gpu/)), **18.4 TF** ([flopper.io](https://flopper.io/gpu/apple-m4-max)). Memory is LPDDR5X-8533 at 546 GB/s ([Notebookcheck](https://www.notebookcheck.net/Apple-M4-Max-40-core-GPU-Benchmarks-and-Specs.920457.0.html)).
- **Philip Turner's microbenchmarks** (Apple 7/8 = M1/M2 generation, **not M3/M4**) ([metal-benchmarks](https://github.com/philipturner/metal-benchmarks)). Throughput in cycles per SIMD instruction (lower is better):

  | Instruction | Fast | Precise |
  |---|---|---|
  | FFMA32 | 1 (M1 Max) | — |
  | RSQRT32 | 8 | 8 |
  | RECIP32 | 6 | 10.5 |
  | DIV32 | 6 | up to 30.65 |
  | SQRT32 | 8 | 15 |
  | EXP2/LOG2 | 4 | 4 |
  | SIN32 | 14.3 | 24.4 |

  Per core-cycle: about 128 FP32 FMA lanes, RSQRT 16, EXP2/RECIP 32.

  Other figures from the same source:
  - About **208 KB register file per core** and about **60 KB threadgroup memory**.
  - ALU utilization peaks at **24 SIMDs per core**.
  - `simd_broadcast`/`shuffle_rotate` cost about 2 cycles, but random shuffles cost about 28–32.
  - `simdgroup_matrix` 8×8 FP32 MATMUL takes about 18 cycles.
  - **No native FP64.** Emulated "FP59 (e11m48)" runs at about 1:36 (add), 1:52 (mul) and 1:68 (FMA) of FP32.
  - Advice: prefer spilling over low occupancy, use 16-bit types where possible, avoid random shuffles, use `simdgroup_matrix` for matrix work.
- **Measured N-body (M1, 8-core GPU)** ([ShoYamanishi](https://github.com/ShoYamanishi/AppleNumericalComputing/blob/main/06_nbody)):
  - Metal AoS kernel, one thread per body, no threadgroup tiling: **37.49 × 10^9 interactions/s**, more than 10x the CPU for N ≥ 8K.
  - N = 16K takes about 8 ms per step.
  - Manual unrolling did not help, and an unroll factor of 4 or more caused runtime errors.
  - For reference, the CUDA Handbook reports 25–45 G/s on 4× GK104.
- **Fast math in Metal:** `MTLCompileOptions.mathMode` (safe / relaxed / fast) replaces `fastMathEnabled`; setting `fastMathEnabled=true` maps to `.fast` ([Apple docs, mathMode](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode.md)). Apple says `.fast` is "the default for Intel and AMD devices" ([Apple docs, MTLMathMode.fast](https://developer.apple.com/documentation/metal/mtlmathmode/fast.md)). Older docs stated `fastMathEnabled` defaulted to YES ([Apple dev forums](https://developer.apple.com/forums/thread/118472)).
- **MLX custom Metal kernels** (`mx.fast.metal_kernel`) ([MLX docs](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html)):
  - Default `math_mode` is **"safe"**, with opt-in relaxed/fast.
  - Build each kernel once, because each new kernel creates a JIT-compiled Metal library.
  - Use `simd_sum` per simdgroup before atomics ("much faster than relying purely on atomics").
  - `init_value` and `atomic_outputs` support scatter-add.
  - Reported example speedups: 8x and 40x vs composed ops on M1 Max.
- **GPU vs CPU GEMM on base M4:** MPS SGEMM 2.9 TF vs Accelerate 1.49 TF ([Hübner et al.](https://arxiv.org/html/2502.05317v1)).

### Inferences
- **[estimate] M4 Max N-body ceiling.** Using Turner's per-core rates (128 FMA/clk, 16 rsqrt/clk), a 20-flop interaction (about 17 FMA-class ops + 1 rsqrt) needs about 0.13 + 0.06 ≈ 0.2 core-cycles. At 40 cores × 1.6 GHz that is up to about **3 × 10^11 interactions/s**. Scaling the measured M1 result (8 cores to 40, plus clock) gives about **2.3 × 10^11/s for a naive kernel**. Both numbers are rough; M3/M4 core changes are not reflected in Turner's data.
- **Metal kernel design for panel influences:**
  1. One target per thread. Use threadgroup-memory tiling of panels (as in GPU Gems), or broadcast panel data across the 32-wide simdgroup with `simd_broadcast`/`simd_shuffle_rotate`, which is cheap per Turner.
  2. Keep threadgroups at 256–1024 threads to reach about 24 SIMDs per core.
  3. Use `metal::fast::` or `precise::` explicitly per function rather than a global math mode.
  4. Avoid precise division in the inner loop: about 30 vs 6 cycles.
  5. atan2 on Apple GPU has no dedicated cost data; expect it to be several times a log2.
- **Unified memory.** On Apple Silicon a `storageModeShared` MTLBuffer lets CPU (Accelerate LU) and GPU (influence kernel) share the same matrix without copies. The CPU can factor in FP64 while the GPU assembles in FP32. This is standard Metal behavior; the specific doc page was not retrieved.
- **metal-cpp** allows a C++-only codebase (no Objective-C) for the Metal backend. Not verified in this session.

### Gaps
- No **M3/M4-generation** instruction-throughput microbenchmarks (Turner covers M1/M2), and no atan/atan2 cost on Apple GPU.
- No measured N-body or GEMM numbers **on M4 Max specifically**.
- The current default `mathMode` for Apple-silicon GPUs is not confirmed.
- The `storageModeShared` / `MTLStorageMode` docs, metal-cpp docs, and WWDC sessions were not retrieved.
- The M5-generation GPU (neural accelerators in GPU cores) was not researched.

---

## Q7. Precision strategy: FP32 compute with compensated or FP64 accumulation, double-single on GPUs without FP64, cost of FP64 per platform

### Takeaway
FP64 costs vary by platform:
- **Cheap:** H100/B200 (FP64 = half of FP32 vector; FP64 tensor equals FP32) and CPUs (half the SIMD lanes).
- **Expensive:** L40S/RTX PRO 6000 (roughly 1:32–1:75 for DGEMM, derived) and B300 (1:64).
- **Absent:** Apple GPU (emulated at 1:36–1:68).

The portable strategy is: FP32 kernel evaluation, accumulation in a compensated or double-word (float-float) accumulator where needed, and FP64 only in the dense solve or refinement. Use emulated-FP64 GEMM (Ozaki-II) on Blackwell, and CPU/Accelerate FP64 on Apple.

### Cited Findings
- **FP64:FP32 ratios:**
  - H100 SXM: FP64 34 / FP32 67, FP64 tensor 67 ([NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100.md)).
  - B300: 1.2 / 75 ([Klockwood](https://glennklockwood.com/garden/processors/B300)).
  - RTX PRO 6000: native FP64 DGEMM is 10–23x below its 37 TF emulated DGEMM ([NVIDIA](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/)).
  - Apple GPU: emulated about 1:36–1:68 ([Turner](https://github.com/philipturner/metal-benchmarks)).
  - Apple SME: FP64 is 1/4 of FP32 ([Jena](https://scalable.uni-jena.de/opt/sme/micro.html)).
- **Double-word (float-float) error bounds:** Joldes, Muller and Popescu (ACM TOMS 2017) give rigorous bounds for double-word add/mul/div ([HAL](https://hal.archives-ouvertes.fr/hal-01351529v3)). DWPlusDW relative error is at most **3u²/(1−4u)** ([slides](https://jncf2017.lip6.fr/files/slides/popescu.pdf)), and DWTimesDW at most **5u²/(1+u)²** (Muller and Rideau, Coq-verified 2022, [HAL](https://hal.archives-ouvertes.fr/hal-02972245v2/file/muller-rideau-hal.pdf)). They advise against "sloppy" double-word add unless the operands have the same sign ([arXiv 2404.05948](https://www.arxiv.org/pdf/2404.05948)).
- **FP32 via tensor cores:** BF16x9 emulation runs 3–4x faster than native FP32 SGEMM on B200 at large sizes ([NVIDIA](https://developer.nvidia.com/blog/boosting-matrix-multiplication-speed-and-flexibility-with-nvidia-cublas-12-9)). **FP64 via Ozaki-II** falls back to native FP64 if the required mantissa bits exceed the limit ([NVIDIA](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/)).
- **Library accuracy:** SLEEF provides 1-ULP or 3.5-ULP functions ([SLEEF](https://arxiv.org/pdf/2001.09258)). CUDA's built-in atan2f had a 2.93-ulp worst case, with 1.62 ulp achievable at the same speed ([NVIDIA forums](https://forums.developer.nvidia.com/t/implementation-of-atan2f-with-improved-accuracy-no-negative-impact-on-performance/244226)).

### Inferences
- **Float-float precision.** With FP32 (u = 2^-24), double-word arithmetic gives about u² ≈ 3.6e-15 relative accuracy, roughly 47 significant bits. The FP32 exponent range remains, which is fine for O(1)-scaled BEM geometry. This is enough for accumulating influence sums and residuals on Apple GPU and L40S/RTX PRO 6000 without native FP64.
- **Where precision matters in BEM:**
  1. Near-singular and self-influence panel integrals. Cancellation in log/atan2 terms for target points close to panel edges needs FP64 or careful formulation (local panel coordinates, relative coordinates computed in FP64 before conversion to FP32).
  2. Accumulation of O(N) contributions per target. Kahan or double-word accumulators are cheap: a few extra flops per add, amortized against the 30–100-flop kernel.
  3. The linear solve. Use FP32 LU plus FP64 iterative refinement, or GMRES with an FP64 residual.

  The far field via FMM tolerates FP32.
- **Per-platform policy:**
  - H100/B200: FP64 is affordable everywhere if desired.
  - L40S/RTX PRO 6000/B300: FP32 kernels plus float-float accumulators, with emulated-FP64 GEMM (RTX PRO 6000) or CPU-side FP64 for refinement.
  - Apple: FP32 GPU kernels plus float-float accumulators, and FP64 LU and refinement on the CPU through Accelerate over shared unified memory.
  - AWS CPUs: FP64 costs only 2x lanes; FP32 kernels plus FP64 accumulation is cheap.

### Gaps
- Flop and instruction counts for double-word algorithms (DWPlusDW, DWTimesDW with FMA) were not retrieved. Typical figures of about 10–20 flops are unverified here.
- No measured float-float vs native-FP64 throughput on L40S, RTX PRO 6000 or Apple GPU was found.
- Accuracy studies specific to BEM influence coefficients in FP32 were not researched; they may be covered by other researchers.

---

## Q8. Benchmark methodology and profiling tools per platform

### Takeaway
Report kernel throughput as source-target **interactions per second** (with a fixed flop-per-interaction convention, e.g. GPU Gems' 20 flops) and as a percentage of FP32 peak. Report mat-vec as a percentage of STREAM bandwidth. Report LU as a percentage of vendor GEMM. Use the vendor profilers on each platform.

### Cited Findings
- **GPU Gems** established the "20 flops per interaction, rsqrt = 1 flop" convention and measured GFLOPS vs N. Performance is not representative below N ≈ 4096 without multi-thread-per-body ([GPU Gems 3](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda)).
- **Apple M-series methods:** Hübner et al. used STREAM (CPU and GPU), SGEMM via Accelerate/MPS/custom shaders, and `powermetrics` for power, while noting its uncertain accuracy ([arXiv 2502.05317](https://arxiv.org/html/2502.05317v1)). ShoYamanishi reports interactions/s and whether the integration step is included, a known source of incomparable numbers ([AppleNumericalComputing](https://github.com/ShoYamanishi/AppleNumericalComputing/blob/main/06_nbody)).
- **CUDA guidance:** the Best Practices Guide has sections on occupancy calculation, register pressure, timing and bandwidth measurement ([CUDA Best Practices TOC](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/contents.html)).
- **AVX-512 datapath testing:** Phoronix compared 512-bit vs 256-bit datapath modes on the same EPYC part (1.12x) ([Phoronix](https://www.phoronix.com/review/amd-epyc-9755-avx512/7)). AMD's blog explains how to validate AVX-512 usage on EPYC ([AMD](https://www.amd.com/en/blogs/2026/understanding-avx-512---validating-usage-on-amd-epyc-.html)).

### Inferences
- **Tools** (standard; not re-verified in this session):
  - NVIDIA: Nsight Compute (per-kernel roofline, SFU/FMA pipe utilization, register/occupancy limits) and Nsight Systems (timeline, CUDA Graph gaps).
  - Linux CPUs: `perf stat`/`perf record`, Intel VTune (x86), AMD uProf (Zen), Arm tools or `perf` with Neoverse PMU events (Graviton). Use `likwid` or STREAM for bandwidth ceilings.
  - Apple: Xcode Instruments (Time Profiler, CPU Counters), Metal System Trace, and Xcode's GPU frame capture or shader profiler for per-line shader costs.
- **Protocol:**
  1. Fix clocks and power mode where possible (AWS instances have fixed SKUs; on a MacBook, use AC power and High Power mode).
  2. Warm up, then report the median of at least 10 runs.
  3. Sweep N from 10^3 to 10^6 targets.
  4. Separate kernel time from data transfer and setup.
  5. Validate accuracy against an FP64 reference on every run (max and RMS relative error), so fast-math changes are caught.
  6. Record compiler, flags, CUDA/driver/Xcode versions and the dispatched SIMD target (Highway exposes it).

### Gaps
- I did not retrieve official documentation pages for Nsight Compute, VTune, uProf, Arm Performix/Streamline, or Instruments/Metal System Trace, or their 2026 feature sets.
- No source gave recommended N-body roofline methodology for SFU-bound kernels.

---

## Q9. Recommended implementation strategy per platform (synthesis)

### Takeaway
Build one C++ core with three compute backends behind a common kernel interface (`evaluate_influence(targets, panels) -> blocks/sums`):
- **CUDA** for NVIDIA.
- **Metal** (metal-cpp or Objective-C++) for Apple GPU.
- **Highway + OpenMP** for all CPUs, including Apple's NEON cores.

Dense linear algebra goes to cuBLAS/cuSOLVER, Accelerate, or MKL/AOCL/ArmPL/OpenBLAS. FP32 kernels with compensated accumulation are the default; FP64 is used where the hardware makes it cheap or where the solve needs it.

### Cited Findings
- The GPU's FP32 throughput advantage over CPUs per dollar on AWS (120 TF at $3.36/hr for g7e.2xlarge vs a 192-core c8a at $10.35/hr) is drawn from [Vantage g7e](https://instances.vantage.sh/aws/ec2/g7e.2xlarge), [NVIDIA RTX PRO 6000](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition.md), [Vantage c8a](https://instances.vantage.sh/aws/ec2/c8a.48xlarge) and [Chips and Cheese Zen 5](https://old.chipsandcheese.com/?p=35152).
- On Apple, GPU SGEMM (MPS 2.9 TF) beats CPU Accelerate (1.49 TF) on base M4, and the GPU has no FP64 ([Hübner et al.](https://arxiv.org/html/2502.05317v1)).
- Highway's runtime dispatch covers every CPU ISA here: AVX2, AVX-512 (Zen 4, SPR), AVX10.2, NEON, SVE, SVE2 ([Highway](https://github.com/google/highway)).
- cuBLAS FP64 and FP32 emulation are available on Blackwell ([NVIDIA Ozaki-II](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/); [NVIDIA BF16x9](https://developer.nvidia.com/blog/boosting-matrix-multiplication-speed-and-flexibility-with-nvidia-cublas-12-9)).

### Inferences
**NVIDIA (AWS g6e/g7e by default; p5/p6-b200 for FP64-heavy or very large dense runs)**
1. Influence kernel: CUDA C++, one or more targets per thread, shared-memory panel tiles, `float4` packing, explicit `rsqrtf`/`__logf`, one atan2 per panel where the formulation allows, `__launch_bounds__`, warp-coherent near/far branching via Morton-sorted targets.
2. Matrix-free path: FMM/treecode with GPU P2P (same kernel) and M2L as batched small GEMMs or direct loops. Consider CUDA Graphs for the many small launches (not researched).
3. Dense path: cuBLAS SGEMM/DGEMM and cuSOLVER getrf. On Blackwell enable BF16x9 (FP32) or Ozaki-II (FP64) emulation and validate accuracy. Use FP32 LU plus FP64 refinement on L40S/RTX PRO 6000.
4. Build: fatbin SASS for sm_80/86/89/90/100/103/120 plus newest PTX, from CUDA 13.x. A separate 12.x build is needed only if pre-Turing GPUs must be supported.
5. Do not target B300/GB300 for FP64.

**AWS CPUs (c8a/hpc8a for throughput per dollar; c8g/c9g for lowest $/core; c8i where AVX-512 + MKL is preferred)**
1. Kernels in Highway with `HWY_DYNAMIC_DISPATCH`. One binary runs AVX2/AVX-512/Zen4/SPR on x86. On Graviton, build an aarch64 binary that dispatches NEON/SVE_256 (G3) / SVE2_128 (G4/G5).
2. Math: SLEEF or Highway math for log/atan2 at 1-ULP or 3.5-ULP, chosen by accuracy tests.
3. Threads: OpenMP with first-touch and `OMP_PROC_BIND=close`. Use NUMA-aware partitioning on 2-socket c8g.48xlarge (remote latency >250 ns).
4. BLAS/LAPACK selected at configure time: MKL (Intel), AOCL (AMD), ArmPL (Graviton), OpenBLAS (fallback everywhere).
5. Prefer hpc8a or c8a for SIMD-heavy kernels; check the hpc8a region list.

**Apple M4 Max**
1. GPU kernel in Metal (metal-cpp for C++), following the same design as CUDA. Use threadgroup or simdgroup-broadcast tiling and explicit `fast::` functions where accuracy allows. Avoid precise division in the inner loop. Use float-float accumulators (no FP64). MLX's Metal kernels are a good reference for simdgroup-reduction patterns.
2. CPU: the same Highway kernels with the NEON target. Use OpenMP via Homebrew libomp (or GCD) with dynamic scheduling across P/E cores. Do not hand-write SME/streaming-SVE kernels.
3. Dense solve: Accelerate (`ACCELERATE_NEW_LAPACK`, ILP64) `sgetrf`/`dgetrf`, which uses AMX/SME. Run it on `storageModeShared` buffers so GPU-assembled matrices need no copy. FP64 refinement runs on the CPU.
4. Capacity: 128 GB unified memory allows a dense FP64 N of about 120k in principle **[estimate]**, more than one H100. The trade-off is bandwidth (546 GB/s vs 3.35 TB/s).

**Cross-platform**
- Make precision a template parameter (float, float-float, double) and run an FP64 reference test on every platform in CI.
- Store geometry SoA.
- Keep the kernel interface identical so FMM/treecode drivers are backend-agnostic.

### Gaps
- No direct measurements exist for a BEM panel-influence kernel on any of these platforms. All throughput numbers here are extrapolated from N-body or GEMM data.
- Kokkos/SYCL/OpenMP-offload as single-source alternatives to CUDA + Metal + Highway were not evaluated. Kokkos and SYCL have limited or no Metal backends, which is unverified here.
