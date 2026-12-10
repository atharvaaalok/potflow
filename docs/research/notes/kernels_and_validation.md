# Numerical kernels (influence-coefficient mathematics) and validation cases for a GPU/SIMD 3D potential-flow panel method on unstructured triangle/quad meshes

Scope: constant- and linear-strength source/doublet influence formulas on flat triangles (and quads). Covers robustness on slivers, near-singular points, points on edges, in the panel plane and on the panel itself, and FP32 accuracy. Also covers far-field thresholds, fast transcendentals on CUDA/Metal/SIMD, surface-velocity reconstruction, and a validation suite with reference data. Researched December 2026.

Notation used throughout (it follows PAN AIR/Johnson 1980 and MachLine, the main primary-source code examined):
- Panel T: unit normal **n̂**, vertices **v**_1..**v**_N (counter-clockwise about **n̂**), edge i runs from **v**_i to **v**_{i+1}. Each edge has unit tangent **t̂**_i, in-plane outward normal **ν̂**_i and length L_i.
- Field point **P**. Vertex displacement **d**_i = **v**_i − **P**, distance R_i = |**d**_i|, height h = **n̂**·(**P** − **v**_1).
- Per edge: in-plane perpendicular distance a_i = **d**_i·**ν̂**_i; along-edge coordinates of the end vertices l1_i = **d**_i·**t̂**_i and l2_i = **d**_{i+1}·**t̂**_i = l1_i + L_i; g_i² = a_i² + h².

---

## Q1. Constant-strength doublet on a flat triangle: van Oosterom–Strackee vs Hess–Smith / Newman / Katz–Plotkin / PAN AIR per-edge forms; in-plane, edge and vertex behaviour; sign; self-influence

### Takeaway
The cheapest robust kernel for a triangle is the van Oosterom–Strackee (1983) single-atan2 solid-angle formula. It costs 3 square roots (the vertex distances, which the source and vortex-ring kernels reuse), about 20 flops and **one** atan2. Per-edge forms (Hess–Smith, Katz–Plotkin, VSAERO, PAN AIR/MachLine) cost one atan or atan2 per edge (3 for a triangle, 4 for a quad). Their payoff is that the limit as the point approaches the panel plane comes out naturally. In every form, in-plane, on-edge and at-vertex evaluation produces atan2(0,·) or atan2(0,0) cases. These must be resolved explicitly, especially on Apple GPUs, where fast-math atan2 is *undefined* when either argument is 0.

### Cited Findings
- **van Oosterom & Strackee formula.** For vertex vectors **a**, **b**, **c** taken relative to the observation point, tan(½Ω) = **a**·(**b**×**c**) / (abc + (**a**·**b**)c + (**a**·**c**)b + (**b**·**c**)a). Source: van Oosterom & Strackee, IEEE Trans. Biomed. Eng. BME-30(2):125–126, 1983, doi:10.1109/TBME.1983.325207 — [Wikipedia: Solid angle](https://en.wikipedia.org/wiki/Solid_angle). The original abstract says the analytic expression cuts numerical computation time to about one third of numerical integration — [ISC record of the IEEE paper](https://search.isc.ac/inventory/49/1211372.htm).
- **Sign pitfalls (Wikipedia).** The triple product can be negative depending on vertex winding. When the triple product is positive but the denominator is negative, the arctan result must be increased by π. Using atan2(num, den) handles both — [Wikipedia: Solid angle](https://en.wikipedia.org/wiki/Solid_angle).
- **Production use.** The formula is used in production numerical codes. bfieldtools' `omega()` computes triangle solid angles for arrays of displacement vectors shaped (Neval, Ntri, 3, xyz) and cites van Oosterom & Strackee 1983 — [bfieldtools docs](https://bfieldtools.github.io/generated/bfieldtools.integrals.omega.html).
- **PAN AIR / MachLine per-edge doublet (solid-angle) integral, Johnson 1980 Eqs. (D.41), (G.24).** For each edge, c1 = g² + |h|R1 and c2 = g² + |h|R2. Then S = a(l2·c1 − l1·c2) and C = c1·c2 + a²·l1·l2. The result is hH113 = sign(h)·Σ_edges atan2(S, C). The code comment reads: "No check on the magnitude of h is necessary since we never divide by it." — [MachLine src/panel.f90, `panel_calc_hH113_subsonic`](https://github.com/usuaero/MachLine/blob/main/src/panel.f90). The equations come from F. T. Johnson, NASA CR-3079 (1980), Appendix D — [NASA CR-3079](https://ntrs.nasa.gov/citations/19800015776).
- **MachLine assembles the constant-doublet potential influence directly** as φ_d,μ0 = hH113, i.e. ∫ h/R³ dS (Johnson Eq. D.30, "equivalent to Ehlers Eq. 5.17") — [MachLine panel.f90, `panel_assemble_phi_d_M_space`](https://github.com/usuaero/MachLine/blob/main/src/panel.f90).
- **VSAERO per-side doublet formula (Maskew, NASA CR-4023).** Each side contributes C_i = tan⁻¹(RNUM/DNOM), with:
  - RNUM = SM·PN·(B·PA − A·PB) and DNOM = PA·PB + PN²·A·B·SM²
  - PN = projected height, A = |**a**|, B = |**b**|, PA = PN²·SL + A1·AM, PB = PA − A1·SM, SM = **s**·**m**, SL = **s**·**l**, AM = **a**·**m**, BM = **b**·**m**, A1 = AM·SL − AL·SM
  
  The limits as PN→0 depend on the sign of DNOM (on the edge of the strip: DNOM = 0; within the strip: DNOM < 0; outside: DNOM > 0), and all signs reverse when approaching from below. Maskew writes: "The four arc-tangent functions in this summation can be combined into a single arc tangent; however, extreme care is required to ensure the resultant angle is in the correct quadrant in the range ±2π." — [VSAERO Theory Document, NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884).
- **Newman (1986)**, "Distributions of sources and normal dipoles over a quadrilateral panel," J. Eng. Math. 20(2):113–126, doi:10.1007/bf00042771 — [Scilit record](https://scilit.com/publications/043b3badea861830feec372ed09c9a1d). Secondary lecture notes describe it as a simpler, unified derivation of the constant-doublet and constant-source potentials "based on elementary plane geometry related to the solid angle." It uses four infinite sectors bounded by semi-infinite extensions of adjacent sides — [SNU Computational Marine Hydrodynamics notes (search snippet)](https://ocw.snu.ac.kr/sites/default/files/NOTE/%EC%88%98%EC%B9%98%EC%84%A0%EB%B0%95%EC%9C%A0%EC%B2%B4%EC%97%AD%ED%95%99%28Computational_Marine_Hydrodynamics%29%28%EB%8C%80%ED%95%99%EC%9B%90414_519%29%282019Spring%29%28%EC%84%9C%EC%A0%95%EC%B2%9C190627%29_Chap%28B%29.pdf).
- **Katz & Plotkin quad formulas** are in *Low-Speed Aerodynamics* §10.4.1–10.4.2. A CFD-Online user reports typos in those equations — [CFD-Online thread](https://cfd-online.com/Forums/main/206633-panel-method-velocity-calculation.html). The velocity of a constant-strength doublet panel equals that of a vortex ring on its perimeter (K&P §10.4.3) — [FLOWPanel docs: constant doublet](https://flow.byu.edu/FLOWPanel.jl/dev/elements/constantdoublet/).
- **Hess–Smith per-edge arctan term**, as adapted in FLOWPanel: J_ij = arctan( R_ij|z|(r_i s_ij^(j) − r_j s_ij^(i)) / (r_i r_j R_ij² + z² s_ij^(j) s_ij^(i)) ). It is "intended to be evaluated in the range −π to π". The formulation is singular at panel vertices and edges, so FLOWPanel adds a small user-set offset (`kerneloffset`) — [FLOWPanel docs: constant source](https://flow.byu.edu/FLOWPanel.jl/dev/elements/constantsource/).
- **Wilton-type per-edge primitive.** One version is I_{−3} = −(1/h)·tan⁻¹( h s / (p √(s²+p²+h²)) ), evaluated between the edge end coordinates. It divides by p, the in-plane distance to the edge line. The second term (the excluded disc) is S_n = −α|h|^{n+2}/(n+2), where α is the angle the triangle subtends at the projected point: 2π inside, π on an edge, the interior angle at a vertex — [WiltonInts84.jl notebook (K. Cools)](https://github.com/krcools/WiltonInts84.jl/blob/master/docs/notebooks/Wilton_integrals_up_to_arbitrary_degree.ipynb).
- **Apple Metal fast-math atan2.** With fast math enabled (the default), `atan2(y, x)` is implemented as atan(y/x) plus quadrant corrections, "and if x = 0 or y = 0, the result is undefined". In the precise mode atan2 is ≤ 6 ulp — [Metal Shading Language Specification (2026-06-04), Tables 8.1–8.2](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).

### Inferences
- **Recommended FP32 form of van Oosterom.** Never form **a**·(**b**×**c**) from three long vectors. Use the identity **a**·(**b**×**c**) = **a**·((**b**−**a**)×(**c**−**a**)) = **a**·**N**, where **N** = (**v**₂−**v**₁)×(**v**₃−**v**₁) = 2A·**n̂** is precomputed per panel. The numerator then becomes −2A·h, with h = **n̂**·(**P**−**v**₁) (verified algebraically: a·(a×b) = a·(c×a) = 0). This gives
  **Ω_signed = 2·atan2(2A·h, D)**, D = R₁R₂R₃ + (**d**₁·**d**₂)R₃ + (**d**₁·**d**₃)R₂ + (**d**₂·**d**₃)R₁,
  which equals ∫_T h/R³ dS (PAN AIR's hH113). It is positive on the +**n̂** side.
  - The numerator error drops from ~ε·R³ to ~ε·R·A, so in the far field the relative error of Ω stays O(ε) and does not grow like (R/L)². D has no cancellation for distant points because all its terms are positive.
  - Cost: 9 subtractions for **d**_i, 9 FMAs plus 3 sqrt for R_i (shared with the source and vortex-ring kernels), 9 FMAs for the three dot products, ~7 flops for D, 3 FMAs for h, and **1 atan2** (≈30 flops + 3 sqrt + 1 atan2).
- **Explicit limits to enforce** (they follow from the formula):
  - In-plane points inside T: D < 0 and N = 0, so atan2(±0, D<0) = ±π. The result Ω = ±2π then depends on the *sign of zero*, which fast-math compilers may discard ("no signed zeros" is part of Metal fast math per the MSL spec §1.6.3).
  - In-plane points outside T: D > 0, giving Ω = 0.
  - On an edge: D = N = 0, so atan2(0,0) is undefined; the true one-sided limit is ±π.
  - At a vertex: the one-sided limit is ±(interior angle) (WiltonInts84 α-term above).
  
  Implementation: flag |h| < τ·L_panel. Then set Ω = sign_side·α(P), with α ∈ {2π, π, θ_vertex, 0}, using a cheap in-triangle test on a_i (all a_i > 0 means inside, with outward ν̂ and **d**_i = **v**_i − **P**). Alternatively, avoid placing collocation points on the panel plane at all.
- **Self-influence.** The doublet potential coefficient is ±Ω/(4π), so the on-panel limit is ±1/2 (Ω → ±2π). Which sign applies depends on the side the limit is taken from and on the normal convention: K&P-style internal Dirichlet codes use +1/2 or −1/2 on the diagonal accordingly. Hard-code the diagonal; do not evaluate it with atan2.
- **Per-edge forms.** The PAN AIR/MachLine per-edge atan2(S, C) never divides by h or by p and is well defined for h = 0. It gives 0 for an edge whose line contains P (g = 0 makes S = C = 0, and gfortran's atan2(0,0) returns 0). However, it costs 3 atan2 versus 1, and atan2(0,0) is undefined on Metal fast math. The Wilton-type primitive tan⁻¹(hs/(pR)) is the worst choice for kernels because it has p in the denominator. Katz–Plotkin's quad formula (from memory, not verified here: it uses slopes m = (y₂−y₁)/(x₂−x₁) and divides by z) has divide-by-zero cases for edges parallel to the local y-axis and for in-plane points. Prefer the triangle vector forms above.
- **Quads.** For flat quads, either split into 2 triangles (2 atan2), or sum the per-edge PAN AIR form (4 atan2). Combining the 4 VSAERO arctangents into one is possible but needs quadrant bookkeeping (Maskew's warning above). For non-planar quads, PAN AIR and VSAERO use mean-plane projections; on GPUs, triangulating is simpler.

### Gaps
- The exact equations of Newman (1986) and of Katz & Plotkin Eqs. 10.105–10.116 could not be retrieved; only secondary descriptions were found.
- No published head-to-head FP32 accuracy or timing comparison of the van Oosterom, Hess–Smith and per-edge solid-angle forms was found. The FP32 statements above are derived, not measured.

---

## Q2. Constant-strength source on a flat triangle: closed forms for potential and velocity, robust log/atan forms, removal of cancellation, in-plane points beyond the panel

### Takeaway
All classical closed forms are the same mathematics: a sum over edges of (in-plane distance) × (log term), minus h × (solid angle). These are Hess–Smith 1967, Newman 1986, Wilton et al. 1984, Graglia 1993, Johnson 1980/PAN AIR, Nintcheu Fata 2009 and VSAERO. The velocity (gradient) reuses *the same three logs and the same solid angle*:
- in-plane part = −Σ ν̂_i·F_i
- normal part = −Ω·n̂

So one triangle-pair evaluation of potential plus velocity for a constant source costs 3 logs + 1 atan2 + 3 sqrt. The naive Hess–Smith log ln((r₁+r₂+d)/(r₁+r₂−d)) suffers catastrophic cancellation near the edge line and loses relative accuracy in the far field. PAN AIR's three-branch form fixes the first problem, and a log1p rewrite fixes the second.

### Cited Findings
- **Hess–Smith polygon source formula** (FLOWPanel adaptation of Hess & Smith 1967, "Calculation of potential flow about arbitrary bodies"):
  - φ = −(σ/4π)·Σ_{edges ij} [R_ij Q_ij + |z| J_ij], with Q_ij = ln((r_i + r_j + d_ij)/(r_i + r_j − d_ij)).
  - Velocities: U_x = −(σ/4π)ΣS_ij Q_ij, U_y = (σ/4π)ΣC_ij Q_ij, U_z = sgn(z)(σ/4π)(Δθ − ΣJ_ij), where Δθ = 2π if the projection lies inside the polygon and 0 otherwise.
  - Hess & Smith recommend U_z(0,0,0) = +σ/2 at the panel itself.
  - FLOWPanel instead offsets control points along the normal and adds an epsilon to the Q denominator to avoid vertex/edge singularities.
  
  — [FLOWPanel docs: constant source](https://flow.byu.edu/FLOWPanel.jl/dev/elements/constantsource/)
- **PAN AIR / MachLine robust log (Johnson 1980 Eq. D.60).** F111 = ∫_edge dl/R:
  - If l1 and l2 have opposite signs (the foot of the perpendicular lies within the edge): F111 = ln((R1 − l1)(R2 + l2)/g²).
  - Otherwise (the "unified form"): F111 = sign(l1)·ln((R2 + |l2|)/(R1 + |l1|)).
  - MachLine prints a warning when g < 1e-12 (point collinear with the edge) or min(R) < 1e-12 (point on the perimeter).
  
  — [MachLine panel.f90, `panel_calc_basic_F_integrals_subsonic`](https://github.com/usuaero/MachLine/blob/main/src/panel.f90). Johnson's rationale: "we have used three different (but equal) expressions for the evaluation of F(1,1,1) in order to avoid possible round off problems from cancellation of negative and positive numbers in the argument of the natural logarithm." — [NASA CR-3079, App. D](https://ntrs.nasa.gov/citations/19800015776)
- **Source potential and velocity from the same quantities (MachLine/PAN AIR, incompressible r = s = rs = 1).**
  - H111 = ∫_T dS/R = Σ_i a_i F111_i − h·hH113.
  - H213 = −Σ ν_ξ,i F111_i and H123 = −Σ ν_η,i F111_i.
  - Constant-source potential influence ∝ H111. Velocity influence ∝ (H213, H123, −hH113) in local panel axes, then rotated to global coordinates.
  
  — [MachLine panel.f90, `panel_calc_remaining_integrals`, `panel_assemble_phi_s_S_space`, `panel_assemble_v_s_S_space`](https://github.com/usuaero/MachLine/blob/main/src/panel.f90)
- **VSAERO source, per side.** B_i = A1·GL − PN·C_i, with GL = (1/s)·ln((A + B + s)/(A + B − s)). "A second LOG term arises in the above integral but its total contribution from all sides of a closed polygon cancels exactly." — [VSAERO Theory Document, NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884)
- **Wilton et al. (1984)**, "Potential integrals for uniform and linear source distributions on polygonal and polyhedral domains," IEEE TAP 32(3):276–281. **Graglia (1993)**, "On the numerical integration of the linear shape functions times the 3-D Green's function or its gradient on a plane triangle," IEEE TAP 41(10):1448–1455. Both are the electromagnetics-side references for these closed forms — [WiltonInts84.jl notebook references](https://github.com/krcools/WiltonInts84.jl/blob/master/docs/notebooks/Wilton_integrals_up_to_arbitrary_degree.ipynb). The log primitive is L₋₁ = log(t + √(1+t²)) = asinh(t) — [same notebook](https://github.com/krcools/WiltonInts84.jl/blob/master/docs/notebooks/Wilton_integrals_up_to_arbitrary_degree.ipynb).
- **Wilton, Rivero, Johnson & Vipiana (2020, IEEE Access)**, "Evaluation of Static Potential Integrals on Triangular Domains," revisits the 1984 results for constant and linear sub-triangle sources "with more robust evaluation" — [Politecnico di Torino IRIS (search abstract)](https://iris.polito.it/bitstream/11583/2876839/1/09099568.pdf).
- **Nintcheu Fata (2009)**, IJNME 78(1):32–47, gives exact expressions for *all* surface potentials (including singular and hypersingular ones) for piecewise-linear shape functions on a flat triangle, for an arbitrary source point, as analytic expressions over the triangle's edges. Constant-element formulas follow directly — [OSTI 952513](https://www.osti.gov/biblio/952513); [ORNL record](https://www.ornl.gov/publication/explicit-expressions-3d-boundary-integrals-potential-theory).

### Inferences
- **Identity (verified by direct algebra with l2 − l1 = d and R_k² = l_k² + g²):**
  (r₁ + r₂ + d)/(r₁ + r₂ − d) = (R2 + l2)/(R1 + l1) = (R1 − l1)(R2 + l2)/g².
  So the Hess–Smith Q, Newman's log, VSAERO's GL·s and PAN AIR's F111 are all the same quantity. Choose the form by FP behaviour:
  - Hess–Smith form: r₁ + r₂ − d → O(g²/L) is computed as a difference of O(L) numbers, so near the edge line the relative error is ~ε·L²/g². In FP32 (ε ≈ 6e-8) it reaches ~6e-2 at g/L = 1e-3. Avoid it.
  - PAN AIR branch form: every factor is a sum of positive numbers, so there is no cancellation near edges.
- **Far-field fix with log1p (derived here; verify numerically).** For a distant point, both branches compute ln(1 + O(L/R)), so the log loses ~log₁₀(R/L) digits. Cancellation-free arguments:
  - Same-sign branch: (R2+|l2|) − (R1+|l1|) = ±L_i·[1 + (|l1|+|l2|)/(R1+R2)], using R2 − R1 = (l2² − l1²)/(R1+R2) and |l2| − |l1| = ±L_i. So F111 = sign(l1)·log1p( ±L_i[1 + (|l1|+|l2|)/(R1+R2)] / (R1+|l1|) ).
  - Opposite-sign branch: (R1+|l1|)(R2+|l2|) − g² = (l1²l2² + g²(l1²+l2²))/(R1R2+g²) + R1|l2| + R2|l1| + |l1||l2|, all positive terms. So F111 = log1p(that / g²).
  - Cost: same as ln plus about 6 flops and 1 division.
- **Numerical verification (FP64, this research).** The following were checked against brute-force midpoint quadrature (200×200 sub-triangles) at 4 field points: above, below, beyond the edge, and near the plane outside the panel. All agree to ~1e-5, the quadrature-limited level:
  - F111 (Hess–Smith form) = PAN AIR branch form = both log1p forms, to 1e-9;
  - Ω = 2·atan2(2A·h, D) = ∫h/R³ dS;
  - H111 = Σ a_i F_i − hΩ = ∫dS/R;
  - ∇_P∫dS/R = −Σ_i ν̂_i F_i − Ω n̂.

- **Remaining far-field cancellation.** H111 = Σ a_i F_i − hΩ still sums O(L) terms to an O(A/R) result, so FP32 relative error grows ~ε·R/L (about 6e-5 at R/L = 1000). This is acceptable, but it is a second reason to switch to multipole approximations beyond R/L ≈ 5–20 (Q5).
- **In-plane points outside the panel (h = 0, P beyond T).** The source potential is just Σ a_i F_i, which is finite and smooth. The normal velocity is 0 (Ω = 0). The in-plane velocity has log singularities only on the edge lines *within* the segment (g → 0 with l1 < 0 < l2). On an edge-line extension, both l have the same sign and F is finite.
- **Self-panel (P = centroid).** Ω = ±2π gives normal velocity ±σ/2. In-plane velocity = −Σ ν̂_i F_i, which is not zero for non-equilateral triangles; this "in-plane self-induced" term matters for tangential velocity in source-based formulations.
- **Op count, constant source potential + velocity**, sharing R_i and Ω with the doublet kernel. Per edge: a_i, l1_i (2 dot products), g² (2), branch select, 1 log (or log1p), 1 division, ~8 flops. In total ≈ 60 flops + 3 log + 3 div on top of the shared ≈ 30 flops + 3 sqrt + 1 atan2. Velocity adds 12 FMAs.

### Gaps
- The full text of Wilton et al. 2020 (IEEE Access) could not be retrieved (HTTP 403), so its specific "robust evaluation" rewrites are not catalogued here.
- No primary source for Suh (2000, J. Eng. Math., Biot–Savart integral evaluation) was retrieved.
- No source was found that quantifies the FP32 error of these forms. The cancellation analysis above is derived.

---

## Q3. Linearly varying doublet/source on triangles (higher-order option): closed forms and costs

### Takeaway
On flat triangles, linear-strength sources and linear (even quadratic) doublets cost almost nothing beyond the constant-strength kernel *for potentials*. PAN AIR/MachLine recursions express the higher moments (H213, H123, H313, H223, H133, ...) as weighted sums of the same three edge logs F111 and the solid angle hH113. Velocity influences of linear distributions need a few more edge integrals (F113, F123, F133), built from rational vertex terms E(M,N,K) = x^{M−1}y^{N−1}/R^K. These add divisions and FMAs but **no new transcendentals**.

### Cited Findings
- **MachLine recursions (Johnson 1980 App. D.3 via PAN AIR):**
  - H111 = Σ a F111 − h·hH113, H213 = −Σ ν_ξ F111, H123 = −Σ ν_η F111.
  - Quadratic doublet (order 2): H313 = H111 − Σ ν_ξ F211, H223 = −Σ ν_ξ F121, H133 = H111 − Σ ν_η F121, with F121 = a·ν_η·F111 + ν_ξ·ΔR and F211 = a·ν_ξ·F111 − ν_η·ΔR, where ΔR = R2 − R1.
  - Linear-doublet potential influences: (hH113, hH113·x₀ + h·H213, hH113·y₀ + h·H123), mapped to vertex strengths through a precomputed transform T_μ.
  
  — [MachLine panel.f90, `panel_calc_remaining_integrals`, `panel_assemble_phi_d_M_space`](https://github.com/usuaero/MachLine/blob/main/src/panel.f90)
- **MachLine velocity recursions** use E(M,N,K) = d_x^{M−1}·d_y^{N−1}/R^K evaluated at the two edge end vertices (Johnson Eqs. D.61, D.66, D.67), and H recursions (Johnson D.42, D.46–D.48) to get F113, F123, F133, hH115, H125, ... — [MachLine panel.f90, `panel_EMNK`, `panel_calc_F_recursions_for_velocity`, `panel_calc_H_recursions_for_velocity`](https://github.com/usuaero/MachLine/blob/main/src/panel.f90).
- **MachLine overview.** MachLine is a Fortran, MIT-licensed, "subsonic-supersonic, unstructured" panel code. Its build uses `-O2 -fdefault-real-8`, i.e. all reals are double precision — [MachLine GitHub](https://github.com/usuaero/MachLine), [Makefile](https://github.com/usuaero/MachLine/blob/main/Makefile). Journal reference: Goates & Hunsaker, "MachLine: Development of a Dirichlet-Based, Subsonic/Supersonic Panel Method for Unstructured Grids," J. Aircraft 2024, doi:10.2514/1.C037449 — [USU AeroLab journal list](https://aerolab.usu.edu/publications/journal). Dissertation: C. D. Goates, "Development, Implementation, and Optimization of a Modern, Subsonic/Supersonic Panel Method," USU 2023 — [USU DigitalCommons](https://digitalcommons.usu.edu/etd2023/30).
- **Johnson (1980) on cost of higher order.** "The calculation of influence coefficients is the area where some higher order methods would ordinarily be expected to incur substantial penalty. For the present method, this is not the case; primarily because the contributions of higher order terms can be expressed as simple combinations of lower order terms." The near-field flat-panel source calculation is faster than TEA 230 (a first-order code), "although computation of higher order terms requires about 10 more operations." — [NASA CR-3079](https://ntrs.nasa.gov/citations/19800015776)
- **Johnson (1980) Table 1, near-field AIC CPU time on a CDC 6600, flat panels:**
  - Present higher-order method (reformulated code): source 0.91 ms, doublet 1.41 ms.
  - TEA 230 (first order): source 0.94 ms; 14 ms for a linearly varying vortex.
  - The original formulation took 8 ms (source) and 15 ms (doublet). A recursion reformulation alone cut this to 4.2 ms and 6.3 ms.
  
  — [NASA CR-3079, Table 1](https://ntrs.nasa.gov/citations/19800015776)
- **Near-perimeter accuracy.** For points near the panel perimeter (g small relative to panel diameter), Johnson's "Procedure 5" evaluates F(1,1,K) by *backward* recursion. It starts from F(1,1,MXFK+NFK) = 0, with NFK "nominally taken as 16". The aim is to avoid instability of forward recursion — [NASA CR-3079, Eqs. D.68–D.69](https://ntrs.nasa.gov/citations/19800015776).
- **Nintcheu Fata (2009)** gives closed forms for piecewise-linear (isoparametric) triangles for all Laplace kernels, including the hypersingular one — [OSTI 952513](https://www.osti.gov/biblio/952513). The companion paper covers linear elasticity (J. Comput. Appl. Math. 235(15):4480–4495) — [OSTI 1023297](https://www.osti.gov/biblio/1023297).
- **Romate (SIAM J. Numer. Anal. 27:529–542, 1990).** A local truncation error of O(Δ³) for the potential integrals needs a linear source distribution, a quadratic dipole distribution and a quadratic surface approximation. The same approximations give O(Δ²) for the velocity integrals — [SIAM abstract](https://epubs.siam.org/doi/10.1137/0727033) (abstract only, via search).

### Inferences
- **Incremental cost of linear over constant, for potential.** Two extra weighted edge sums (6 FMAs each) plus a 3×3 strength transform per panel, which can be folded into the precomputed T matrix. That is under 10% extra flops and zero extra transcendentals. For velocity: about 3 E-evaluations per edge (powers and 1/R³, which can come from rsqrt³), plus ~30–40 flops per edge.
- **Accuracy trade-off.** Per Romate, flat panels with constant strength cannot reach the higher local truncation orders. Linear doublets on flat triangles still give a *continuous* doublet sheet. That removes the vortex-ring edge singularities in near-field velocity and allows direct surface-velocity evaluation (Q8). That is the main practical gain on unstructured meshes.
- **Matrix shape.** Vertex-based strengths make each panel's influence a 3-entry scatter into vertex columns. On GPUs, either assemble with atomics or use a vertex-centric gather (loop over panels adjacent to each vertex). For matrix-free matvecs, accumulate panel-wise into a per-panel "effective" strength first.

### Gaps
- No published operation counts or FP32 behaviour were found for the linear-velocity recursions (F113/F123/F133). Their division by g² and by (s·ν_ξ² + r·ν_η²) suggests trouble near edge lines that needs testing.
- The Goates dissertation PDF could not be retrieved (HTTP 403), so MachLine's measured costs and convergence of constant vs linear distributions are not captured here.

---

## Q4. Velocity of doublet panels = vortex ring (Biot–Savart segments): robust segment formulas, cores, cost

### Takeaway
The constant-doublet velocity is exactly the Biot–Savart velocity of a closed vortex ring of strength μ around the panel perimeter. The cheapest robust segment formula is VSAERO Eq. (36):
**V = (a×b)(A+B) / (A·B·(A·B + a·b))**
This is singular only on the segment itself, not on its extension, and needs no transcendentals. Per triangle it costs 3 cross products, 3 divisions and ~60–75 flops, and it reuses the 3 vertex distances already computed for the solid angle.

### Cited Findings
- **VSAERO doublet velocity (Maskew, NASA CR-4023).** The doublet panel velocity reduces by Stokes' theorem to a perimeter line integral. Per side, with **a**, **b** the vectors from the side's end points to P and A = |**a**|, B = |**b**|:
  - Form 1: V = (**a**×**b**)(A+B)(AB − **a**·**b**) / (|**a**×**b**|²·AB). It is singular when P is on the side's line (|**a**×**b**| = 0).
  - Using |**a**×**b**|² = (AB − **a**·**b**)(AB + **a**·**b**), the alternative Eq. (36) is V = (**a**×**b**)(A+B)/(AB(AB + **a**·**b**)). "This becomes singular only when the point, P, lies on the side. The singularity is avoided by applying a finite-core model on the vortex line (the core radius can be set by the user)."
  - In the far field, a point-doublet form is used (Eq. 38): V = AREA·(3·PN·**PJK** − PJK²·**n**)/PJK⁵.
  
  — [VSAERO Theory Document, NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884)
- **BBun (2026) regularised kernel**, for a segment **x**_a→**x**_b with **r**₀ = **x**_b − **x**_a, **r**₁ = **x**_P − **x**_a, **r**₂ = **x**_P − **x**_b:
  q = (1/4π)·(**r**₁×**r**₂)/(|**r**₁×**r**₂|² + δ²|**r**₀|²) · **r**₀·(**r**₁/|**r**₁| − **r**₂/|**r**₂|).
  δ = 0 is the exact kernel (set to zero on the segment axis). δ > 0 is a Rankine-type core.
  - Body rings use the exact kernel, because "the collocation points lie at a distance of order of the panel size from the ring edges, and the exact normal influence is needed."
  - The wake uses δ = r_c|V∞|Δt with r_c = 0.5.
  - When wake-node velocities are computed, every line, including body rings, gets the core. Otherwise nodes near the body reached 36|V∞| and loads fluctuated.
  
  — [Peri, "BBun: an unsteady vortex-ring panel method…", arXiv:2610.20629](https://arxiv.org/abs/2610.20629)
- **Doublet-panel / vortex-ring equivalence** (Katz & Plotkin §10.4.3) — [FLOWPanel docs: constant doublet](https://flow.byu.edu/FLOWPanel.jl/dev/elements/constantdoublet/).

### Inferences
- **FP32 hazard in AB + a·b.** On the segment interior (a·b ≈ −AB) this is a difference of nearly equal numbers. A branch-light fix: when **a**·**b** < 0, use AB + **a**·**b** = |**a**×**b**|²/(AB − **a**·**b**), whose denominator has no cancellation. Otherwise use the direct sum. Near-segment points are inside any core radius anyway, so the remaining loss of |**a**×**b**| precision (first power only) is benign.
- **Core with Eq. (36)'s denominator.** For a branch-free cored version, use BBun's form with |r₁×r₂|² + δ²|r₀|². Its cost is similar: 1 cross, 2 dots, 2 norms (shared), 1 division.
- **Op count per triangle ring.** 3 × (cross 6 FMA + 3 mul, dot 3, A·B 1, denominator 3, (A+B) 1, rcp 1, scale 3) ≈ 60 flops + 3 rcp. The R_i are shared with the solid angle. No transcendentals.
- **Design implication.** A Neumann (velocity) boundary condition with doublet-only (vortex-ring) panels therefore needs **zero transcendental functions per influence**. A Morino/Dirichlet formulation needs 1 atan2 (doublet) + 3 logs (source) per influence. On FP32 GPUs, where atan2 and log dominate instruction count, this is a first-order design trade-off. It must be weighed against the Dirichlet approach's better-conditioned systems and its accuracy on thin or closed bodies (MachLine chose Dirichlet; see the J. Aircraft title above).

### Gaps
- van Garrel's (ECN 2003) widely used cut-off formula could not be retrieved.
- No source quantifying the FP32 error of the vortex-segment formula was found.

---

## Q5. Far-field approximations: point source/doublet/quadrupole vs distance-to-size ratio; thresholds for 1e-4 / 1e-6

### Takeaway
Legacy codes switch to far-field forms at about 5 panel sizes:
- VSAERO: point source/doublet beyond RFF·(SMP+SMQ), with default RFF = 5.
- PAN AIR: monopole + dipole + quadrupole for e = max|Q|/|P| < 1/5, and monopole + dipole only for e < 1/8.

These thresholds target engineering accuracy (~1e-2–1e-3 worst case), **not** 1e-4–1e-6. A rigorous multipole bound gives relative error ≲ (ρ/R)^{p+1}/(1 − ρ/R), where ρ is the max centroid-to-vertex distance. Expanding about the centroid kills the dipole term for constant strength. On that basis, 1e-4 needs R/ρ ≈ 100 (point only), ≈ 22 (with quadrupole) or ≈ 10 (with octupole), and 1e-6 needs ≈ 1000 / 100 / 32. PAN AIR's timings show far-field evaluation is ~10× cheaper than near-field.

### Cited Findings
- **VSAERO criterion.** The far-field formula is used when PJK > RFF·(SMP + SMQ)_K. SMP and SMQ are the panel half-median lengths, and RFF is "the user-defined far-field radius factor which has a default value of 5 in the program. This value was established following initial test cases on a wing and on a wing-body configuration." Using a very large RFF forces the near-field equation everywhere.
  - Far-field doublet: C_JK = PN_JK·AREA_K/PJK³.
  - Far-field source: B_JK = AREA_K/PJK.
  - Far-field doublet velocity: Eq. (38).
  
  — [VSAERO Theory Document, NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884)
- **PAN AIR / Johnson criterion.** With e ≡ max_{Q∈panel}|Q|/|P| (Eq. D.72; Q is panel points relative to the expansion centre, P the field point), "only the first three terms of the binomial expansion are displayed (monopole, dipole, and quadrapole). In practice this expansion is used only when e is less than 1/5. All three terms are used unless e is less than 1/8 in which case only the first two terms are required." — [NASA CR-3079, Eqs. D.70–D.75](https://ntrs.nasa.gov/citations/19800015776)
- **Johnson (1980) Table 2, far/intermediate-field CPU time on CDC 6600, reformulated code, flat panels:**
  - Source: far 0.09 ms, intermediate 0.54 ms.
  - Doublet: far 0.26 ms, intermediate 0.72 ms.
  - Compare the near-field 0.91 ms / 1.41 ms from Table 1.
  
  — [NASA CR-3079, Tables 1–2](https://ntrs.nasa.gov/citations/19800015776)
- **Rigorous 3D multipole truncation bound** (Beatson & Greengard, Theorem 5.2, Eq. 5.17). For charges within radius a of the centre and |P| = r > a: |φ(P) − Σ_{n=0}^{p} Σ_m M_n^m Y_n^m/r^{n+1}| ≤ (A/(r − a))·(a/r)^{p+1}, with A = Σ|q_i| — [Beatson & Greengard, "A short course on fast multipole methods"](https://math.nyu.edu/~greengar/shortcourse_fmm.pdf).
- **Fast winding numbers (Barill et al., SIGGRAPH 2018).** These are Taylor expansions of clustered triangle dipoles, i.e. solid-angle far fields:
  - The authors "saw diminishing returns beyond the second-order expansion".
  - They set β = 2 for triangles (β = 2.3 for points) "to achieve 10⁻³ and 10⁻² root mean squared error for triangles and points respectively".
  - They report up to 1000× speed-ups.
  
  — [Barill et al. 2018 PDF](https://www.dgp.toronto.edu/projects/fast-winding-numbers/fast-winding-numbers-for-soups-and-clouds-siggraph-2018-barill-et-al.pdf). A third-party implementation describes the criterion as "farther than β times the node's diagonal", default β = 2.0 — [FOSSIL guide](https://szaghi.github.io/FOSSIL/guide/advanced/winding-number) (secondary).

### Inferences
- **Relative-error thresholds** from the Beatson–Greengard bound, normalised by the monopole A/R, with ρ = max centroid-to-vertex distance and x = R/ρ (worst-case bounds; typical errors are smaller):

| expansion about centroid (constant strength) | effective p | 1e-3 | 1e-4 | 1e-6 |
|---|---|---|---|---|
| point source / point doublet (first moment = 0 at the centroid) | 1 | x ≈ 32 | x ≈ 100 | x ≈ 1000 |
| + second moment (quadrupole) | 2 | x ≈ 10.3 | x ≈ 22 | x ≈ 100 |
| + third moment | 3 | x ≈ 5.9 | x ≈ 10.3 | x ≈ 32 |
| + fourth moment | 4 | x ≈ 4.2 | x ≈ 6.5 | x ≈ 16 |

  (Thresholds solved numerically from (1/x)^{p+1}/(1 − 1/x) = ε with a root finder.)

  By this bound, PAN AIR's (e < 1/5, p = 2) gives ~(1/5)³/(4/5) ≈ 1e-2 worst case. VSAERO's RFF = 5 with the point form gives about 1e-2 (since ρ ≈ (SMP+SMQ)/√2 or so). Both are consistent with ~1e-3 typical errors, and both would need tightening for 1e-4 / 1e-6 targets. Doublet (1/r²) and velocity kernels converge at the same geometric rate (ρ/R)^{p+1} but with larger constants (about p+2). Budget a 1.5–2× larger x for doublet velocity.
- **Cartesian quadrupole correction for a triangle.** M = (A/12)·Σ_i **e**_i**e**_iᵀ, where **e**_i = **v**_i − centroid (second moment of area about the centroid). Then
  φ_source ≈ −(σ/4π)·[A/R + (3 **r̂**ᵀM**r̂** − tr M)/(2R³)].
  The doublet terms follow by differentiating along **n̂**. M is 6 floats, precomputed per panel. Evaluation is ≈ 20 flops + 1 rsqrt, with no log or atan2.
- **The far-field switch is also an FP32 accuracy device.** The exact source formula loses ~log₁₀(R/L) digits (Q2), so for R/L ≳ 20–50 a quadrupole expansion is both cheaper and *more accurate* in FP32 than the exact formula.
- **Branch strategy for SIMD/GPU.** Sort or tile panels by distance class (e.g. FMM-style near lists), so a warp or SIMD lane group executes one tier uniformly instead of diverging per pair.

### Gaps
- A NASA evaluation of VSAERO reportedly found far-field error to depend on the influence type, the far-field radius and the panel aspect ratio (search snippet only). The report and its numbers were not retrieved.
- No published table of measured relative error vs R/L for triangle source/doublet expansions was found. The table above is bound-based.

---

## Q6. FP32 accuracy: which formulas lose precision, and the rewrites

### Takeaway
In single precision, the dangerous constructs are:
1. ln((r₁+r₂+d)/(r₁+r₂−d)) near edges (catastrophic) and far away (log of a number near 1).
2. **a**·(**b**×**c**) from long vectors.
3. AB + **a**·**b** on vortex segments.
4. Sums of O(L) edge terms that cancel to O(A/R) in the far field.
5. atan2 at exactly-zero arguments under fast math.
6. Absolute coordinates far from the panel.

All have cheap rewrites: PAN AIR's branch logs plus log1p, a numerator from the precomputed normal, the |a×b|²/(AB − a·b) identity, multipole switch-over, explicit in-plane limits, and panel-relative coordinates. The legacy reference codes run in double; MachLine compiles with `-fdefault-real-8`.

### Cited Findings
- **PAN AIR.** Three algebraically equal expressions for F(1,1,1) are used "to avoid possible round off problems from cancellation of negative and positive numbers in the argument of the natural logarithm." — [NASA CR-3079, Eq. D.60](https://ntrs.nasa.gov/citations/19800015776)
- **MachLine works in local panel coordinates.** It evaluates vertex displacements in local scaled coordinates (`d_ls = vertices_ls − P_ls`) and computes all geometry relative to the field point. It is compiled in double precision — [MachLine panel.f90 `panel_calc_basic_geom`](https://github.com/usuaero/MachLine/blob/main/src/panel.f90); [Makefile](https://github.com/usuaero/MachLine/blob/main/Makefile).
- **VSAERO** switched to the Eq. (36) vortex form specifically to remove the singularity on the line extension (|**a**×**b**| = 0) — [NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884).
- **Bempp-cl (Laplace BEM, OpenCL)** assembles in vectorised form "one test triangle with eight trial triangles in single precision, and with four trial triangles in double precision" (AVX). The authors "should hence see up to a factor 2 speed-up between single and double precision assembly." — [Betcke & Scroggs, CiSE 2021](https://www.mscroggs.co.uk/papers/2021-cise.pdf). Bempp-cl operators take a `precision` argument of "single" or "double" — [Bempp-cl docs](https://bempp-cl.readthedocs.io/en/latest/docs/bempp_cl/api/operators/boundary/laplace/index.html).
- A CUDA H-matrix BEM study notes that "the Gauss quadrature accuracy usually does not exceed single-precision accuracy", so single precision is often sufficient for quadrature-based entries — [arXiv:1711.01897 (search snippet)](https://arxiv.org/abs/1711.01897).

### Inferences
- **FP32 rewrite checklist** (all derived in Q1–Q5):
  1. **Edge logs.** PAN AIR branch form plus the log1p arguments (Q2). Never the Hess–Smith (r₁+r₂−d) form.
  2. **Solid angle.** Numerator = 2A·h, with h from the precomputed **n̂** and a panel-local reference point. Denominator D as is.
  3. **Vortex segments.** If **a**·**b** < 0, use |**a**×**b**|²/(AB − **a**·**b**).
  4. **Far field.** Switch to multipoles about the centroid by R/ρ ≈ 10–25 (also faster).
  5. **In-plane / edge / vertex limits.** Set them explicitly from a robust in-triangle classification. Do not rely on signed zeros or on atan2(0,0).
  6. **Coordinates.** Store each panel as (centroid in a scene-local frame) + (vertex offsets from the centroid). Compute **P** − centroid first, then the **d**_i. The binary32 unit roundoff is 2⁻²⁴ ≈ 6e-8, so absolute coordinates of 10 m carry ~0.6 µm quantisation. That is a 6e-4 relative error in the edge vectors of a 1 mm panel. Keep the global frame centred on the body; for very large scenes use double on the host to produce panel-relative FP32 data.
  7. **Accumulation.** Sum the N influences of a matvec row in FP32 with pairwise or tile-wise partial sums (natural in GPU tiling). Use Kahan or FP32 two-sum if the row sum cancels strongly, e.g. a doublet row on a closed body, whose solid angles sum to ±4π or 2π analytically. Watch for **σ** right-hand sides with large freestream terms.
- **Exploit the closed-body identity.** Σ_j Ω_j(P) = −4π, −2π or 0 (depending on convention and whether P is inside, on or outside the surface). This is a free FP32 self-check of the doublet kernel. It can also be used to replace the self-term (Morino-style "diagonal = −Σ off-diagonals" trick), which removes the need for the singular in-plane limit.
- **Solve precision.** A mixed-precision strategy (FP32 kernels and Krylov matvecs, FP64 or compensated residuals) is likely sufficient for Cp to 1e-4. Verify it on the Q9 suite (sphere/ellipsoid errors at ~1e-3 level from discretisation dominate FP32 roundoff until meshes exceed ~10⁵ panels).

### Gaps
- No published systematic study of FP32 vs FP64 for 3D panel influence coefficients (accuracy of Cp, lift) was found. This is a genuine literature gap and should be tested in-house.

---

## Q7. Fast transcendentals on GPU/SIMD (atan2, log, rsqrt), accuracy trade-offs, and published throughput numbers

### Takeaway
- **NVIDIA.** `logf` and `rsqrtf` are cheap and accurate (1 ulp and 2 ulp). `atan2f` (3 ulp) has *no* fast-math intrinsic and is the most expensive per-pair function, so a solid-angle kernel needing one atan2 per pair (van Oosterom) beats per-edge forms needing three.
- **Apple Metal** has no FP64. It defaults to fast math, in which `atan2` is undefined for zero arguments and `log` has 2⁻²¹ absolute error on [0.5, 2]. Use `precise::` or `-fmetal-math-fp32-functions=precise` for the solid-angle atan2, or a custom minimax atan.
- **Throughput.** No published GPU throughput for 3D panel influence kernels was found. The closest anchors are the N-body benchmark (>10 G interactions/s at 20 flops/interaction on a 2007 GPU) and BEM assembly speedups of 19–30× on consumer GPUs.

### Cited Findings
- **CUDA single-precision bounds (max ulp):** atan2f 3, atanf 2, logf 1, rsqrtf 2. sqrtf is 0 ulp, or 1 ulp with `--use_fast_math`.
- **CUDA intrinsics:**
  - `__logf`: 2⁻²¹·⁴¹ absolute error for x ∈ [0.5, 2], otherwise 3 ulp.
  - `__log2f`: 2⁻²² absolute on [0.5, 2], otherwise 2 ulp.
  - `__expf`: 2 + floor(|1.173x|) ulp.
  - `__fdividef`: 2 ulp for |y| ∈ [2⁻¹²⁶, 2¹²⁶].
  - `__frsqrt_rn` and `__fsqrt_rn`: 0 ulp.
- **`--use_fast_math`** replaces x/y→`__fdividef`, logf→`__logf`, log2f→`__log2f`, expf→`__expf`, powf→`__powf`, sinf/cosf/tanf/sincosf, tanhf. It implies `-ftz=true`, `-prec-div=false` and `-fmad=true`. atan2f is **not** in the replacement list.
- Sources for the CUDA items: [CUDA Programming Guide, Mathematical Functions appendix](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html); [Intel LLVM CUDA-vs-OpenCL precision table](https://intel.github.io/llvm/cuda/cuda-vs-opencl-math-builtin-precisions.html).
- **OpenCL minimum accuracy:** atan2 ≤ 6 ulp, atan ≤ 5 ulp, log ≤ 3 ulp, rsqrt ≤ 2 ulp, sqrt ≤ 3 ulp. `native_*` precision is implementation-defined — [Intel LLVM table](https://intel.github.io/llvm/cuda/cuda-vs-opencl-math-builtin-precisions.html).
- **Apple Metal (MSL spec dated 2026-06-04):**
  - "Metal does not support the double, long long, unsigned long long, and long double data types."
  - Fast math is the default (`-fmetal-math-fp32-functions=<fast|precise>`, default fast; `-fmetal-math-mode=<fast|relaxed|safe>`, default fast). Fast mode assumes no NaNs/INFs and no signed zeros, and allows reciprocal, reassociation and contraction.
  - Precise mode (Table 8.1): atan2 ≤ 6 ulp, atan ≤ 5 ulp, log ≤ 4 ulp; rsqrt, sqrt and division are correctly rounded.
  - Fast mode (Table 8.2): atan2(y,x) is atan(y/x) with ±π quadrant fixes, "and if x = 0 or y = 0, the result is undefined". log has ≤ 2⁻²¹ absolute error on [0.5, 2], otherwise ≤ 3 ulp; log2 has ≤ 2⁻²² absolute error, otherwise ≤ 2 ulp. rsqrt ≤ 2 ulp; sqrt(x) is implemented as x·rsqrt(x); 1/x ≤ 1 ulp; x/y ≤ 2.5 ulp.
  
  — [Metal Shading Language Specification PDF](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
- **GPU N-body anchor (GPU Gems 3 ch. 31).** The kernel is counted at 20 flops per body–body interaction (sqrt and division counted as 1 flop each). A GeForce 8800 GTX computes "more than 10 billion interactions per second" at N = 16,384, i.e. >200 GFLOPS. It uses tiled shared-memory broadcast and a softening ε² that removes the j ≠ i branch. The GPU's single-instruction inverse square root is credited for much of the speed-up — [GPU Gems 3, ch. 31](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda).
- **BEM assembly on GPUs.** Börm & Christophersen report a 19–30× speed-up of 3D Laplace/Helmholtz boundary-integral operator setup on two consumer GPUs vs a quad-core CPU — [arXiv:1510.07244](https://arxiv.org/abs/1510.07244). Bempp-cl results:
  - On a Quadro RTX 3000 laptop GPU, dense assembly in single precision was 2× *slower* than CPU (AVX) assembly, due to PCIe transfer of the dense matrix.
  - On-the-fly (matrix-free) GPU matvecs gave "significant speed-ups compared to CPU evaluation".
  - Numba was 5× slower than PoCL OpenCL in single precision.
  
  — [Betcke & Scroggs, CiSE 2021](https://www.mscroggs.co.uk/papers/2021-cise.pdf)
- **2D panel code on K80 + dual-socket CPU.** Adding one K80 gave speedups of 3 (single) and 2.9 (double), with assembly on the GPU and the solve on the CPU — [arXiv:1511.02166 (search snippet)](https://arxiv.org/abs/1511.02166).
- **CPU reference.** BBun (vortex rings, Fortran/OpenBLAS) on a 16-core Ryzen 9 9950X: 9792 panels × 40 steps in 96.2 s on 1 thread and 11.6 s on 16 threads; the LU factorisation took 1.28 s on 16 threads — [arXiv:2610.20629](https://arxiv.org/abs/2610.20629).
- **Historical cost ratio (CDC 6600).** Near-field ~0.9–1.4 ms per AIC vs far-field ~0.09–0.26 ms — [NASA CR-3079](https://ntrs.nasa.gov/citations/19800015776).

### Inferences
- **Per-pair cost estimates** (from Q1–Q4 counts):

| kernel | flops (approx.) | transcendentals and divisions |
|---|---|---|
| constant source + doublet, potential only (Dirichlet/Morino row) | ≈ 100 | 3 sqrt/rsqrt, 3 log, 1 atan2, 3 div |
| plus velocities (source gradient + vortex ring) | ≈ 170 | 3 sqrt/rsqrt, 3 log, 1 atan2, ~6 div |
| doublet-only Neumann (vortex ring) | ≈ 75 | 3 rsqrt, 3 rcp, 0 log/atan2 |
| far-field quadrupole | ≈ 20–30 | 1 rsqrt |

  Relative to the 20-flop N-body interaction, a full near-field panel pair is ~8–15× more expensive, before counting atan2 (a software routine of a few tens of instructions on CUDA, since no intrinsic exists). This is an inference, not a measured number.
- **atan2 replacement.** Ω/2 = atan2(N, D) with N = 2A·h. A branch-light minimax atan on [0,1] with octant reduction (|N| vs |D| swap, sign fixes) costs ~12–16 FMAs + 1 division. At degree 7–9 it reaches ~1e-6 relative accuracy, adequate in FP32. Handle D ≤ 0 explicitly; this is also how to get defined in-plane behaviour on Metal.
- **log.** Prefer `__logf`/fast `log`, but feed it log1p-style arguments (Q2): the absolute-error regime on [0.5, 2] of the fast versions is exactly where ln(1 + small) lives. Alternatively compute log1p(x) as `__logf(1+x)·x/((1+x)−1)` (classic trick), or with a short minimax polynomial for small x.
- **rsqrt.** One rsqrt per vertex gives both 1/R and R = r²·rsqrt(r²). Both the vortex ring and the far-field multipoles need only rsqrt.
- **Memory layout.** Per-panel precomputed data is ~34–40 floats: vertices, n̂, ν̂_i, t̂_i, L_i, 2A, centroid, second moments. Use SoA layout for AVX-512/SVE/NEON lanes. On GPUs, tile panels into shared memory/threadgroup memory as in GPU Gems N-body. Bempp-cl's experience argues for matrix-free or on-device storage over shipping dense matrices across PCIe.

### Gaps
- No peer-reviewed FP32 throughput (influences/s) for 3D source/doublet panel kernels on modern NVIDIA or Apple GPUs was found.
- No Apple M-series panel-method benchmarks were found.

---

## Q8. Surface velocity from the doublet distribution on unstructured meshes (least squares, vertex averaging, sharp edges)

### Takeaway
With constant-strength panels on unstructured triangles, the tangential surface velocity must be reconstructed as the surface gradient of μ (Morino) or computed by direct induced-velocity evaluation. Least-squares (LSQ) reconstruction is exact for linear fields even on curved meshes, unlike Green–Gauss, which is only first order on curved grids. Constrained Hermite-Taylor LSQ has been validated against the analytic ellipsoid. Linear (vertex-based) doublets as in MachLine give the in-panel gradient directly. Stencils must not straddle wake or trailing edges, and pole and degenerate triangles are where errors concentrate.

### Cited Findings
- **Altena (2024, U. Twente thesis), "Surface Gradient Algorithms for Unstructured Grid Panel Methods"** (search abstract only). Green–Gauss reproduces linear functions exactly on flat grids, but "on highly curved grids … they can be approximated with at least first order accuracy". The least-squares method "is able to exactly reconstruct the gradient of linear functions on curved grids" — [U. Twente essay 101339](https://essay.utwente.nl/essays/101339).
- **CPanel (Cal Poly 2015 thesis).** An unstructured constant source/doublet code that computes surface velocities with a **constrained Hermite Taylor least-squares (CHTLS)** formulation. It shows strong agreement with the analytic ellipsoid, vortex-lattice results and CBAERO. Integrated vs Trefftz-plane consistency "is not demonstrated in solutions from CBAERO, suggesting the CHTLS velocity formulation is more accurate than more commonly used vortex core methods." — [Cal Poly DigitalCommons, thesis 1472](https://digitalcommons.calpoly.edu/theses/1472)
- **FLOWPanel** documents Green–Gauss and least-squares panel gradients and notes that "gradient estimation in unstructured meshes is not straightforward due to the lack of consistent connectivity" — [FLOWPanel docs: panel gradients](https://flow.byu.edu/FLOWPanel.jl/dev/geometry/panel-gradient/).
- **BBun** (constant vortex rings, Neumann):
  - The surface velocity has "first-order error … in the chordwise panel size, a nearly uniform speed deficit with an O(h) interior flow".
  - On the sphere, "the maximum error is located at the poles, where the panels degenerate into triangles".
  - Thin sections show "a symmetric suction peak at the trailing edge (Cp ≈ −1 over the last 3% of the chord for t/c = 0.06)".
  - The potential is reconstructed by least squares over panel edges, φ_q − φ_p = ½(V_t,p + V_t,q)·(**x**_q − **x**_p), solved with a few CG iterations.
  
  — [arXiv:2610.20629](https://arxiv.org/abs/2610.20629)
- **MachLine** uses vertex-based (linear) doublet strengths on triangles (`panel_set_doublet_verts`, T_μ transforms) — [MachLine panel.f90](https://github.com/usuaero/MachLine/blob/main/src/panel.f90).
- **Johnson (1980), sphere with random paneling** (81 panels on a half sphere, with large variation in panel size and shape). Higher-order curved panels gave good agreement. Flat constant-strength source panels with the same arrangement gave "velocity magnitudes (V/V∞) that were scattered between 1.2 and 1.7 in the range 85° < θ < 95°", where the exact value is 1.5 — [NASA CR-3079 §6.2.2](https://ntrs.nasa.gov/citations/19800015776).

### Inferences
- **Recommended for constant-μ triangles: weighted LSQ in the tangent plane.**
  - Fit μ(**x**) ≈ μ_p + **g**·(**x** − **x**_p) in the local tangent plane of panel p, over its face neighbours (plus vertex neighbours for robustness).
  - Use inverse-distance weights. Project neighbour centroids onto the tangent plane (or use geodesic unfolding).
  - Enforce the panel's own value exactly (the "constrained" part of CHTLS).
  - Tangential velocity = −**g** (or +, per sign convention) + freestream tangential component + source contribution.
  - Precompute a 2×k pseudo-inverse per panel once per mesh, so the per-solve cost is one small matvec.
- **Vertex averaging** (area- or angle-weighted μ at vertices, then a linear in-panel gradient) is cheaper. It is Green–Gauss-like, so it inherits first-order accuracy on curved meshes.
- **Sharp edges and trailing edges.**
  - Exclude neighbours across wake-shedding edges (μ jumps by the wake strength there) and across feature edges with large dihedral angles. At a feature edge the potential is continuous, but the gradient is direction-dependent and singular (corner-flow exponent).
  - Use one-sided LSQ stencils.
  - Expect O(1) local errors at the edge itself in any constant-panel method. Compare Cp only at panel centroids one or two panels away.
- **Irregular-mesh stress test.** Johnson's randomised sphere is an inexpensive, revealing test for unstructured triangle codes (Q9).

### Gaps
- No quantitative head-to-head comparison of LSQ vs Green–Gauss vs vertex averaging for doublet-gradient velocity on triangle panels (error vs h) was retrieved. The Altena and TUHH studies may contain one, but their full texts were not obtained.

---

## Q9. Validation suite with analytic/reference data and expected convergence rates

### Takeaway
A tiered suite:
1. **Sphere**, with structured, icosphere and randomised meshes: Cp = 1 − (9/4)sin²θ.
2. **Ellipsoids**: exact Cp from α₀-type integrals (Lamb), computable with Carlson R_D.
3. **Thin circular wing and rectangular wings**: lift slope vs AR. Use converged VLM or lifting-surface values as reference; Helmbold is only approximate.
4. **NACA 0015 wing** (McAlister–Takahashi data) and NACA 00xx/44xx wings.
5. **ONERA M6** geometry. Its Cp data are transonic (M = 0.84), so for a linear potential solver it serves only qualitatively or at the M = 0.7 subcritical condition.

Constant-strength flat panels converge at roughly first order in Cp (BBun sphere RMS order ≈ 0.7–0.8). Romate shows that linear-source/quadratic-doublet/curved panels are needed for O(Δ²)–O(Δ³) local truncation errors.

### Cited Findings
- **Sphere.** Cp = 1 − (9/4)sin²θ, θ from the front stagnation point. BBun (constant vortex rings, Neumann) errors:

| panels | max \|Cp − Cp_exact\| | RMS |
|---|---|---|
| 360 | 0.072 | 0.033 |
| 1440 | 0.051 | 0.021 |
| 5760 | 0.032 | 0.012 |

  "The RMS error decreases with an order of about 0.7–0.8 with respect to the panel size; the maximum error is located at the poles, where the panels degenerate into triangles." — [arXiv:2610.20629](https://arxiv.org/abs/2610.20629). Max |V|/V∞ = 1.5 at θ = 90°. Johnson's randomised 81-panel half sphere: flat constant panels scattered V/V∞ between 1.2 and 1.7 near θ = 90°, while the higher-order method agreed well — [NASA CR-3079 §6.2.2](https://ntrs.nasa.gov/citations/19800015776).
- **Triaxial ellipsoid (Lamb; Milne-Thomson)**, as reproduced by Viana et al. 2005, for flow along x past the ellipsoid x²/a² + y²/b² + z²/c² = 1:
  - α₀ = abc ∫₀^∞ dλ / [(a²+λ)·√((a²+λ)(b²+λ)(c²+λ))] (Eq. 17).
  - For the stationary ellipsoid in a uniform stream U along +x: φ = xU[ (abc/(2−α₀))·∫_λ^∞ dλ'/((a²+λ')√(...)) + 1 ] (Eq. 20).
  - The integral is evaluated in terms of incomplete elliptic integrals F(ϕ,k) and E(ϕ,k) (Eqs. 23–26).
  
  — [Viana, Funada, Joseph & Wang, J. Appl. Math. 2005](https://dept.aem.umn.edu/~./faculty/joseph/archive/docs/335_JAM-jan06-2005.pdf)
- **Prolate spheroid (axial flow, length 2, mid radius r).** u/U∞ = (U_max/U∞)·√[(1 − x²)/(1 − x²a²)], with a² = 1 − r², U_max/U∞ = 2/(2 − b) and b = 2[(1 − a²)/a³](atanh(a) − a). The example uses r = 0.2 (5:1) and reports "excellent agreement" — [Symscape ellipsoid example](https://www.symscape.com/examples/panel/potential_flow_ellipsoid.html). A 1980s NASA CR found pressure distributions on ellipsoidal bodies in "excellent agreement with the exact solution" at several angles of attack — [NASA NTRS 19830010394 (search snippet)](https://ntrs.nasa.gov/api/citations/19830010394/downloads/19830010394.pdf).
- **Carlson R_D**, for implementing α₀: R_D(x,y,z) = (3/2)∫₀^∞ dt / [(t+z)·√((t+x)(t+y)(t+z))] — [DLMF §19.16](https://dlmf.nist.gov/19.16).
- **Lift slope.**
  - Helmbold/low-AR form: a = a₀ / ( √(1 + (a₀/(πeAR))²) + a₀/(πeAR) ).
  - Lifting-line form: a = a₀/(1 + a₀/(πeAR)).
  
  — [ERAU lecture note (Hayashibara 2025)](https://eaglepubs.erau.edu/app/uploads/sites/21/2025/06/EQUATION-D-1-4.pdf)
- **BBun lift-slope data:**
  - Rectangular wing, AR 6.576, square tips: an independent planar VLM for the flat plate converges to CLα = 4.36 rad⁻¹. BBun gives 4.36 (NACA 0006) and 4.60 rad⁻¹ (NACA 0015, a +5.5% thickness effect).
  - 2D NACA 0015 (closed TE) inviscid a₀ = 7.05 rad⁻¹, consistent with 2π(1 + 0.77 t/c).
  - Pressure lift with 16 panels per side is ~4% below far-field lift and converges "at first order in the chordwise panel size". The model's limitations table gives a pressure-lift error of "about −130/n % with n panels per side".
  - Data set: McAlister & Takahashi NACA 0015 semispan wing (full-wing AR 6.6, square tip, Re 1–3×10⁶, surface pressures at 12 span stations, 2° ≤ α ≤ 14°).
  
  — [arXiv:2610.20629](https://arxiv.org/abs/2610.20629)
- **Thin circular wing at incidence.** A classical PAN AIR validation case (doublet/analysis network with a doublet wake) — [NASA CR-3079 §6.3.1](https://ntrs.nasa.gov/citations/19800015776).
- **ONERA M6** (NPARC archive):
  - Geometry: ONERA D symmetric section, span 1.1963 m, MAC 0.64607 m, AR 3.8, taper 0.562, LE sweep 30.0°, TE sweep 15.8°, no twist. A zero-thickness-TE modified section is provided.
  - Test 2308: M = 0.8395, α = 3.06°, Re = 11.72×10⁶. Cp at y/b = 0.2, 0.44, 0.65, 0.8, 0.9, 0.95, 0.99, accuracy ±0.02.
  - Tunnel tests also covered M = 0.7, 0.84, 0.88, 0.92, but only the M = 0.84 data are on the page.
  - Reference: Schmitt & Charpin, AGARD AR-138 (1979).
  
  — [NPARC ONERA M6 page](https://www.grc.nasa.gov/www/wind/valid/m6wing/m6wing.html)
- **Convergence theory.**
  - Romate 1990: O(Δ³) truncation for potential integrals and O(Δ²) for velocity integrals need linear source + quadratic dipole + quadratic surface — [SIAM J. Numer. Anal. 27:529](https://epubs.siam.org/doi/10.1137/0727033).
  - Romate 1988 (J. Eng. Math. 22:123–142) gives the companion local error analysis — [bohrium record](https://www.bohrium.com/paper-details/local-error-analysis-in-3-d-panel-methods/812110348617252864-4503).
  - Johnson: flat constant-strength source panels give exact tangential velocities on a 2D cylinder through "fortuitous error cancellation" — [NASA CR-3079 §6.2.1](https://ntrs.nasa.gov/citations/19800015776).
  - A 2D high-order panel paper reports that constant-strength panels converge quadratically in 2D — [arXiv:1705.04116 (search snippet)](https://arxiv.org/abs/1705.04116).
- **Cube / box.** No tabulated potential-flow reference solution was found. Potential theory predicts velocity divergence at sharp convex edges and corners, with an exponent set by the corner angle — [arXiv:2602.18876 (search snippet)](https://arxiv.org/abs/2602.18876).

### Inferences
- **Ellipsoid closed form for code** (derived from Viana Eq. 20 at λ = 0). The surface potential is φ_s = 2Ux/(2 − α₀), so the surface velocity is **V**_s = (2/(2 − α₀))·(**U** − (**U**·**n̂**)**n̂**) and Cp = 1 − (2/(2 − α₀))²·(1 − (**n̂**·**Û**)²) for flow along the a-axis.
  - With Carlson's integral, α₀ = (2/3)·abc·R_D(b², c², a²). β₀ and γ₀ follow by permuting the axes (β₀ = (2/3)abc·R_D(c², a², b²), γ₀ = (2/3)abc·R_D(a², b², c²)), and α₀ + β₀ + γ₀ = 2.
  - For an arbitrary stream direction, superpose: **V**_s = tangential projection of (k_a U_x, k_b U_y, k_c U_z), with k_a = 2/(2 − α₀) and so on.
  - Sphere check: α₀ = 2/3 gives k = 3/2 and Cp = 1 − (9/4)sin²θ ✓.
  - Symscape's prolate form is the special case b = α₀ with a = eccentricity.
  - Numerically verified (FP64): direct quadrature of α₀ for 1:0.5:0.25 gives 0.2247008831, matching the R_D form; α₀+β₀+γ₀ = 2.000000000; Symscape's b for the 5:1 spheroid = (2/3)abc·R_D = 0.1116419396.
  - `scipy.special.elliprd` gives FP64 reference values to ~1e-15.
  - Suggested cases: prolate 5:1 and 10:1 (axial and α = 10° cross flow), oblate 1:0.25, triaxial a:b:c = 1:0.5:0.25. All are smooth and give clean convergence-rate measurements.
- **Lift-slope reference caution.** For AR = 6.576 and a₀ = 2π, Helmbold with e = 1 gives ≈ 4.66 rad⁻¹, vs the converged flat-plate VLM value of 4.36 rad⁻¹ above (≈ 7% higher). Helmbold is thus not a precision reference for rectangular planforms. Use converged VLM/lifting-surface results, plus a thickness correction (the +5.5% for 15% thickness from BBun), or the thin-circular-wing exact solution.
- **Expected rates for the planned solver** (constant-strength flat triangles, centroid collocation):
  - Smooth bodies: Cp error ~O(h^0.7–1) in RMS norms, consistent with BBun.
  - Integrated forces: often closer to O(h) to O(h²), due to error cancellation (assumption; verify).
  - Linear doublets (MachLine-style): expect ~O(h²) for potential and O(h) or better for velocity, per Romate's requirements (inference).
  - Always report max and RMS separately: poles and degenerate triangles dominate the max.
- **Cube.** Use it as a *robustness* test rather than an accuracy test. Check convergence of total potential energy or added-mass coefficients, plus symmetry, finiteness and the solid-angle sum. Do not expect pointwise Cp convergence at edges: in 2D corner-flow theory, velocity ~ r^{π/α−1}, which for a 270° flow angle gives r^{−1/3} (inference).
- **Added-mass coefficients** of the ellipsoid (from α₀, β₀, γ₀) are an excellent integral check, sensitive to the doublet kernel and insensitive to surface-gradient reconstruction (inference).

### Gaps
- The Hess & Smith (1967, Prog. Aerospace Sci. 8) reference cases and numbers were not retrieved.
- No tabulated cube potential-flow reference was found.
- The ONERA M6 low-Mach (M ≈ 0.7) Cp data are in AGARD AR-138, but no online data files were found.
- MachLine's own convergence studies (dissertation, 2023/2024 AIAA papers) could not be accessed (HTTP 403 / paywall).
- No 3D-specific published convergence order for constant-strength *source-doublet (Morino)* triangle panels was found beyond BBun's vortex-ring sphere result.
