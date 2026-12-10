# 3D Potential-Flow Panel-Method Formulations and Existing Codes: Choosing a Formulation for an Open-Source, High-Performance Solver

Research notes compiled 2026-12-08 (Pacific Time). Scope: formulations (Hess–Smith, Morino/Dirichlet, Neumann doublet/vortex, surface vorticity, low- vs higher-order, collocation vs Galerkin), conditioning, thin and bluff bodies, Kutta and wakes, velocity recovery, cheap add-ons, multi-RHS linearity, a survey of codes, and a recommendation.

How to read the sourcing: primary sources were read directly where possible. These were NASA reports downloaded as full PDFs (VSAERO CR-4023, Erickson TP-2995, the Olson & Albertson FlightStream study), source code and wiki pages (MachLine, VSPAERO inside OpenVSP), and full papers (Anderson & Ning 2024, Moore 2012). The USU Digital Commons, ResearchGate and Cal Poly PDFs returned HTTP 403, so the MachLine journal paper and the Goates dissertation could not be read. Their key numbers are listed as gaps. Claims taken only from search-result snippets are labelled "(search snippet)".

---

## 1. Formulations: which is most accurate per DOF, most robust on bad triangle meshes, and cheapest per influence coefficient?

### Takeaway
The low-order Morino/Dirichlet formulation (constant source plus constant doublet, zero internal perturbation potential) is the best general-purpose choice for closed bodies. It needs only potential (scalar) influence coefficients, it roughly halves the unknowns compared with the "direct" source+doublet approach, and its zero internal flow makes it much less sensitive to panel layout than first-generation low-order codes. Linear doublets with vertex unknowns (MachLine) roughly halve the unknown count again on triangle meshes and give continuous doublet strength. The cost is extra analytic work and flops per coefficient, and a stated sensitivity to irregular meshes. Higher order mainly pays off for supersonic flow, internal flows and very complex geometry. For subsonic external flow at equal control-point density, low- and high-order solutions agree.

### Cited Findings
- **Morino ("indirect") vs "direct" source–doublet.** In the indirect/Morino approach, source strengths are set explicitly from the boundary condition (σ = n·V∞) and only doublets are solved for. This cuts the [AIC] matrix "roughly in half". It also means "only the influence-coefficients for the potential, and not the three components of velocity, have to be computed". The direct approach needs both potential and velocity influence coefficients, so it is "more costly". It is "sometimes more accurate" because the indirect method only sets the interior potential to zero at discrete points — [Erickson, NASA TP-2995 (1990), §5](https://ntrs.nasa.gov/citations/19910009745)
- **Why zero internal perturbation potential helps.** The large velocities from the line-vortex behaviour of constant-strength doublet panels "are eliminated in the internal flow region by the internal potential being set to zero". Erickson says this is "apparently why solutions obtained with the newer constant-strength source-doublet formulations are not as sensitive to the panel layout as were earlier constant-strength codes" — [Erickson TP-2995](https://ntrs.nasa.gov/citations/19910009745)
- **VSAERO's choice and rationale.** Maskew tried "symmetrical singularities, high-order formulations and numerical integration" and "Finally, a low-order formulation based on internal Dirichlet boundary conditions was chosen", using quadrilateral panels with constant doublet and source. "Bad" singularity models have "very large internal cross flow between the upper and lower surfaces of wings" and need high panel densities. Maskew writes that this "resulted in a push towards high-order formulation which, for subsonic flows at least, proved quite unnecessary" — [Maskew, Program VSAERO Theory Document, NASA CR-4023 (1987)](https://ntrs.nasa.gov/citations/19900004884)
- **Low order vs high order at equal resolution.** On a thin swept wing (NACA 0002, AR 6, 30° mid-chord sweep, α = 5°), compared with Roberts' third-order "nominally exact" solution, "the low- and high-order methods give essentially the same solution where the control point density is the same". VSAERO with 20 chordwise panels deviates near the LE and TE. With 80 cosine-spaced panels chordwise it agrees — [NASA CR-4023 §4.1](https://ntrs.nasa.gov/citations/19900004884)
- **Internal flows (leakage).** First-generation low-order codes could not match higher-order internal (nacelle) flow because of "leakage". VSAERO's low-order zero-internal-potential solution "is in close agreement with the high-order solutions and evidently does not have this leakage problem" — [NASA CR-4023 §4.3](https://ntrs.nasa.gov/citations/19900004884)
- **Trade-off as stated by Erickson.**
  - Lower-order advantages: "(1) less work to derive the influence-coefficient equations; (2) simpler coding implementation (because the higher-order approaches must relate information involving different panels...); and (3) far fewer arithmetic operations, hence lower run costs."
  - Higher-order: for two codes with parabolic panels, linear sources and quadratic doublets, "fewer panels are required than for lower-order methods to obtain a given accuracy... especially true for internal flows".
  - "Continuous doublet distributions are essential for reliable numerics in supersonic flow", but "there is not a unanimous agreement... about the need for higher-order approaches for the subsonic-flow codes."
  - Source: [Erickson TP-2995 §4](https://ntrs.nasa.gov/citations/19910009745)
- **Hess–Smith lineage.** The lower-order Hess (Douglas-Neumann) code was first source-only, with no lifting; lifting was added later. The higher-order Hess code "uses parabolically curved panels in conjunction with linear source and linear vorticity (quadratic doublet) distributions" — [Erickson TP-2995](https://ntrs.nasa.gov/citations/19910009745)
- **PAN AIR/A502** uses linear source and quadratic doublet distributions on subpanels (Erickson's discussion of PAN AIR) — [Erickson TP-2995](https://ntrs.nasa.gov/citations/19910009745). Full theory: [Epton & Magnus, PAN AIR Theory Document, NASA CR-3251 Rev. 1](https://ntrs.nasa.gov/citations/19920013405)
- **QUADPAN** "started out as a subsonic-only code and used constant-strength sources and doublets". Its doublets were later made linear-continuous "so that supersonic flow could be handled". SOUSSA "popularize[d] the so-called Morino boundary-condition formulation", which "led to renewed interest in lower-order subsonic codes and resulted in the development of the VSAERO and QUADPAN codes" — [Erickson TP-2995](https://ntrs.nasa.gov/citations/19910009745)
- **MachLine (vertex-based linear doublet).**
  - Formulations: Dirichlet in both "Morino" form (inner perturbation potential = 0, sources set explicitly) and "source-free" form (inner total potential = 0, so source strengths are all zero and "source contributions never have to be calculated").
  - Distributions: lower-order linear-doublet–constant-source, and higher-order quadratic-doublet–linear-source (beta).
  - Sources: [MachLine wiki: Capabilities](https://github.com/usuaero/MachLine/wiki/Capabilities); [Modeling](https://github.com/usuaero/MachLine/wiki/Modeling)
- **MachLine control points.** One control point per mesh vertex, "placed just inside the surface", with doublet strengths at vertices, which gives a square system. Wake-shedding edges need extra control points. The method was "relatively insensitive to control point offset" on a sphere (search snippet of the J. Aircraft paper abstract) — [Goates, Houser & Hunsaker, "MachLine: Development of a Dirichlet-Based, Subsonic/Supersonic Panel Method for Unstructured Grids," J. Aircraft 61 (2024)](https://www.researchgate.net/publication/379439757_MachLine_Development_of_a_Dirichlet-Based_SubsonicSupersonic_Panel_Method_for_Unstructured_Grids). The default offset is 1e-7 ("direct"); a "local" relative offset exists but is "not recommended" — [MachLine wiki: Input File Structure](https://github.com/usuaero/MachLine/wiki/Input-File-Structure)
- **Unknown count, vertex vs panel.** "For a typical unstructured mesh using triangular panels, there are approximately twice as many panels as there are vertices." So vertex-based doublet unknowns give about half the DOFs of panel-based unknowns — [MachLine wiki: Modeling](https://github.com/usuaero/MachLine/wiki/Modeling)
- **MachLine Neumann options are inferior in its implementation.**
  - Doublet-only Neumann with vertex unknowns gives an over-determined system (panels outnumber vertices), solved by least squares. Residuals are "often much larger than with the Dirichlet formulations (on the order of 1e-3)".
  - The Neumann-velocity variant "does not typically produce as good of results as the Neumann mass-flux formulation".
  - Source: [MachLine wiki: Modeling](https://github.com/usuaero/MachLine/wiki/Modeling)
- **MachLine mesh sensitivity.** "While meshes for MachLine are not structured, the arrangement and size of panels in the mesh should be fairly regular. Significant irregularities in the mesh may cause erroneous flow predictions." The mesh must be watertight (except open aft faces in supersonic flow) — [MachLine wiki: Meshes](https://github.com/usuaero/MachLine/wiki/Meshes)
- **Surface vorticity (FlightStream).** FlightStream solves "for a linearly varying surface vorticity distribution over the unstructured mesh(es)", and wakes are "strands of constant vorticity shed from nodes along... trailing edges" (search snippet of a NASA/Research-in-Flight description). Per NASA, it is "a novel surface-vorticity solver capable of using structured or unstructured surface meshes". It "can be expected to be substantially more robust and stable compared to pressure-based potential-flow solvers and less sensitive to surface perturbations; and it also allows the use of coarser meshes" — [Olson & Albertson, "Aircraft High-Lift Aerodynamic Analysis Using a Surface-Vorticity Solver," NASA/AIAA 2016](https://ntrs.nasa.gov/citations/20160007654). This is NASA's characterization; I found no independent quantitative evidence.
- **FlightStream robustness caveats from the same NASA study.** "Numerical instabilities can occur when two adjacent panels are very different in size, or if the aspect ratio of a panel is extremely large." Users had to remove tip caps and flap-transition panels, cove panels, and "extremely high-aspect-ratio triangles in the immediate vicinity of the trailing edges... [which] tend to cause instabilities in the Kutta condition" — [NASA 20160007654](https://ntrs.nasa.gov/citations/20160007654)
- **Neumann vortex-ring (piecewise-constant doublet) codes.**
  - BBun (Sept 2026) uses vortex rings with a Neumann BC. It notes the need for "a bordered factorization of the singular Neumann problem" and "interior velocity conditions for the nearly singular mode of ring-shaped bodies" — [Peri, "BBun," arXiv:2610.20629](https://arxiv.org/abs/2610.20629)
  - VSPAERO's thick "panel" mode is also built from vortex loops/rings. It "takes triangles as input" but computes on "arbitrary polygon vortex rings" (forum, 2017; search snippet) — [OpenVSP Google Group](https://groups.google.com/g/openvsp/c/-Gms2oVxLrY/m/_Lw_9wJIBwAJ)
- **Cost per near-field interaction for linear triangles.** Moore's FMM panel code (linear source and doublet on triangles) gives the direct near-field cost as O(N·s), "s is approximately 100 for a linear panel". Influence integrals over triangles were "analytically derived... for arbitrarily high order source and doublet distributions" — [Moore, "A Fast, Unstructured Panel Solver," MIT 18.337 (2012)](https://courses.csail.mit.edu/18.337/2012/projects/john_moore_paper.pdf)
- **VSAERO far-field shortcut.** When panel J is farther than RFF × panel size from panel K, the doublet influence is replaced by a point-doublet formula (Eq. 29). The default far-field radius factor is RFF = 5 — [NASA CR-4023 §3](https://ntrs.nasa.gov/citations/19900004884)
- **Collocation vs Galerkin.**
  - DLR (Bock 2021) is developing a "Galerkin-type high-order panel method" and claims "several advantages... over the more traditional low-order collocation-based methods". This is a 2D prototype only, with no numbers in the abstract — [Bock, STAB/DGLR 2020, Springer NNFM 151 (2021)](https://elib.dlr.de/143390)
  - In general BEM, collocation is easier because matrix entries are lower-dimensional integrals, but "collocation methods typically yield slower convergence rates and less robustness, compared to Galerkin methods" (search snippet) — [arXiv:2103.17212](https://arxiv.org/pdf/2103.17212)
  - Moore's FMM code used a Galerkin BEM with linear basis functions — [Moore 2012](https://courses.csail.mit.edu/18.337/2012/projects/john_moore_paper.pdf)

### Inferences
- **Cheapest per coefficient: source-free Dirichlet with constant doublets.** It needs only one scalar doublet-potential integral per pair, with no source integrals. The trade-off is that it only applies when σ = 0 is admissible, i.e., no transpiration or inlet boundary conditions. Morino form adds a scalar source-potential integral. Neumann formulations need vector velocity integrals (about 3× the output and hypersingular self terms). This follows from Erickson's cost argument and MachLine's description of the source-free formulation.
- **Accuracy per DOF vs robustness.** Vertex-based linear doublets should win on accuracy per DOF, because they need about half the unknowns of panel-based schemes on triangle meshes and give continuous μ, hence smoother velocities. Panel-centred constant-strength schemes should win on robustness to sliver and non-manifold STL meshes, because each unknown lives on one panel and needs no vertex topology. This is supported qualitatively by MachLine's irregular-mesh warning and VSAERO's low-order success. I found no head-to-head quantitative test on deliberately bad meshes.
- **Galerkin.** It is attractive for accuracy and conditioning, but the double surface integration raises assembly cost several-fold. For a "speed first" solver, collocation with good quadrature for near and self terms is the pragmatic default. Galerkin is a possible later "accuracy mode".

### Gaps
- No quantitative "error vs panel count" curves were obtained for constant vs linear on the sphere/ellipsoid/wing. The MachLine J. Aircraft paper and the Goates PhD dissertation ([USU 2023](https://digitalcommons.usu.edu/etd2023/30/)) contain sphere and wing convergence studies, but both PDFs returned HTTP 403. The MachLine repo has the study scripts but not the result data ([studies/sphere](https://github.com/usuaero/MachLine/tree/main/studies/sphere)).
- FlightStream's exact surface-vorticity formulation (unknown location, boundary condition, how the linear vorticity is made consistent) is proprietary. The founding papers (e.g., King, Hartfield & Ahuja, AIAA 2015-2880) were not retrieved.
- No published head-to-head of Galerkin vs collocation for 3D aircraft panel codes was found.

---

## 2. Conditioning and iterative-solver behavior (second-kind vs first-kind; GMRES iterations vs N)

### Takeaway
On closed bodies, the Dirichlet/Morino doublet equation is a second-kind Fredholm equation, (½I + D)μ = rhs. Its discrete condition number stays modest, and unpreconditioned GMRES converges in tens of iterations. A near-field block preconditioner (built from the FMM or H-matrix near-field) cuts this to about 5 iterations. Conditioning degrades sharply for thin trailing edges, close-proximity surfaces, mixed Neumann/thin parts, and coupled wake/Kelvin constraints. That is where block preconditioners and robust Kutta implementations matter.

### Cited Findings
- **Second-kind equations.** Rewriting a BVP as a second-kind Fredholm equation gives a discrete condition number "typically similar to the condition number of the actual 'physics' of the problem". The interior Dirichlet-type operator (½)I + D is "an invertible second kind Fredholm operator". The Neumann operator (½)I + D* "has a one-dimensional nullspace". Martinsson flags "relatively ill-conditioned physics (thin domains...)" as an exception — [Martinsson, "Introduction to BIEs" (CBMS 2014)](https://amath.colorado.edu/faculty/martinss/2014_CBMS/Biblio/intro_to_BIE.pdf)
- **Caveat on GMRES.** "A bound on the condition number for a nonnormal matrix cannot be used to rigorously prove results about the convergence of GMRES" (search snippet) — [arXiv:2210.02432](https://arxiv.org/pdf/2210.02432)
- **Measured GMRES behavior (Galerkin linear source/doublet with FMM).** "Since we are solving a Fredholm equation of the second kind, the system of equations is usually well conditioned. For most cases that have been considered, GMRES converges within 100 iterations." A sparse near-field LU preconditioner built from the FMM near-field list "reduced the number of iterations required from ∼50 to ∼5, resulting in a decrease in computational time of an order of magnitude" (business-jet case). FMM with p = 2 gave small potential error but larger pressure error — [Moore 2012](https://courses.csail.mit.edu/18.337/2012/projects/john_moore_paper.pdf)
- **Matrix-free FMM-GMRES vs dense methods (Anderson & Ning 2024, BYU, source-panel wing).**
  - The crossover where O(N) matrix-free solvers beat dense LU/GMRES is "roughly 7,000 panels for ε = 1e-3, 30,000 panels for ε = 1e-6, and 50,000 panels for ε = 1e-9". This is without any preconditioner; "this crossover size would be much smaller in the presence of a good preconditioner".
  - At the largest sizes, dense methods went from O(N²) to at least O(N³) scaling, hypothesized to be the point where "the influence matrix no longer fits in RAM".
  - Taylor-series-extrapolated warm starts gave "roughly an order of magnitude reduction in cost".
  - Robustness "may suffer for ill-conditioned problems, such as when panels of different surfaces end up very close to each other".
  - Source: [Anderson & Ning, "Solving Unsteady Potential Flow Problems in O(N) Time," AIAA Aviation 2024-4018](https://par.nsf.gov/servlets/purl/10584983)
- **VSAERO solver.** VSAERO uses Purcell's direct method when N < 320, otherwise "blocked controlled successive under- or over-relaxation" (block Gauss–Seidel) with blocks formed from columns of panels. "Placing two strongly interacting panels in an order which prevents their inclusion in the same block can lead to poor convergence and sometimes divergence" — [NASA CR-4023 §3.3](https://ntrs.nasa.gov/citations/19900004884)
- **MachLine solver options.**
  - Default is GMRES with a diagonal (DIAG) preconditioner, tolerance 1e-10, and max 1000 iterations. Alternatives: LU, Purcell, block-Jacobi, block-SOR, and QR "upper-pentagonal" solvers for supersonic systems.
  - "sort_system" (ordering by vertex location) is on by default because it "may also positively affect the performance of other solvers".
  - Sources: [MachLine wiki: Input File Structure](https://github.com/usuaero/MachLine/wiki/Input-File-Structure); [Modeling](https://github.com/usuaero/MachLine/wiki/Modeling)
- **MachLine's own condition data (supersonic cases).** Coarse/medium/fine meshes of a 10° cone gave reported "condition numbers" of 2.25, 2.67 and 3.14. A full configuration gave about 3.3e4–5.5e4. Caution: the script computes `cond = sqrt(S_max/S_min)`, the square root of the usual 2-norm condition number. These are supersonic, not incompressible, systems — [cone CSV](https://github.com/usuaero/MachLine/blob/main/studies/matrix_solvers/cone_10_deg_condition_data.csv); [full-config CSV](https://github.com/usuaero/MachLine/blob/main/studies/matrix_solvers/full_config_condition_data.csv); [matrix_conditions.py](https://github.com/usuaero/MachLine/blob/main/studies/matrix_solvers/matrix_conditions.py)
- **VSPAERO.**
  - The solver is "preconditioned GMRES". The default preconditioner type is MATCON: block "matrix preconditioners" over groups of vortex loops chosen at an agglomeration level of the mesh hierarchy, plus an optional wake-node preconditioner.
  - Far-field interactions use a multipole/agglomeration scheme with a user-settable "FarAway" factor and "FreezeMultiPoleAtIteration".
  - Sources: [vspaero.C](https://github.com/OpenVSP/OpenVSP/blob/main/src/vsp_aero/Solver/vspaero.C); [VSP_Solver.C](https://github.com/OpenVSP/OpenVSP/blob/main/src/vsp_aero/Solver/VSP_Solver.C)
  - Student theses (secondary) say VSPAERO does not form the full matrix and uses "a fast multipole-like algorithm" — [Di Maio thesis, U. Napoli](http://wpage.unina.it/danilo.ciliberti/doc/DiMaio_R.pdf); [Pisani thesis](http://wpage.unina.it/danilo.ciliberti/doc/Pisani_S.pdf)
- **VSPAERO thick-mode convergence report (user, unverified; 2026).** A 14,784-panel wing–body in PANEL mode with a relaxed wake stalled at log10 L2 residual ≈ −1.4 to −1.9, while a 1,568-loop wing alone converged to −6.2. Every inner GMRES solve met its −2 relative reduction (max ~45 Krylov iterations). The wing–body took 7,454 s on one thread and ~3.6 GB RSS, versus 176 s and ~406 MB for the wing. The block preconditioner used 29 blocks at hierarchy level 5. A maintainer dismissed the report as unsubstantiated and asked for files — [OpenVSP issue #391](https://github.com/OpenVSP/OpenVSP/issues/391)
- **FMM-BEM for non-lifting triangulated bodies** with a Dirichlet BC and a "Preconditioned, Adaptive, Multipole-Accelerated" approach (Nabors, Korsmeyer, Leighton & White) — [Karban, METU MSc thesis](https://open.metu.edu.tr/bitstream/handle/11511/21957/index.pdf)
- **MIT FastAero** coupled a precorrected-FFT with an FMM tree and GMRES for steady and unsteady panel and vortex-particle problems — [FastAero page](https://www.mit.edu/~djwillis/MIT_LAYOUT/FastAero.htm); [Willis PhD thesis 2006](https://dspace.mit.edu/entities/publication/2c5dc594-bed4-4073-bf2e-73c86726b0b9)

### Inferences
- **Iteration counts.** For a closed-body Morino/Dirichlet system with collocation, expect roughly constant iteration counts as N grows on quasi-uniform meshes (second-kind). Expect growth with bad aspect ratios, thin TEs and close surfaces. A near-field block-LU or ILU preconditioner from the acceleration structure (Moore; VSPAERO MATCON) should be considered mandatory.
- **Wake and Kutta coupling.** Wake rows tied to TE doublet differences add non-local couplings. In VSPAERO-type relaxed-wake loops, the outer nonlinear loop rather than the linear solve can limit convergence (issue #391).

### Gaps
- I found no published table of GMRES iteration count vs N for Dirichlet vs Neumann vs vorticity panel formulations on the same geometry. A small internal benchmark is needed.

---

## 3. Thin bodies and zero-thickness surfaces (sheets, sails, plates, thin table tops)

### Takeaway
Pure Dirichlet (internal-potential) formulations fail on zero-thickness or open surfaces, and degrade on very thin ones: the interior is ill-defined and upper/lower panels have nearly identical influence rows. Production codes handle this with a mixed model: Dirichlet on thick closed components and a Neumann doublet sheet (vortex lattice / vortex rings) on thin or open components (VSAERO "Neumann surfaces", XFLR5, OpenVOGEL, VSPAERO thin mode).

### Cited Findings
- **VSAERO mixed model.** If parts are "extremely thin (e.g., thickness/chord ratio < 1%, say)" or remote, they "may be represented by open surfaces" carrying combined doublets only. These are "referred to as Neumann surfaces in VSAERO in accordance with their primary boundary condition". "In the VSAERO program, thin and thick components may exist simultaneously in a configuration." Patches with IDENT = 3 are thin (open) surfaces on which "only the Neumann" condition is used; IDENT = 1/2 are thick Dirichlet patches — [NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884)
- **MachLine cannot do thin surfaces.** "Currently, thin-wing representations are not possible in MachLine due to how Dirichlet boundary conditions function... all meshes should represent solid bodies with a clearly-defined interior." Inside-out meshes give zero surface velocity with the Morino formulation — [MachLine wiki: Meshes](https://github.com/usuaero/MachLine/wiki/Meshes); [Common Issues](https://github.com/usuaero/MachLine/wiki/Common-Issues)
- **Thin-TE failure in a vorticity solver.** In FlightStream, near the flap TE "the upper- and lower-surface panels have nearly the same influence coefficients and boundary conditions, and including both results in a poorly-posed problem". The fix was to delete those panels — [NASA 20160007654](https://ntrs.nasa.gov/citations/20160007654)
- **XFLR5.** Since v6, for planes "a mix formulation of 3D panels for the fuselage, and thin surfaces for the wings" is used. Single wings can still be thick surfaces with "uniform doublet and source distribution". Assumptions are flat panels, uniform-strength singularities and a flat wake (search snippet of v6.02 guidelines, ca. 2013) — [XFLR5 Guidelines copy](https://amslaurea.unibo.it/id/eprint/29062/3/ALLEGATO_1-TESI-GIACOMO-_PIERINI-Guidelines_XFLR5.pdf)
- **OpenVOGEL.** "On slender surface panels we will always impose Neumann boundary conditions, while over thick surface panels we will always impose Dirichlet boundary conditions", with the potential for Dirichlet panels evaluated "at the inner control point located immediately under the surface" — [OpenVOGEL kernel wiki (mirror)](https://kwx.liehendr.com/content/wikibooks_en_all_maxi_2021-03/A/Open_VOGEL/Kernel)
- **VSPAERO thick vs thin.** Thick mode works on wetted surfaces and thin mode on camber surfaces. An experienced user advises using thin mode for integrated forces and moments and thick mode only for local surface pressures or velocities (forum, 2025) — [OpenVSP Group](https://groups.google.com/g/openvsp/c/4yI6VVx_plE); [mode description](https://groups.google.com/g/openvsp/c/kQMksrmz6Yw). Users mix thick bodies with thin lifting surfaces via separate sets (forum, May 2026) — [OpenVSP Group](https://groups.google.com/g/openvsp/c/Y_lXWTqOdkI)
- **FLOWPanel** supports "both watertight and open meshes" with doublet/vortex-ring elements — [FLOWPanel docs](https://flow.byu.edu/FLOWPanel.jl/stable/)
- **Erickson** notes that a Dirichlet-type condition on an open wing-tip region makes the problem ill-posed unless handled. A theoretically singular matrix can become "just an ill-conditioned matrix" — [Erickson TP-2995 §5](https://ntrs.nasa.gov/citations/19910009745)

### Inferences
- **Classification for STL input.** Classify each connected component automatically. Closed, consistently oriented 2-manifolds get Dirichlet (Morino or source-free). Open or non-manifold components (boundary edges, zero-volume sheets) get Neumann doublet sheets. Thin-but-closed regions (local thickness below about 1–2 panel sizes) need either local thin-surface replacement or a Neumann boundary condition on those panels. A mixed system is still linear, but the Neumann rows reduce the second-kind character of the matrix, so preconditioning matters more.
- **Near-coincident surfaces.** Close but separate sheets (table top plus legs, sails) will reproduce FlightStream's ill-posedness. Detection plus local coarsening or merging is needed.

### Gaps
- I found no quantitative study of how Dirichlet accuracy degrades with thickness-to-panel-size ratio. Nor did I find documentation of how FlightStream treats zero-thickness sheets.

---

## 4. Lifting flows: Kutta condition, trailing-edge detection on unstructured meshes, wake models

### Takeaway
The standard, robust, linear approach is Morino's implicit Kutta. Shed the TE potential jump (μ_upper − μ_lower) into a wake doublet strip; this is constant along freestream-aligned wake lines for steady flow. VSAERO found an explicit Kutta condition unnecessary. Nonlinear pressure-Kutta (Hess codes, propeller codes) improves TE pressures but needs Newton-type iteration. Trailing-edge detection on unstructured meshes uses edge-dihedral thresholds plus flow-direction tests (MachLine) or connectivity-based separation-line detection (BBun, FlightStream auto). Fixed wakes are cheap and keep the problem linear. Relaxed wakes cost more (FlightStream: prescribed wake ≈ 20% of free-wake time) and change lift little but reduce induced drag.

### Cited Findings
- **VSAERO Kutta.** "The Kutta condition is imposed simply by shedding the trailing-edge potential jump (φu − φl) as a constant down each 'streamwise' line on an initially prescribed wake surface. An explicit Kutta condition in which the doublet gradients on the upper and lower surfaces at the trailing edge are equated... does not appear to be necessary." VSAERO has an iterative wake-relaxation procedure — [NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884). VSAERO is "one of the few codes that contain a procedure for calculating the shape and location of the trailing-wake system" — [Erickson TP-2995](https://ntrs.nasa.gov/citations/19910009745)
- **Nonlinear pressure Kutta.** "The Hess family of codes is one of the few that enforce the Kutta condition with a nonlinear pressure rule. ...this can sometimes give a better trailing-edge pressure result than is possible with a linear approximation" — [Erickson TP-2995](https://ntrs.nasa.gov/citations/19910009745). Propeller panel codes (Kinnas–Hsin lineage) require equal pressures on the last upper and lower TE panels and solve it iteratively, often by Newton–Raphson (search snippets) — [NAP chapter](https://nap.nationalacademies.org/read/1841/chapter/53); [Springer article](https://link.springer.com/article/10.1007/BF02921410)
- **MachLine TE detection (source code).** An edge sheds a wake if all three hold:
  1. The cosine of the angle between the adjacent panel normals is below cos(wake_shedding_angle) (default 90°).
  2. At least one of the two panel normals has a positive component along V∞ (aft-facing).
  3. cross(n₁, n₂)·(edge tangent) > 0 (a convex, outward edge).

  Edges that border empty space are marked discontinuous — [surface_mesh.f90, characterize_edges](https://github.com/usuaero/MachLine/blob/main/src/surface_mesh.f90)

  The user-facing description: "Maximum allowable flow-turning angle (in degrees) between two panels. If the angle between any two panels exceeds this value, then wake panels will be shed from the common edge" — [MachLine wiki: Input File Structure](https://github.com/usuaero/MachLine/wiki/Input-File-Structure)
- **MachLine wake geometry.** Wakes are automatic straight wakes. The default Trefftz distance for subsonic flow is 20× the streamwise extent of the body. N_panels is "half the number of panels... in each strip". Automatic wake-shedding edge determination is described as "(limited)" — [MachLine wiki: Capabilities](https://github.com/usuaero/MachLine/wiki/Capabilities); [Input File Structure](https://github.com/usuaero/MachLine/wiki/Input-File-Structure). Follow-on work derived relaxable wake vortex filaments for MachLine — [ResearchGate listing](https://www.researchgate.net/publication/388943007_Derivation_and_Implementation_of_Relaxable_Wake_Vortex_Filaments_in_a_Supersonic_Panel_Code)
- **FlightStream.** TEs where the Kutta condition applies can be found "automatically, or the edges can be designated manually". It uses "an unstructured wake-strand model".
  - Prescribed wake: strands "convect downstream with the freestream velocity, including the effects of angle of attack, but are not influenced by the vorticity of the surface panels, or each other."
  - Free wake: strands follow the local flow, giving tip roll-up.
  - Cost: "The prescribed wake solution can be performed at a fraction of the time (approximately 20%) and converges easily".
  - Accuracy: free-wake lift curves differ little, but induced drag is lower. Free wakes needed smaller step sizes near multi-element high-lift surfaces. Slat wake separation had to be turned off to converge.
  - Source: [NASA 20160007654](https://ntrs.nasa.gov/citations/20160007654)
- **BBun.** Free vortex sheets are shed from TEs and optionally tips, with an implicit unsteady Kutta condition and "the detection of the separation lines from the grid connectivity". Verification includes a sphere, grid convergence, and the NACA 0015 wing loads and pressures — [arXiv:2610.20629](https://arxiv.org/abs/2610.20629)
- **VSPAERO wake.** Steady runs adapt wakes in a way "not guaranteed to be time accurate". Relaxed-wake settings include WakeIters and WakeRelax, plus an "ImplicitWake" option — [OpenVSP Group (McDonald, 2021)](https://groups.google.com/g/openvsp/c/sKA8xQaUP2s); [issue #391](https://github.com/OpenVSP/OpenVSP/issues/391)
- **FLOWPanel** uses "doublet/vortex-ring for lifting bodies with rigid wake model" — [FLOWPanel docs](https://flow.byu.edu/FLOWPanel.jl/stable/)
- **Moore's FMM code** sheds "at least one row of panelled wake... from the trailing edge in order to enforce the Kutta condition" — [Moore 2012](https://courses.csail.mit.edu/18.337/2012/projects/john_moore_paper.pdf)

### Inferences
- **Default wake design.**
  - Use a Morino implicit Kutta with a fixed, freestream-aligned wake made of semi-infinite doublet strips (one unknown-free strip per TE edge). This adds no unknowns and keeps the system linear.
  - Offer optional relaxed or free-wake iterations that reuse the factorized or preconditioned surface operator.
  - Add a pressure-Kutta Newton correction only as an opt-in for TE pressure fidelity.
- **TE detection rules for STL input.**
  - Combine the MachLine-style test (dihedral above threshold + aft-facing + convex) with filters: minimum edge-chain length, and chains roughly perpendicular to V∞.
  - Always shed from open boundary edges of Neumann sheets (plates, sails).
  - Expose overrides, as FlightStream does.

### Gaps
- I found no published accuracy or robustness comparison of automatic TE detectors on noisy STL meshes. No quantitative comparison of Morino-Kutta vs pressure-Kutta for wings was retrieved (Erickson's ref. 40 was not read).

---

## 5. Bluff bodies (cars, buildings, boxes): what potential flow can provide; separated-wake models

### Takeaway
Attached potential flow around bluff bodies gives the correct stagnation and attached-region Cp, flow angles and blockage. It gives no drag (d'Alembert) and wrong base pressures. The literature's approaches are:
- Free-streamline or "double-wake" vortex-sheet models shed from known or predicted separation lines (mostly 2D or aerospace).
- Viscous–inviscid coupling to predict separation lines (VSAERO; FlightStream uses a Stratford criterion).
- Simply removing tangency boundary conditions in massively separated regions (FlightStream practice).

No mature open-source 3D code for building or car separated wakes was found.

### Cited Findings
- **Panel codes ignore much physics.** They analyse complicated geometries routinely, but "they do so at the expense of ignoring much fluid physics" — [Erickson TP-2995 §2](https://ntrs.nasa.gov/citations/19910009745)
- **Practitioner practice.** Remove panels in cove regions where "the flow is expected to be massively separated... it is not valid to enforce a flow tangency condition on these panels." Non-watertight meshes are acceptable in FlightStream, so the analysis can be performed with some panels removed — [NASA 20160007654](https://ntrs.nasa.gov/citations/20160007654)
- **VSAERO** couples an integral boundary layer through source transpiration. The boundary-layer calculation "provides a separation point on each streamline, thereby defining a boundary of separation". The criterion is a vanishing skin-friction coefficient. The program name stands for "vortex separation aerodynamics" — [NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884); [Erickson](https://ntrs.nasa.gov/citations/19910009745)
- **2D separated-flow panel model (Li et al. 2022).** Separation is predicted by an integral boundary-layer method, with shear layers and wake vortices modelled. Validated on a circular cylinder and a 2D train — [Applied Sciences 12(19):9652](https://mdpi.com/2076-3417/12/19/9652)
- **"Double wake" method.** For severe separation, "the free shear layers bounding the separated wake are modelled as a pair of free vortex sheets", with iteratively determined geometry (search snippet) — [Birmingham repository](https://research.birmingham.ac.uk/files/186565177/applsci_12_09652_v2.pdf)
- **3D aerospace analogues.**
  - An NLR helicopter-fuselage "wake body" attached at the separation line (search snippet) — [NLR/ERF](https://dspace-erf.nlr.nl/server/api/core/bitstreams/44e0955a-1ede-4414-9199-48598bf18de7/content)
  - An unsteady surface-singularity method with free vortex sheets for extensive separation — [DTIC ADA148453](https://apps.dtic.mil/sti/pdfs/ADA148453.pdf)
  - A nonlinear 3D VLM for open separation on prolate bodies — [Virginia Tech thesis](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/74a25237-e86f-4605-96a5-75157b2ca6ae/content)
- **FlightStream (vendor and third-party).** It claims a viscous-coupled solver capturing "flow separation, and post-stall aerodynamics" (2022 brochure, search snippet) — [DARcorp brochure](https://www.darcorp.com/wp-content/uploads/2022/12/FlightStream-Brochure-2022.pdf). Its separation model reportedly uses the Stratford criterion (search snippet of a Research-in-Flight blog that now redirects to Siemens) — [Siemens FlightStream](https://www.siemens.com/en-us/products/simcenter/fluids-thermal-simulation/flightstream/)
- **BBun** offers optional shedding from tips and detects separation lines from connectivity, but it is aimed at lifting bodies — [arXiv:2610.20629](https://arxiv.org/abs/2610.20629)

### Inferences
- **Product stance for bluff bodies.**
  - Default is the attached potential solution plus clear warnings. It is good for windward Cp, stagnation, local speed-up, and wind-loading screening on windward faces.
  - Optional "sharp-edge shedding": shed fixed wake sheets from all convex edges above a dihedral threshold, reusing the TE detector without the aft-facing restriction or with a looser one. Experimental and needs validation; it gives qualitative base-pressure and drag trends only.
- **Separation-wake models make the problem nonlinear.** Wake shape iteration loses the multi-RHS linearity.

### Gaps
- I found no 3D validation of free-streamline panel models on cars or buildings (e.g., Ahmed body, CAARC building). This should be searched separately in the wind-engineering literature.

---

## 6. Surface velocity / pressure recovery on unstructured meshes

### Takeaway
In the Morino formulation the tangential surface velocity is the surface gradient of the doublet strength (perturbation potential) plus the freestream. Structured codes use neighbour finite differences (VSAERO). Unstructured codes need least-squares gradients over neighbouring panels, or a linear/higher-order doublet basis whose gradient is analytic per panel (MachLine). Derivative quality is the main accuracy weak point on irregular meshes.

### Cited Findings
- **VSAERO** obtains surface velocities "by numerical differentiation" of the doublet over neighbouring panels. Where problems arise ("e.g., in a region of mismatched paneling"), they "can usually be alleviated by cutting panel neighbor relationships... thus forcing a forward or backward differencing." "So far, no serious trouble has been experienced" (e.g., at the strake–wing kink). Low-order Dirichlet solutions make "differentiation for surface velocity... less prone to numerical error" — [NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884)
- **MachLine** outputs "pressure distributions, singularity distributions, total forces and moments" and velocities. Its linear-doublet basis gives per-panel gradients. Off-body output is limited to "potentials at user-supplied points" — [MachLine wiki: Capabilities](https://github.com/usuaero/MachLine/wiki/Capabilities); [Outputs](https://github.com/usuaero/MachLine/wiki/Outputs)
- **FLOWPanel** documents a "Panel Gradients" geometry topic for computing surface gradients on its meshes — [FLOWPanel docs](https://flow.byu.edu/FLOWPanel.jl/stable/)
- **Moore 2012.** FMM with low multipole order gives accurate potential but noticeably larger pressure error, because pressure depends on derivatives — [Moore 2012](https://courses.csail.mit.edu/18.337/2012/projects/john_moore_paper.pdf)

### Inferences
- **Recommended gradient recovery for STL meshes.**
  1. Use a weighted least-squares gradient of μ over the 1-ring (or 2-ring) of panel neighbours, projected onto the panel tangent plane, with inverse-distance weights. Exclude neighbours across wake-shedding or sharp edges (VSAERO-style "neighbour cutting").
  2. For slivers, compute vertex-averaged μ first and differentiate the resulting piecewise-linear field. This is more robust than centroid-to-centroid differences.
  3. Compute off-body velocity by direct (or FMM) summation of source and doublet velocity kernels.
- **Pressure.** With Morino, Cp follows from |V|² via Bernoulli. Compressible pressure rules (isentropic, second-order, etc.) are cheap add-ons (see §7).

### Gaps
- I found no published quantitative accuracy comparison of least-squares vs vertex-based gradient recovery for constant-doublet panels on irregular triangle meshes.

---

## 7. Compressibility corrections and cheap add-ons (rotation rates, ground effect, symmetry)

### Takeaway
All of these are cheap and widely implemented:
- Prandtl–Glauert scaling (the PDE panel codes actually solve), plus Kármán–Tsien and Laitone corrections.
- Image panels for symmetry planes and ground effect.
- Rotation-rate onset flows (V = V∞ + ω × r) for stability derivatives.

### Cited Findings
- Panel codes solve the Prandtl–Glauert equation, β²φxx + φyy + φzz = 0 — [Erickson TP-2995 §2](https://ntrs.nasa.gov/citations/19910009745)
- **MachLine compressibility.**
  - Pressure rules: incompressible, isentropic, second-order, slender-body, linear.
  - Subsonic corrections: Prandtl–Glauert, Kármán–Tsien, Laitone. These solve the incompressible problem and "alter the results afterwards by applying correction factors".
  - Base equation: "a linear panel method based on the Prandtl-Glauert equation".
  - Sources: [MachLine wiki: Modeling](https://github.com/usuaero/MachLine/wiki/Modeling); [Home](https://github.com/usuaero/MachLine/wiki)
- **MachLine symmetry.** "mirror_about" (xy/xz/yz) lets the user "only... input half of the mesh. This also leads to computational savings" — [MachLine wiki: Input File Structure](https://github.com/usuaero/MachLine/wiki/Input-File-Structure)
- **VSAERO images.** Symmetry (y = 0) and ground plane (z = 0) are handled with image panels. The contribution from panel K's image to point J is computed via K's influence on J's image, which is "more convenient than considering the image panels directly" — [NASA CR-4023](https://ntrs.nasa.gov/citations/19900004884)
- **VSPAERO.**
  - Command-line options: `-groundheight <H>` ("ground effects analysis"), a Symmetry flag, `-stab` (stability derivatives), and `-pstab/-qstab/-rstab` (unsteady roll/pitch/yaw-rate derivatives).
  - The .stab output lists derivatives with respect to alpha, beta, p, q, r, Mach and U, and control groups.
  - VSP_Solver.C has a KarmanTsienCorrection option, applied in VLM model.
  - Sources: [vspaero.C](https://github.com/OpenVSP/OpenVSP/blob/main/src/vsp_aero/Solver/vspaero.C); [VSP_Solver.C](https://github.com/OpenVSP/OpenVSP/blob/main/src/vsp_aero/Solver/VSP_Solver.C)
- **BBun** handles symmetric configurations by the image method and rigidly rotating bodies (propellers) — [arXiv:2610.20629](https://arxiv.org/abs/2610.20629)
- **DUST** has been used to estimate stability derivatives (Granata, Savino & Zanotti 2024, search snippet) — [Polimi publications list](https://www.aero.polimi.it/en/research-projects/dust)

### Inferences
- **Göthert vs Prandtl–Glauert.** The clean 3D approach is the Göthert/Prandtl–Glauert affine stretch of x by 1/β applied to the geometry before solving, then transforming back. It is exact for the linearized equation and costs nothing extra. Pressure-only corrections (PG/KT/Laitone, as in MachLine) are even cheaper but approximate. Implement both.
- **Images.** They double influence evaluations but halve unknowns (symmetry), or add no unknowns (ground). They are compatible with FMM/H-matrix acceleration because the image is just extra sources in the far-field expansion.

### Gaps
- I did not retrieve a primary source spelling out the Göthert-rule formulation (Katz & Plotkin and PANAIR Vol. I cover it). The PANAIR CR-3251 text was downloaded but not reviewed in depth for this point.

---

## 8. Linearity trick: solve unit right-hand sides once, superpose for all flight conditions

### Takeaway
With a fixed (freestream-independent or geometry-fixed) wake, the Morino/Dirichlet RHS is linear in V∞ and in the rotation vector ω. So 6 unit solves (3 translations + 3 rotations) give the doublet field for any α, β, p, q, r. Forces are quadratic in these. Surprisingly few documented codes exploit this explicitly. VSPAERO computes stability derivatives by separate perturbation solves. Matrix-free iterative codes can at least warm-start (Anderson & Ning: about 10× cheaper with Taylor extrapolation).

### Cited Findings
- **VSPAERO stability derivatives.** `-stab` loops over "stability derivative case: %d of %d" (e.g., "Beta +Δ"), solving each perturbed case and finite-differencing to derivatives with respect to alpha, beta, p, q, r, Mach and U — [vspaero.C](https://github.com/OpenVSP/OpenVSP/blob/main/src/vsp_aero/Solver/vspaero.C)
- **Warm starts.** Warm-starting matrix-free solves from previous solutions gave about 20% savings, and Taylor-series extrapolation gave "roughly an order of magnitude reduction in cost". Cold-started MF-GMRES cost depended on the RHS (angle of attack). FGS, which uses LU factorizations of diagonal blocks, did not — [Anderson & Ning 2024](https://par.nsf.gov/servlets/purl/10584983)
- **Morino source strengths** are set explicitly from the boundary condition (σ = n·V∞ in steady flow), so the RHS is an explicit linear function of the onset flow — [Erickson TP-2995 §5](https://ntrs.nasa.gov/citations/19910009745); [MachLine wiki: Modeling](https://github.com/usuaero/MachLine/wiki/Modeling)
- **MachLine's input takes a single freestream vector per run** ("freestream_velocity") — [MachLine wiki: Input File Structure](https://github.com/usuaero/MachLine/wiki/Input-File-Structure)

### Inferences
- **Two caveats.**
  - A freestream-aligned wake changes with α and β. Strict linearity needs either a body-fixed wake direction (small-angle assumption, the AVL/VLM approach) or re-solving per wake orientation.
  - With direct LU the multi-RHS solve is almost free. With Krylov methods, block GMRES or recycling (or simply solving 6 systems with a shared preconditioner) gives most of the benefit.
- **Product feature.** Expose a "linear database" mode: 6 unit solutions, then α/β/p/q/r sweeps and stability derivatives analytically.

### Gaps
- I could not confirm from primary text which legacy codes (PANAIR/A502, VSAERO, PMARC, CMARC) explicitly solve multiple onset-flow RHS in one factorization. PANAIR's case manual (not reviewed) is the likely place.

---

## 9. Survey of existing codes

### Takeaway
Among open-source codes, MachLine (Fortran, MIT, Dirichlet linear-doublet, unstructured triangles) is the closest modern reference for an unstructured Dirichlet code. VSPAERO (C++, NOSA, vortex-loop VLM/thick panel, multipole + preconditioned GMRES) is the most mature accelerated open code. FLOWPanel (Julia, GPU/threads, LU/GMRES, no FMM) and DUST (Fortran, MIT, Morino panels + VPM wake) cover the remaining corners. FlightStream (Siemens, proprietary surface vorticity) is the commercial benchmark for unstructured, non-watertight robustness. No surveyed open code combines Dirichlet/Neumann mixed formulation, unstructured STL robustness, FMM/H-matrix acceleration, and GPU.

### Cited Findings (per code)

| Code | Language / license / status | Formulation | Mesh | Solver / acceleration | Notes and sources |
|---|---|---|---|---|---|
| **VSAERO** (AMI, Maskew 1980s) | Fortran; proprietary (Stark Aerospace per Wikipedia) | Low-order Morino/Dirichlet constant source+doublet; thin Neumann surfaces; relaxed wakes; BL coupling | Structured quad patches | Purcell direct (N<320); block Gauss–Seidel SOR; far-field point-doublet at 5× panel size | [CR-4023](https://ntrs.nasa.gov/citations/19900004884); [Wikipedia list](https://en.wikipedia.org/wiki/Aerodynamic_potential-flow_code) |
| **PMARC / PMARC-12** (NASA Ames) | Fortran; "free on request"; "descendant of VSAERO" | Low-order Dirichlet source+doublet | Structured patches | — | [Wikipedia list](https://en.wikipedia.org/wiki/Aerodynamic_potential-flow_code); Ashby et al. NASA TM-102851 (not retrieved) |
| **CMARC** | Proprietary (AeroLogic), based on PMARC-12 | as PMARC | — | — | [Wikipedia list](https://en.wikipedia.org/wiki/Aerodynamic_potential-flow_code) |
| **PANAIR / A502** (Boeing/NASA) | Fortran; public domain (PDAS) | Higher-order: linear source + quadratic doublet; subsonic/supersonic | Structured networks | Direct | [Erickson](https://ntrs.nasa.gov/citations/19910009745); [CR-3251](https://ntrs.nasa.gov/citations/19920013405); pre/post-processor [pyPanair](https://github.com/SaTa999/pyPanair) (Python, MIT, last push 2021) |
| **QUADPAN** (Lockheed) | Proprietary | Constant source/doublet (Morino), later linear-continuous doublets | Quads | — | [Erickson](https://ntrs.nasa.gov/citations/19910009745) |
| **Hess / Douglas-Neumann** | Proprietary | Source (Neumann), later lifting; higher-order version with parabolic panels and linear source/quadratic doublet; nonlinear pressure Kutta | — | — | [Erickson](https://ntrs.nasa.gov/citations/19910009745) |
| **MachLine** (USU AeroLab) | Fortran; MIT; 58 stars; last push 2025-02-28 | Dirichlet (Morino, source-free); Neumann (LSQ, inferior); linear doublet/constant source; quadratic/linear beta; subsonic and supersonic | Unstructured triangles only, ASCII STL/VTK/TRI, watertight, "fairly regular" | GMRES+DIAG default; LU, Purcell, BJAC, BSOR, QR; no FMM | [repo](https://github.com/usuaero/MachLine); [wiki](https://github.com/usuaero/MachLine/wiki/Capabilities); [J. Aircraft 2024](https://www.researchgate.net/publication/379439757_MachLine_Development_of_a_Dirichlet-Based_SubsonicSupersonic_Panel_Method_for_Unstructured_Grids). "Vetted against PAN AIR and experimental data" ([wiki](https://github.com/usuaero/MachLine/wiki)) |
| **VSPAERO** (Kinney, NASA Ames; in OpenVSP) | C++; NOSA; OpenVSP 910 stars, active Dec 2026 | Vortex-loop VLM (thin) and thick "panel" mode; Kelvin constraints; relaxed wakes; unsteady and rotors; adjoint | Input triangles → polygon vortex rings, agglomerated levels | Preconditioned GMRES (MATCON block precond. on agglomeration level); multipole far field; OpenMP | [source](https://github.com/OpenVSP/OpenVSP/tree/main/src/vsp_aero/Solver); [forum](https://groups.google.com/g/openvsp/c/-Gms2oVxLrY/m/_Lw_9wJIBwAJ). Theory documentation consists mainly of workshop slides ([forum 2025](https://groups.google.com/g/openvsp/c/1NJ_GVccZG8)) |
| **FlightStream** (Research in Flight → Altair → Siemens Simcenter) | Proprietary | Surface vorticity (linear), wake strands; viscous coupling; compressible; auto TE | Structured or unstructured, STL; non-watertight OK | Not public | [NASA 2016](https://ntrs.nasa.gov/citations/20160007654). Vendor/authors claim 1–2 orders of magnitude lower cost than high-fidelity for rotorcraft (Forum 82, 2026) ([VFS proceedings](https://proceedings.vtol.org/82/proceedingsPaper?paper=108)); [Siemens](https://www.siemens.com/en-us/products/simcenter/fluids-thermal-simulation/flightstream/) |
| **DUST** (PoliMi) | Fortran (~99%); MIT; GitLab | Morino surface panels + VLM + lifting lines + vortex-particle wake (panel-to-particle conversion); FMM for particles | Parametric/CGNS | — | [PoliMi page](https://www.aero.polimi.it/en/research-projects/dust); [GitLab](https://gitlab.com/dust_group/dust); [Tugnoli et al. AST 2021](https://re.public.polimi.it/handle/11311/1173647); [Montagnani et al. ERF 2019](https://re.public.polimi.it/bitstream/11311/1111911/1/MONTD02-19.pdf); FMM thesis [Sabatino](https://www.politesi.polimi.it/retrieve/447218fc-68de-491b-8265-7c3d0a6c78c9/Sabatino_VPMwithFMM.pdf) |
| **FLOWPanel.jl** (BYU FLOW Lab / Whisper Aero) | Julia; docs say MIT (GitHub API reports no detected license); active Dec 2026 | Constant source; constant doublet / vortex ring; semi-infinite doublet wakes; rigid wake | Structured and unstructured (OpenVSP, Gmsh, Meshes.jl); watertight and open | Direct LU, GMRES, least-squares; "No fast multipole method"; GPU-enabled, threaded, AD/adjoint | "a 30,000 panel problem can still be solved in as fast as 90 seconds on a laptop" ([docs](https://flow.byu.edu/FLOWPanel.jl/stable/); [repo](https://github.com/byuflowlab/FLOWPanel.jl)) |
| **FLOWUnsteady** | Julia; MIT; 404 stars | VPM + actuator/lifting-line; couples FLOWPanel | — | FMM (for VPM) | [repo](https://github.com/byuflowlab/FLOWUnsteady) |
| **Anderson & Ning O(N) solver** (BYU) | Julia (Krylov.jl); FMM "open-source soon" (2024) | Source panels (test) | — | MF-GMRES and Fast Gauss–Seidel with FMM; O(N) | [AIAA 2024-4018](https://par.nsf.gov/servlets/purl/10584983) |
| **Vortexje** | C++; GPLv2 (Baayen & Heinz) | Source–doublet (Dirichlet) unsteady panel method | — | — | [Wikipedia list](https://en.wikipedia.org/wiki/Aerodynamic_potential-flow_code); fork last push 2014: [petebachant/Vortexje](https://github.com/petebachant/Vortexje) (original repo 404) |
| **APAME** | Fortran; 2010 | 3D panel (source–doublet) | — | — | [DanielCro/Apame](https://github.com/DanielCro/Apame) (last push 2010-10-18) |
| **XFLR5 / Flow5** | C++/Qt; XFLR5 GPLv2; Flow5 commercial | XFLR5: thick constant source+doublet panels; for planes, mixed 3D panels on fuselage + thin VLM wings; flat wake | Quads | — | [XFLR5 guidelines copy (v6.02, ~2013)](https://amslaurea.unibo.it/id/eprint/29062/3/ALLEGATO_1-TESI-GIACOMO-_PIERINI-Guidelines_XFLR5.pdf); Flow5 theory not found |
| **PyPan** (USU) | Python; MIT; beta; last push 2022 | Incompressible and inviscid hypersonic panel solver | — | — | [repo](https://github.com/usuaero/PyPan) |
| **AeroSandbox** | Python; MIT; 1.4k stars | No general 3D surface panel solver. aero_3D has VLM, lifting line, nonlinear LL, AeroBuildup, AVL wrapper, and a new LinearPotentialFlow (default wing model "vortex_lattice_all_horseshoe", fuselage model "none") | Parametric aircraft | — | [aero_3D dir](https://github.com/peterdsharpe/AeroSandbox/tree/master/aerosandbox/aerodynamics/aero_3D) |
| **Bempp-cl / bempp-rs** | Python + OpenCL/Numba JIT (MIT, 233 stars); Rust (BSD-3) | General Galerkin BEM (Laplace, Helmholtz, Maxwell kernels); not an aero code (no wakes/Kutta) | Triangles | Dense JIT-SIMD assembly (FMM via external libs) | [bempp-cl](https://github.com/bempp/bempp-cl); [JOSS](https://doi.org/10.21105/joss.02879); [bempp-rs](https://github.com/bempp/bempp-rs) |
| **BBun** (Peri, Sept 2026) | Report on arXiv | Neumann vortex rings, bordered factorization, separation-line detection from connectivity, images, IBL | — | — | [arXiv:2610.20629](https://arxiv.org/abs/2610.20629) |
| **Moore FMM panel solver** (MIT 2012) | C++/OpenMP class project | Galerkin, linear source/doublet on triangles, Dirichlet | Unstructured triangles | FMM + GMRES, near-field LU precond. (~50→~5 its) | [paper](https://courses.csail.mit.edu/18.337/2012/projects/john_moore_paper.pdf) |
| **FastAero** (MIT, Willis/Peraire/White/Drela) | — | Higher-order panel + vortex particle wakes | — | pFFT + FMM tree + GMRES | [page](https://www.mit.edu/~djwillis/MIT_LAYOUT/FastAero.htm) |
| **OpenVOGEL** | VB.NET; open source | Thick panels Dirichlet, slender panels Neumann (vortex rings) | — | — | [wiki mirror](https://kwx.liehendr.com/content/wikibooks_en_all_maxi_2021-03/A/Open_VOGEL/Kernel) |
| Others listed | — | Tucan (GPLv3), PANUKL (freeware, Warsaw UT), LinAir, NEWPAN, MACAERO, HESS (proprietary) | — | — | [Wikipedia list](https://en.wikipedia.org/wiki/Aerodynamic_potential-flow_code) |

- **GPU panel codes.** FLOWPanel is the only aircraft-oriented 3D panel code found that advertises GPU support. GPU FMM-BEM exists for bubble dynamics in potential flow ([arXiv:1905.01341](https://arxiv.org/abs/1905.01341v1)) and CUDA boundary-integral ship-wave solvers report up to 20× over CPU ([Applied Sciences 2023](https://mdpi.com/2076-3417/13/22/12148)). Two-dimensional panel codes have been benchmarked on Xeon Phi and K80 ([PLoS ONE 2017](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5459327/)).

### Inferences
- **Gap in the field.** No open-source code combines all of the following:
  - Robust STL ingestion (non-watertight, slivers).
  - A mixed Dirichlet/Neumann formulation.
  - O(N) or O(N log N) acceleration (FMM or H-matrix) with a near-field preconditioner.
  - Multi-RHS linear databases.
  - GPU kernels.

  This is the niche for the new solver.

### Gaps
- PMARC/CMARC, QUADPAN and Flow5 internals were not verified from primary documents in this session.
- I found no recent (2018–2026) open code claiming H-matrix (ACA) acceleration for aircraft panel methods. A search on this errored and was not re-run successfully.

---

## 10. Recommendation: which formulation(s) to implement and why

### Takeaway
Implement a **mixed-boundary-condition, low-order, collocation panel method on triangles** as the core:
- Morino/Dirichlet constant source + constant doublet (or source-free where admissible) on closed components.
- Neumann constant-doublet (vortex-ring) sheets on open, zero-thickness or ultra-thin components.
- Morino implicit Kutta with fixed, freestream-aligned semi-infinite wake strips.
- FMM- or H-matrix-accelerated GMRES with a near-field block-LU/ILU preconditioner.
- A 6-RHS linear-database mode.
- Image symmetry/ground, Göthert/PG compressibility, and least-squares doublet-gradient velocity recovery.

Add later, as an opt-in accuracy mode for clean watertight meshes: vertex-based linear-doublet Dirichlet (MachLine-style, about half the unknowns), then possibly Galerkin.

### Cited Findings (evidence underpinning the recommendation)
- Morino/indirect needs only potential influence coefficients and about half the unknowns of the direct approach — [Erickson](https://ntrs.nasa.gov/citations/19910009745)
- Zero internal perturbation potential reduces panel-layout sensitivity — [Erickson](https://ntrs.nasa.gov/citations/19910009745). It eliminated low-order leakage in internal flows — [CR-4023](https://ntrs.nasa.gov/citations/19900004884)
- For subsonic flow, high order "proved quite unnecessary" in VSAERO's experience, and low and high order agree at equal control-point density — [CR-4023](https://ntrs.nasa.gov/citations/19900004884)
- Thin parts need Neumann doublet surfaces; Dirichlet cannot represent them — [CR-4023](https://ntrs.nasa.gov/citations/19900004884); [MachLine Meshes](https://github.com/usuaero/MachLine/wiki/Meshes)
- Second-kind Dirichlet systems converge in under about 100 GMRES iterations unpreconditioned, and about 5 with a near-field LU preconditioner — [Moore 2012](https://courses.csail.mit.edu/18.337/2012/projects/john_moore_paper.pdf)
- Dense methods hit RAM limits and are beaten by O(N) matrix-free methods above about 7k–50k panels even without preconditioning — [Anderson & Ning 2024](https://par.nsf.gov/servlets/purl/10584983)
- An explicit Kutta condition is unnecessary with the Morino wake-shedding approach — [CR-4023](https://ntrs.nasa.gov/citations/19900004884). Prescribed wakes cost about 20% of free wakes and converge easily — [NASA 2016](https://ntrs.nasa.gov/citations/20160007654)
- Vertex-based linear doublets halve the DOFs on triangle meshes but need regular, watertight meshes — [MachLine Modeling](https://github.com/usuaero/MachLine/wiki/Modeling); [Meshes](https://github.com/usuaero/MachLine/wiki/Meshes)
- The surface-vorticity approach (FlightStream) is proprietary. It is reported robust, but still sensitive to adjacent size ratios, extreme aspect ratios and thin TEs — [NASA 2016](https://ntrs.nasa.gov/citations/20160007654)

### Inferences
- **Why not surface vorticity as the core?** It is not openly documented, so it would have to be re-derived. Its known failure modes on bad meshes are similar to those of Dirichlet codes (NASA 2016). Vorticity unknowns are vectors (2 tangential components per DOF) unless carefully constrained, which works against memory goals.
- **Why not Neumann doublet everywhere (like BBun or VSPAERO thick)?**
  - Pros: it handles thin and thick surfaces uniformly and needs no interior.
  - Cons: it needs velocity (hypersingular-type) kernels, which are about 3× costlier per coefficient. It has a singular or nearly singular mode on closed bodies (BBun needs a bordered factorization). It gives a less well-conditioned (non-second-kind) system.
  - Use it only where the geometry forces it.
- **Why constant-strength first?**
  - Robustness: each unknown is tied to one triangle, so slivers and non-manifold edges do not corrupt neighbours' equations.
  - Simplicity: closed-form influence integrals, a single code path for FMM/H-matrix/GPU kernels.
  - Cheapness: the fewest flops per coefficient.
  - Validation: VSAERO, PMARC, CMARC, DUST and APAME have long validation histories.
  - Mitigate the doublet-gradient velocity weakness with least-squares recovery and neighbour cutting at sharp edges.
- **Performance architecture.**
  - Use an H-matrix (ACA) or FMM for the double-layer and single-layer potential kernels. A kernel-independent FMM works because only Laplace kernels are needed.
  - Assemble the near field exactly with analytic triangle integrals, and use it as the block preconditioner.
  - Use GMRES with recycling or block-GMRES for 6 unit RHS.
  - Keep memory O(N) (H-matrix compressed) or O(N) with FMM. Dense direct solves remain viable below about 10k panels (crossover per Anderson & Ning).
- **Geometry pre-processing for STL robustness (essential).**
  - Weld vertices and orient normals consistently (detect inside-out components; MachLine shows these silently produce zero velocity).
  - Classify closed vs open components.
  - Detect near-coincident surfaces and thin TEs.
  - Optionally remesh or merge slivers.
  - Run the automatic TE/separation-edge detector (dihedral + aft-facing + convexity, as in MachLine).
- **Validation plan.**
  - Sphere and ellipsoid (analytic Cp) for convergence vs N, comparing constant and linear modes.
  - Rectangular and swept wings (lift slope, span loading vs VLM/LL, Weber–Brebner/Knight wings as in the MachLine studies).
  - Wing–body (convergence robustness, cf. VSPAERO issue #391).
  - Thin plate / sail (Neumann path).
  - A box or cube (attached-flow windward Cp; document leeward limitations).

### Gaps
- Quantitative per-DOF accuracy figures (constant vs linear on sphere and wing) need to be either retrieved from the Goates dissertation / J. Aircraft paper (blocked here) or generated in-house before finalizing the "accuracy mode" choice.
- I found no published head-to-head of H-matrix vs FMM for aerodynamic panel methods. The choice should be benchmarked. H-matrices also enable fast approximate LU (useful for multi-RHS); FMM has a smaller memory footprint.
