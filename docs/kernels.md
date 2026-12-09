# Panel kernels and their floating-point forms

The kernels live in `src/kernels/` and compile unchanged as C++ (double for the reference backend,
float SIMD batches for the CPU backend), Metal Shading Language and CUDA. This note gives each
formula and the rewrite that keeps it accurate in float.

Notation: a panel has vertices v0, v1, v2 counter-clockwise seen from the fluid, unit normal n into
the fluid, area A and area vector A n. For a field point p, d_k = v_k - p, r_k = |d_k| and
h = n.(p - v0) is the height above the panel plane. Every quantity omits the factor 1/(4 pi).

## Doublet potential: the solid angle

    Omega(p) = integral over the panel of h / R^3 dS

**Van Oosterom & Strackee.** tan(Omega/2) = num / den with

    num = -d0.(d1 x d2) = 2 A h          (taken as -2 (A n).d0: no triple product of long vectors)
    den = r0 r1 r2 + (d0.d1) r2 + (d0.d2) r1 + (d1.d2) r0

One atan2, three square roots. It is cheap but ill-conditioned when p is close to an edge compared
with that edge's length: num and den are then both small differences of terms of size r0 r1 r2.
By the identity num^2 + den^2 = 2 (r0 r1 + d0.d1)(r0 r2 + d0.d2)(r1 r2 + d1.d2), the absolute error
is about 8 eps r0 r1 r2 / |num, den|. Next to a NACA 0012 trailing edge (a sliver 4e-3 by 0.39, the
point 4e-4 off its plane) float gave Omega wrong by 2.5e-3.

**Fan about the foot of p.** Split the panel into the three triangles (q, v_k, v_k+1), q the
projection of p on the plane. For each, with a = d_k, b = d_k+1:

    Omega_k = 2 atan2( sign(h) n.(a x b),  (r_a r_b + a.b) + |h| (r_a + r_b) )

The denominator is a sum of non-negative terms, and r_a r_b + a.b, which cancels when p is near the
edge between its ends, is evaluated as |a x b|^2 / (r_a r_b - a.b) when a.b < 0. Every |Omega_k| is
below pi, so the atan2 needs no branch tracking. It costs three atan2.

**Choice.** The kernel computes van Oosterom's form and switches a lane to the fan when
num^2 + den^2 < 0.01 (r0 r1 r2)^2, which bounds van Oosterom's error at about 80 eps. A SIMD batch
pays for the fan only when one of its lanes needs it, which is rare. At the trailing edge above the
float error drops from 2.5e-3 to 5e-5, about what rounding the geometry itself to float costs.

## Source potential

    S(p) = integral over the panel of 1 / R dS = sum_k a_k F_k - h Omega

with a_k the in-plane distance from the foot of p to edge k (positive inside) and F_k the integral
of 1/R along the edge. F_k uses PAN AIR's branches (Johnson 1980, Eq. D.60): one logarithm, and no
cancellation near the edge line, where the familiar (r1 + r2 + l)/(r1 + r2 - l) form loses about
eps L^2 / g^2. Its gradient is -sum_k nu_k F_k - Omega n, with nu_k the outward in-plane edge normal.

## Doublet velocity

The gradient of Omega is the Biot-Savart velocity of the vortex ring around the panel (Maskew 1987,
Eq. 36), one segment per edge:

    (a x b) (r_a + r_b) / (r_a r_b (r_a r_b + a.b))

with r_a r_b + a.b again replaced by |a x b|^2 / (r_a r_b - a.b) when a.b < 0.

## Wake strips

Each trailing edge a -> b sheds one semi-infinite strip along the unit wake direction e. Its far
vertices project to e on the unit sphere, so its solid angle is the spherical triangle (a^, b^, e):

    tan(Omega/2) = -a^.(b^ x e) / (1 + a^.b^ + a^.e + b^.e)

Its velocity is the bound segment plus two semi-infinite vortex lines, each
(e x r) / (|r| (|r| - e.r)), with |r| - e.r replaced by |e x r|^2 / (|r| + e.r) downstream.

## Far field

Beyond `far_field` panel radii (default 10) a panel acts as a point doublet A n and a point source
A at its centroid c, with r = p - c:

    Omega ~ (A n).r / |r|^3        S ~ A / |r|

relative error O((size / distance)^2). On a 5,120-panel sphere the maximum Cp change against exact
kernels everywhere is 1.7e-3 at 5 radii, 7.2e-4 at 10, 2.7e-4 at 20 and 3.9e-5 at 40.

## Treecode

From a few thousand panels on, distant clusters of panels act through expansions (Lindsay and
Krasny 2001). For a cluster with centre c and a target x, with r = x - c and h = y - c for a point
y of the cluster,

    1 / |x - y| ~ sum over |k| <= p of a_k(r) h^k

where k is a multi-index and a_k are the Taylor coefficients of 1/|x - y| in y about c. They follow
from a_0 = 1/|r| and a_k = 0 for negative indices by the recurrence

    |r|^2 a_k = c_m sum_i r_i a_(k - e_i) - d_m sum_i a_(k - 2 e_i),   m = |k|,
    c_m = (2m - 1) / m,   d_m = (m - 1) / m.

A cluster's moments are the integrals over its panels of the strength times h^k for sources, and,
for doublets of strength mu on a panel of normal n, of mu n.grad h^k = mu sum_i n_i k_i h^(k - e_i).
A flat triangle integrates h^k exactly, up to degree 5, with Radon's 7-point rule; a cluster's
moments are its two children's, moved to its centre by the binomial expansion of (h + d)^k. The
expansion, the moment shifts and the doublet layers are generated as straight-line code shared by
all backends (`tools/gen_expansion.py`, which writes `src/kernels/expansion.hpp`).

Order p = 4 (35 terms). Targets are taken in groups of 32 consecutive panels in the tree's order (a
GPU warp or SIMD-group), sharing one list of clusters: a cluster of radius rho acts on a group of
radius R by its expansion when rho <= theta (d - R), d the distance between their centres, with
theta = 0.4 by default; panels in no such cluster are summed directly, exactly or as points as
above. The truncation error is O(theta^(p + 1)) relative to the cluster's influence.

On a NACA 0012 wing of 128,636 panels, against exact integrals for every pair, the lift coefficient
is within 2.8e-4 (direct sums with point forms from 10 radii: 1.0e-3) and Cp within 7.4e-4 RMS
(9.2e-4) away from the tips and trailing edge. Order 5 gains little.

## Thin sheets

A thin sheet's panel has flow on both sides, so its condition is zero normal velocity at its
centroid (Neumann) rather than zero potential inside (Dirichlet). Its row takes the derivative of
every kernel along q = n (-2 pi / (n . grad Omega_ii)), the normal scaled so that the diagonal is
-2 pi, as a Dirichlet row's is: the vortex rings' velocities, finite at a panel's own centroid, and
the strips' (the Doublet velocity and Wake strips sections above). A sheet's wake strip carries the
sheet's own strength, as it has no lower panel. Sheets carry no sources; the onset flow's normal
velocity goes into the right-hand side. In the far field,

    q.grad (A n . r / |r|^3) = (q . A n - 3 (A n . r)(q . r) / |r|^2) / |r|^3
    q.grad (A / |r|)         = -A (q . r) / |r|^3

and the treecode's coefficients become q . grad_r of the expansion,
b_k = -sum_i q_i (k_i + 1) a_(k + e_i), from the a_k of one order more (`taylor_derivative`, from
the same generator). Each approximation loses an order by the derivative, and the sheet's operator
(hypersingular, as the vortex lattice's is) magnifies the smooth errors that lift is made of: on a
20,480-panel flat plate, point forms from 10 radii cost 0.22% of the lift slope and the treecode at
theta 0.4 0.54%. Sheets' targets therefore take exact kernels out to twice the far-field radius and
clusters 0.6 times as small (`kSheetFar2`, `kSheetTheta` in `src/backends/panel_data.hpp`): 0.02%
and 0.05%. Closed bodies' rows are unchanged; on the CPUs a SIMD batch with both kinds of targets
evaluates both.

The pressures on the two sides follow from the jump mu: the tangential velocity there is the mean of
the two sides' (the velocity of all the singularities at the centroid, plus the onset flow) plus or
minus half the surface gradient of mu. That gradient is Green-Gauss over the panel's edges, with mu
on an edge the mean of its two panels' inside the sheet, the panel's own on a shedding edge (the
wake continues it) and zero on the other open edges (leading edges and tips, where the jump
vanishes). Constant-strength panels with centroid collocation are the vortex lattice shifted by a
quarter panel: exact for the 2D flat plate's lift on any spacing, and first order in panel size
in 3D, where the tips and leading edges are singular.

## Accumulation

Float kernels sum tiles of 256 source panels in float, then add each tile into double (CPU) or a
float-float pair with TwoSum (GPUs without double). With exact kernels everywhere the CPU and Metal
backends match the double reference to 2e-5 relative or better on all three operators.

What remains shows up where the solution is most sensitive. On a NACA 2412 wing of 4,220 panels,
solved to a residual of 1e-10 with exact kernels everywhere, float Cp differs from double by
2e-4 RMS but by 6e-3 to 7e-3 on the last panel before the trailing edge, where the surface gradient
of the doublet strength is taken over a panel a few thousandths of the chord long.

## GMRES on NVIDIA GPUs

The CUDA backend keeps GMRES's vectors on the GPU, in double and in the k-d tree's order of the
panels (the iteration does not depend on the order). Each step downloads only the Hessenberg
column, k (m + 2) doubles. Orthogonalization is classical Gram-Schmidt applied twice. Dot products
and norms are summed in a fixed order, in chunks of 2,048 elements, so a solve repeats bit for bit.

The preconditioner's dense blocks (src/backends/blocks.hpp) are assembled from the float kernels,
factored with partial pivoting and solved in float. GMRES is flexible: it keeps each preconditioned
basis vector and updates the solution from them, so the float factors limit how fast it converges,
not the residual it reaches. On the 129k-panel wing a block solve reads its 300 MB of factors in
0.49 ms on an L40S, near the memory bandwidth, against 2.0 ms for an operator application.
