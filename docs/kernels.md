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

The denominator cancels when p is close to the edge between its ends (a^ and b^ nearly opposite).
Multiplying through by g = 2 r_a r_b, with l = b - a and S = r_b a + r_a b:

    tan(Omega/2) = g e.(l x w) / (|S|^2 + g S.e)

since r_a r_b + a.b = |S|^2 / g. Here w = a + alpha l, alpha = -a.l / l.l, is p's offset from the
edge's line, and S = (r_a + r_b) w + k l with k = r_a (1 - alpha) - alpha r_b, taken between the
ends as w^2 (1 - 2 alpha) / (r_a (1 - alpha) + alpha r_b), which does not cancel. The kernel uses
this form where 1 + a^.b^ < 0.1, with w formed from the two-float positions below: in float, w is
otherwise the rounding error of the edge vector l, and points just upstream of a trailing edge
landed on the wrong side of the wake.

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
theta = 0.4 by default, or when that holds for the ball about each of the tree's leaves' targets
in the group (a group that straddles two distant subtrees, such as the last plain rows and the
first Neumann rows, would otherwise sum most of the mesh directly); panels in no such cluster are
summed directly, exactly or as points as above. The truncation error is O(theta^(p + 1)) relative
to the cluster's influence. NVIDIA GPUs build these lists themselves, a warp per group walking the
tree with the same tests in float: a pass counts each group's lists and a second writes them.

Wake strips have a tree of their own, over their trailing edges, with expansions in the frame
(u1, u2, e) where they stream along z = e. A strip of unit doublet strength sheds a line of doublets
from each point of its edge, and a semi-infinite line source integrates to G = -ln(R - z); a
cluster's potential at x = c + r is sum_k b_k(r) m_k, with b_k the Taylor coefficients of G(r - h)
(generated with the panels' expansion) and m_k the moments of the doublet layer along its strips'
edges, of normal l x e. The series converges with the cluster's radius over x's distance from the
ray c + s e, s >= 0, which takes the place of d in the test above, at half the opening angle:
downstream the strips look like lines of two-dimensional doublets, whose expansions err about 3.5
times as much as a panel cluster's at the same ratio. Each strip's unit moments about each of its
clusters' centres are tabulated once, so a cluster's moments for any strengths are a weighted sum.

On a NACA 0012 wing of 128,636 panels at 4 degrees, against exact integrals for every pair (M4 Max
GPU), the lift coefficient is within 1.5e-4 (direct sums with point forms from 10 radii: 9.2e-4)
and Cp within 1.6e-3 RMS (1.7e-3) away from the tips and trailing edge. Fine meshes of thin wings
feel it more: on a NACA 0004 wing of 16,600 panels the circulation is 0.42% below the double
reference's at theta 0.4, 0.20% at 0.3, and within 0.12% with direct sums. On one of 32,396 panels
the lift is 0.36% low at theta 0.4, 0.15% at 0.3, 0.04% at 0.25 and 0.016% at 0.2; direct sums
with point forms from 10 radii leave 0.08%, exact integrals for every pair 0.004%. Theta 0.25 (the
command line's `--accuracy high`) costs about 40% more on CPUs and 36-55% on the M4 Max GPU. Order
5 (56 terms) cuts the treecode's error about threefold for 39% more time per operator on CPUs and
22% on Apple GPUs; order 4 stays the default.

Field points (`velocity_at`) take the treecode at any mesh size, as they far outnumber the panels:
below the solve's threshold the backend builds a tree for them alone. They are sorted along a
Z-curve (Morton keys about one cell per point and three levels finer, by a parallel radix sort, on
the GPU itself on NVIDIA GPUs) and taken in groups of 32. A group's parts are its runs of points
within one cell of the curve's octree, and a cluster acts on the group when the test above holds
for the ball about the group or about each of its parts. The CPU builds each group's list as for
targets. GPUs walk the tree per warp or SIMD-group instead, each lane finding its part's ball by
warp reductions, so all lanes take the same branch, as the CPU's lists would. A cluster's moments
for the field are its doublet layer's less its source layer's, in one upward pass on GPUs, and the
velocity is the gradient of the expansion; the wake strips act through their tree likewise. The
points' frame (the body's origin, the compressibility stretch) and the velocity's (the onset flow
and the rotation) are affine maps that each backend folds into its own passes over the points.

Groups of points about the body can take a hundred times the mean group's work, near thousands of
panels, and they come in runs of neighbours along the curve. GPUs give each warp of a thread block
groups far apart, and queue the exact kernels of panels near only some of a warp's points until 32
can run one to a lane, rather than holding the warp panel by panel while its other lanes wait.

## Neumann rows: thin sheets and trailing edges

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
and 0.05%.

Closed bodies' panels near a thin trailing edge take Neumann rows too, with the normal velocity
from inside. There the two surfaces are closer than a panel's size and their Dirichlet rows nearly
the same equation, the mean of the two sides' mu, so the jump that carries the lift rests on their
small differences, and on how the two surfaces' triangles line up: a NACA 2412 wing's lift
differed by 10-20% between three ways of splitting its quads. The panels within three vertex steps
of a shedding edge whose normal is within 60 degrees of the direction across it (the difference of
its two faces' normals, carried along with the steps) take them; a wing tip's cap does not, as the
trailing vortex leaving the edge's end would drive the velocity at its centroids. Their own
source's normal velocity is its inner limit, 2 pi sigma q.n. The lifts then differ by 3.1% at
1,628 panels and 0.8% at 154,876.

Alone, these rows have the opposite fault: equal strengths on the two surfaces cancel in them. Where
the edge is thin against its panels the system is nearly singular, and a mesh that excites it
converges to nonsense: NASA's Common Research Model at 0.26 million panels lifted -437, and -72 with
its vertices moved by 0.01 mm. So each row i adds, for every edge it shares with a panel j,

    (Phi_i + Phi_j) / 2

where Phi is the Dirichlet row, the potential inside at a panel's centroid, which sees what the
surfaces share. Its error alternates between the two triangles of a quad where the other surface is
split along the other diagonal, and cancels in the sum; a panel's own potential alone costs 5-9% of
the lift there. Neighbours with Dirichlet rows of their own add nothing (their Phi is zero), and
edges shorter than a quarter of either panel's longest do not count: the panel across one lies far
off for the space between the surfaces, outside the preconditioner's block. The weights on the
potentials are symmetric, so the transposed operator takes the same sums of lambda. The backends
evaluate these potentials as further Dirichlet targets after the others (`PanelData::rows`).

Neumann rows' targets come last in the k-d tree's order (the root's right subtree), so SIMD
batches and GPU groups rarely mix the two kinds. The GPUs run each operator's kernels without the
derivatives over the other targets and with them over the Neumann rows' in a launch of their own,
split further over the source panels as it has few targets: on an L40S this made the 128,636-panel
wing's operators 22-35% faster than with every target taking the derivatives.

The pressures on the two sides follow from the jump mu: the tangential velocity there is the mean of
the two sides' (the velocity of all the singularities at the centroid, plus the onset flow) plus or
minus half the surface gradient of mu. That gradient is Green-Gauss over the panel's edges, with mu
on an edge the mean of its two panels' inside the sheet, the panel's own on a shedding edge (the
wake continues it) and zero on the other open edges (leading edges and tips, where the jump
vanishes). Constant-strength panels with centroid collocation are the vortex lattice shifted by a
quarter panel: exact for the 2D flat plate's lift on any spacing, and first order in panel size
in 3D, where the tips and leading edges are singular.

## Positions in float

Float rounds a coordinate to 6e-8 of its size, and the solver works in a frame centred on the mesh,
so a position is known to about 6e-8 of the mesh's size. A wing's trailing-edge panels are much
smaller than that allows for: on a 16,600-panel NACA wing the last panels are 1e-4 chord wide and
the two surfaces 1e-5 chord apart, and differences of float positions made the lift 1.1-1.6% too
high. So the fast backends (src/backends/panel_data.hpp) hold

- each panel's reference point c, its centroid rounded to float, and its vertices as float offsets
  o_k from c, with the offsets' rounding errors kept apart (PanelLo) for the precise path below;
- each target and field point as two floats, p + p_lo, about 48 bits;
- each wake strip's start a and edge vector l as two floats each, and 1 / |l|^2.

A kernel takes the target's offset from the panel, dd = (p - c) + p_lo, and the vertices relative
to the target, d_k = o_k - dd. These are as precise as the panel's own size and the distance
between them allow, wherever the panel is in the mesh.

The solid angle's fan form (above) still needs the point's position relative to an edge to a few
digits. Within 1e-4 of the scale of a singular configuration (num^2 + den^2 < 1e-8 (r0 r1 r2)^2,
which by the identity above means the point is next to one of the edges, between its ends) the
kernel recomputes the lane from the 48-bit positions: in double on CPUs, in float-float on Apple
GPUs, which have no double (`solid_angle_ff`). Fewer than 0.1 pairs per target take it on a wing. On
NVIDIA GPUs either form in the kernel took registers from every thread and made the operator 20%
(double) or 8% (float-float) slower, so there the host corrects those pairs instead
(`precise_pairs`, `correct_precise`): it finds every pair that may need it, in double and with a
margin of 100 over the kernel's test, has the GPU evaluate them with the kernel's own exact
function (one out-of-line function for every kernel, so the values match), and adds each one's
difference from the double value after every operator, as a sparse matrix.

The exact source kernel loses accuracy with distance from a sliver, about eps r / w for width w,
while the point form gains it. A CPU SIMD batch of targets therefore picks exact or point form per
lane for sources; the solid angle is accurate at any distance, so a batch with any lane in the near
field evaluates exact doublets for all.

On NACA 0004, 0012 and 2412 wings of 16,600 panels the lift is within 0.09% of the double
reference's with direct sums, on every backend. The operator costs 7% more on CPUs and the same on
GPUs; on NVIDIA GPUs the search for the pairs makes a first solve's set-up 6-10% longer.

## Accumulation

Float kernels sum tiles of 256 source panels in float, then add each tile into double (CPU) or a
float-float pair with TwoSum (GPUs without double). With exact kernels everywhere the CPU and Metal
backends match the double reference to 2e-5 relative or better on all three operators.

What remains shows up where the solution is most sensitive. On a NACA 2412 wing of 4,220 panels,
solved to a residual of 1e-10 with exact kernels everywhere, float Cp differs from double by
2e-4 RMS but by 6e-3 to 7e-3 on the last panel before the trailing edge, where the surface gradient
of the doublet strength is taken over a panel a few thousandths of the chord long.

## GMRES and its preconditioner

The CUDA backend keeps GMRES's vectors on the GPU, in double and in the k-d tree's order of the
panels (the iteration does not depend on the order). Each step downloads only the Hessenberg
column, k (m + 2) doubles. Orthogonalization is classical Gram-Schmidt applied twice. Dot products
and norms are summed in a fixed order, in chunks of 2,048 elements, so a solve repeats bit for bit.

The preconditioner's dense blocks (src/backends/blocks.hpp) are assembled from the float kernels,
factored with partial pivoting and solved in float. Their cores are the leaves of a k-d tree of the
panels alone, not the operators' tree, which keeps the Neumann rows apart and would cut each
trailing edge's panels from their neighbours (33 iterations on the 128,636-panel wing against 20). GMRES is flexible: it keeps each preconditioned
basis vector and updates the solution from them, so the float factors limit how fast it converges,
not the residual it reaches. On the 129k-panel wing a block solve reads its 300 MB of factors in
0.49 ms on an L40S, near the memory bandwidth, against 1.8 ms for an operator application.

Apple GPUs share the host's memory, so GMRES stays on the host there and only the blocks are the
GPU's: assembled, factored and solved by the same algorithms, with the vectors read and written in
the unknowns' own order. Threadgroup memory (32 KB) holds the LU's panel but not U's new rows, so
each thread of its trailing update takes 4 x 4 entries at a time, reading the panel's rows four at
once and U's from the block's matrix: three times as fast as an entry at a time (M4 Max, the 12k-
and 37k-panel wings' blocks: 4.7 and 9.7 ms against 1.5 and 3.3). Against the near-field ILU the
blocks cut the wings' iterations by a quarter to a third (12 against 19 at 12k panels, 20 against
28 at 129k) and their repeat solves by a third (129k: 121 ms against 181). Their factors take 4
cap^2 bytes per block, 1.2 GB for the 329k-panel wing; where they would take more than half the
GPU's working set the backend leaves preconditioning to the host's ILU. The CUDA LU's trailing
update now takes 4 x 4 entries a thread too, its panel and U's new rows both in shared memory:
13-26% faster on an A10G (the 329k-panel wing's blocks: 31.0 ms against 36.7).

CPUs use the same blocks, with GMRES on the host. Each block is assembled by the operator's SIMD
kernels, a batch of its rows (their targets gathered) against each of its columns, then factored
where it lies while it is in cache: right-looking LU by panels of 16 columns, the trailing update
in register tiles of two SIMD batches of rows by four columns, the rows padded to a multiple of 16
so every batch is whole. M^-1 reads each block's factors once, solving its triangles 16 columns at
a time. On an M4 Max's CPU the 129k-panel wing's blocks build in 66 ms (the ILU at radius 2,
which CPUs used before, in 108) and apply in 2.0 ms (1.4), against 47 ms for an operator
application. The wings' iterations fall from 16, 20, 24 and 28 to 12, 17, 20 and 26, the GPUs'
counts; first solves are 36, 19, 14 and 8% faster and repeat solves 27, 12, 12 and 7%. On a
c7i.8xlarge (AVX-512) first solves are 43, 49, 35 and 21% faster. Blocks of 512 and 768 panels
take the 129k-panel wing to 17 iterations, but twice the memory, and no less time for a first
solve. Where the factors would take over a quarter of the machine's memory, the ILU takes their
place.
