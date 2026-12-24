# Translated conditional DIF — continuous likelihood and Gaussian tail enclosures

Research protocol, based on 7bda8e46d4f21ef6fbf08f692ef5dd82af575b12.
Read with CONDITIONAL_CALIBRATION_RESEARCH_PROTOCOL.md and the frozen
FIXED_GEOMETRY_ALGEBRA.md. This supplement registers derivations and a future
deterministic audit only. No inference, fitting, workflow or gate changes.

Keep the registered embedded-null H1 chart, genuine-face signs (g,1-u),
all m=12/24 coordinates, d=1,2,4, and planned Holm M=2/6. In this document
the translated pointwise Gaussian result is an input. Nothing here implies
uniform LAN, conditional validity given estimated geometry, or finite-sample size.

## M1. A local error budget

Use independent people, fixed groups of positive limiting proportions, 12 fixed
binary items and a fixed regular true null. Restrict the argument to a small
compact neighborhood on the feasible side, away from non-genuine walls,
with finite group means and positive finite SDs. Each of the finitely many
continuous-normal pattern probabilities has a positive local minimum. Assume
identification, nonsingular full chart information, and localization of BOTH
constrained and alternative optimizations. The reference metric is unchanged.

Let L be the continuous log likelihood and Q a single smooth numerical rule
used throughout the local comparison. At a feasible root-n center c in the H1
chart put e=(Q-L)/n, b=sqrt(n)||grad e(c)||, and let E bound ||Hess e||
on the feasible ball of radius H/sqrt(n). Norms are Euclidean/operator.
Integrating along the segment proves, for ||h||<=H,

    |n[e(c+h/sqrt(n))-e(c)]| <= H b + H^2 E/2
    ||sqrt(n) grad e(c+h/sqrt(n))|| <= b + H E.

Thus b=o_p(1), E=o_p(1) suffice. For the two suprema in the same ball
the LR error is at most 4(H b + H^2 E/2), plus twice the two optimization
losses. The common additive offset cancels. A different rule for each fit
cannot use this cancellation unless its relative offset is also bounded.
If only center Hessians are available, E <= ||Hess e(c)|| + H M3/sqrt(n)
for a bound M3 on the third derivative norm of e. No shrinking scientific
tolerance is inferred from a fixed KKT or likelihood agreement diagnostic.

At a random center use simultaneous deterministic enclosures, not an
independence argument. For pattern r with empirical frequency f_r (including
group weights), enclose the integrals p,p',p'' and use

    grad log p = p'/p
    Hess log p = p''/p - (p'/p)(p'/p)'.

Require strictly positive lower endpoints. Form differences from numerical
ratios, sum with f_r BEFORE taking norms, and use interval midpoints plus
radii to retain cancellation. A cheaper first check needs only p,p' at c.
For asymptotic information consistency it suffices to establish uniform
consistency of the first two derivatives on a fixed neighborhood. A finite
certificate can use center Hessians plus the third-derivative bound above.
For example per pattern ||D^3 log p|| <= U3/l + 3 U2 U1/l^2 + 2 U1^3/l^3
if p>=l>0 and derivative norms are bounded by Uk. Sum for both rules.
Reuse node traces across patterns, compress identical responses, and
accumulate contracted derivatives before forming dense matrices where valid.

Use one common root-n center for the nested hypotheses. For the efficient score, let W=I_eta,phi I_phi,phi^{-1}, using per-person
information and normalized scores z. If the nuisance block has lower
eigenvalue a>0 and the full perturbation is <=E<a, then

    ||Wq-W|| <= E(1+||W||)/(a-E)
    ||zq_eff-z_eff|| <= (1+||Wq||) b + ||Wq-W|| ||z_phi||.

This follows by subtracting Wq Iq_phi,phi = Iq_eta,phi from the exact
equation. The Schur error is <= E(1+||Wq||)+||Wq-W|| ||I_phi,eta||.
Apply the original chart transform before profiling. Use verified solves.
A small projected score cannot substitute for a raw H1 score.

### Cheaper finite-alphabet bias check

At the true parameter, using conditional pattern probabilities within group,
the numerical expected score is exactly

    sum_r (p_r-q_r) grad log q_r

because sum q_r=1. This holds for normalized GH, not an unnormalized
truncation. Bound this vector directly, or sum absolute probability errors
times numerical score norms. For deterministic rules, its norm must be
o(n^{-1/2}) as a sufficient bias condition, while stochastic centered score
error needs only o(1) per-pattern score differences by the finite multinomial
CLT. The same argument works for data-selected rules under simultaneous
bounds over the selection set since the vector of empirical frequency errors
is O_p(n^{-1/2}). Require local Hessian consistency as well. To replace
the unknown true point by a root-n center, the derivative of this bias
must be o(1) locally, which follows from uniform convergence of p,q and
their first two derivatives and positivity. This route avoids a high-accuracy
Hessian certificate at the score rate.

### Constructive rule with controlled error

Use standard-normal z and theta=mu+sd*z, differentiating in original physical
parameters. This is an integration variable change for the continuous model.
It does not equate fixed-node reweighting to moving GH at finite order.

For a strip |Im z|<=s with s max_j(a_j sd)<pi/2 over the neighborhood,
both logistic factors have modulus <=1, since Re exp(±eta)>=0.
Each response factor is a convex combination of 0,1 and a logistic factor.
Thus the product F has modulus <=1. Physical derivatives of orders 1..3
have polynomial majorants in |Re z| by the product rule, L'=L(1-L),
and the affine theta map. Obtain coefficients by interval automatic
differentiation with absolute-value polynomial majorants for each jet.
For fixed-grid native reweighting one may instead enclose the continuous
reference by this moving-variable method and compare actual native jets.

For a jet G bounded by P(|Re z|) on the strip, a real-line trapezoid with
spacing h and indices -J..J has absolute integral error at most

    2 exp(s^2/2) E[P(|Z|)] / (exp(2 pi s/h)-1)
    + 2 integral_{Jh}^infty P(x) phi(x) dx.

Require Jh beyond the decreasing region of every monomial times phi.
Proof: periodize phi G, whose Fourier coefficients at 2 pi k/h equal
the Fourier transform divided by h. Shift the integration contour by s
toward exponential decay. Gaussian tails kill the vertical sides and
the nonzero frequencies sum geometrically. Bound omitted grid tails by
the decreasing integral. Gaussian moments follow by integration by parts.
Add directed-rounding errors for all evaluations and reductions separately.
For values P=1. The bound requires no empirical convergence extrapolation.

Spacing proportional to 1/log n with 2 pi s/h >= (1/2+c) log n and
Jh >= sqrt((1+2c) log n), fixed c>0, gives o(n^{-1/2}) for each fixed jet
up to polynomial log factors in O((log n)^{3/2}) nodes. Increase arithmetic
precision as needed. This is a sufficient rate, not an optimality claim.
A normalized reference requires enclosing the mass denominator as well.

### Adaptive GH option

GH order comparisons alone are insufficient. One direct proof for moving
standard-normal q-node GH uses Chebyshev approximation on [-L,L], L=4 sqrt(q).
All nodes lie inside by the Hermite Jacobi matrix row-sum bound 2 sqrt(q).
Choose ellipse parameter rho with L(rho-rho^{-1})/2=s. For strip bound
M=P(L(rho+rho^{-1})/2), truncate at degree q. Coefficients are bounded
by 2 M rho^{-k} by the Laurent contour formula. Polynomial exactness and
positive normalized weights give error at most

    4 M rho^{-q}/(rho-1)
    + E[1{|Z|>L} (P(|Z|)+2 M(q+1)(2|Z|/L)^q)].

Indeed outside the interval |T_k(x/L)| <= (2|x|/L)^k. The last polynomial
tail decays exponentially by the Gaussian moment bound, and the first term
is polynomial times exp(-Omega(s sqrt(q))). Thus q=C(log n)^2 with C
sufficiently large works on a fixed strip. Include actual node/weight and
roundoff errors. This proof does not establish the same rate for native
fixed-grid reweighting. Cheapest candidate audit: compare the actual native
center score to the certified continuous reference, reuse existing pattern
jets and refine only unresolved errors. Choose one rule for the neighborhood
and both hypotheses, or certify common-reference increments separately.
A failed comparison blocks transfer. Re-evaluating a bad maximizer cannot
repair its optimization loss.

### Localization and falsification

A sufficient route to root-n consistency is a separated population maximizer,
uniform objective convergence on a compact localization set with no escape,
local negative curvature of order n, O_p(sqrt(n)) raw score at truth,
and o_p(1) optimization loss. Comparing with the feasible truth gives
n k ||t||^2/2 <= O_p(sqrt(n)) ||t||+o_p(1) for the estimation error t
and fixed local k>0. Local approximation alone cannot exclude distant modes.
Fixed-order GH error, fixed FD steps and fixed optimizer tolerances are not
by themselves vanishing-error proofs.

Minimal counterexample: true Bernoulli p(theta)=theta near 1/2, numerical
q(theta)=theta+epsilon for a fixed small nonzero epsilon. Two numerical
rules can coincide exactly while expected score at truth is
-epsilon/[q(1-q)]. Normalized bias diverges as sqrt(n). This falsifies the
agreement implication, not a specific archived fit.

## M2. Certified conditional Gaussian tails

Fix the computed geometry for the conditional experiment. Write the translated
set K=H{w>=l}, H invertible, l finite. No observed face selection. Define
q0=dist^2(y,K), and

    T(x)=||x||^2+q0-min_{u, w>=l} (||x-u||^2+||y-Ru-Hw||^2)

where the minimum covers the sum of both squares and u is unrestricted.
Use the direct primal and dual bounds below even if a solver reports success.
With a dual b satisfying H' b<=0, a lower bound on the minimum is

    D_b(x)=2 b'(y-Rx-Hl)-||b||^2-||R'b||^2.

Proof: minorize the second square by 2 b'(y-Ru-Hw)-||b||^2 and minimize
in w and u. Equality holds at the optimal second residual b, with
u=x+R'b and complementary slackness. For q0 use the same bound without
u or R. A feasible dual can be parameterized by solving H'b=-v, v>=0.
Verify the solve by interval enclosure of the exact solution, so zero
multipliers pose no sign ambiguity. Parameterize feasible primals by w=l+t,
t>=0. Obtain outward bounds qL,qU once. No estimator parameter is moved.

For a feasible primal (u,w) and dual b computed at a cell center c, globally

    L(x)=2 x'u-||u||^2+qL-||y-Ru-Hw||^2 <= T(x)
    T(x) <= U(x)=||x||^2+qU-D_b(x).

The lower bound is affine. The upper bound is a ball quadratic. At c the
width equals the two primal-dual gaps. If g is the alternative gap, completing
squares gives ||u-c-R'b||<=sqrt(g). Hence on a radius-r cell

    U(x)-L(x) <= qU-qL + (sqrt(g)+r)^2.

This second-order width avoids a generic first-order Lipschitz penalty.
Reuse any verified supporting pair in neighboring cells. For a box, maximize
U and minimize L by coordinate endpoints. With threshold [a,b0], count
min L>=b0 as certainly in the tail and max U<a as certainly outside.
All tests use directed rounding. Retain every unresolved box.

### Cheap deterministic algorithms

* d=1: T has minimum zero at x0=-R'(y-Proj_K y), from the derivative
  condition at u=0. For positive threshold t the two roots lie one on each
  side within sqrt((1+||R||^2)t) by strong convexity. Enclose x0 using
  the null gap (projection error <=sqrt(gap)), then verify endpoint signs
  and bisect using L,U. At equality retain a bracket or use adjacent probes.
  Evaluate the two normal tails by enclosed erfc. At threshold zero p=1.
* d=2,4: truncate to [-A,A]^d with explicit outside Gaussian mass. First use
  whole boxes with product Gaussian mass. Split the largest uncertain mass
  with a fair refinement rule. Reuse projections, factor H, and use verified
  primal-dual gaps of order r^2 or smaller on boundary cells. A safe lower
  tail bound sums certainly-in masses. A safe upper bound is one minus
  certainly-out masses, including all unresolved and exterior mass.
  For accuracy use outward sums of positive contributions, including the
  outside upper bound. Do not renormalize or discard unresolved mass.
* Optional faster boundary step: on a centered box replace ||x-c||^2 in U
  by r^2, leaving an affine upper bound. Both tail cuts now clip a box
  by a halfspace. Use inward/outward rational affine cuts accounting for
  coefficient radii over the box. Integrate the clipped volumes with
  a bounded Gaussian density remainder. For example triangulate exactly,
  integrate the affine Taylor density at c using volume and first moments,
  and add/subtract volume times r^2 sup||Hess phi_d||/2. Here
  Hess phi_d=(xx'-I)phi_d. Intersect with trivial mass bounds.
  This step is optional. Plain interval boxes are an independent reference.

For exact input and increasingly precise arithmetic, convergence follows
by shrinking boxes and gaps, continuity and the frozen null-level-set result.
Grow A and drive total rounding error to zero. A nonzero threshold interval
leaves genuine uncertainty. For an exact positive threshold the compact
level surface has nonvanishing gradient by strong convexity. Thus a linear
cut sandwich of width O(r^2) confines the uncertain strip to O(r^2) mass
on a fixed compact domain with bounded overlap. No CPU guarantee follows.
The observed LR threshold must come from the unchanged objective, never
from calibrating a substituted statistic. The bound certifies only the
Gaussian integral for the supplied geometry and threshold. For uncertainty
in geometry, enclose all coefficients and solves simultaneously or refuse.
It does not certify the response-model approximation.

A cheaper first rejection screen is U(x) with b=0, giving
T(x)<=||x||^2+qU. Hence a chi-square-d survival at t-qU when positive
is a rigorous conditional upper bound (otherwise one). This is a derived
inequality, never an ordinary LR reference or a fallback after failed gates.
Only use screening inside a valid Gaussian enclosure. No minimum with the
existing unconditional envelope is justified without a separate proof.

For a finite deterministic quadrature of point indicators, choose R=0
and a threshold beyond all sampled squared radii. Two rules can both return
zero despite a strictly positive Gaussian tail. Agreement cannot certify it.

### Decision semantics

Propagate both endpoint vectors through ascending fixed-M Holm with cumulative
maxima. Its adjusted values are coordinatewise nondecreasing (equivalently
use the closed Bonferroni representation). Keep missing slots at one internally.
Use M=2 per three-group family, M=6 per pooled pairwise family. Any future
decision requires the registered gates. Record ambiguity when endpoints
disagree. With mathematical upper endpoints, an arbitrarily stopped refinement
remains conservative. A nonvanishing unresolved interval can cost power.
No p-value or decision is authorized here.

## Minimum independent executable audit, prospective only

1. Freeze analytic fixtures, arithmetic precision policy and code hashes
   before execution. Use Python interval/ball arithmetic and an independent
   R MPFR implementation with explicit outward rounding, including transcendentals.
   Plain double precision is diagnostic only. No response generation or fits.
2. M1: check a constant and a symmetric logistic integral against exact
   identities. Then take 12 items j=0..11 with a=1+.02j, b=-1.1+.2j,
   g=.1, u=.9 (3PL u=1), means 0,-.4,.4 and SD 1,1.1,.9. Include g=0,
   u=1 and simultaneous faces. Use all-zero, alternating and all-one patterns.
   Compare Python strip sums with R interval Taylor integration on finite
   panels plus Gaussian moment tails. Verify values, physical first and
   second derivatives, a contracted third-derivative bound and scaled local
   increments. Independently bound actual native GH61 and moving GH201 errors.
   Include the Bernoulli bias trap. Retain wide intervals as unresolved.
3. M2: d=1,2,4 crossed with m=12,24. Check R=0 analytically and the frozen
   one-dimensional e1 example at t=2,4.5. For coupled cases use H=I+ones(m,m)/(3m),
   R_ij=(-1)^(i+j)/(i+j), y_i=(-1)^i/i, l_i=0 for odd i and -2 otherwise
   (indices start at one), t=2,4.5. Python uses simultaneous bounded least
   squares and box cuts. R eliminates u analytically by solving with I+R'R,
   minimizes the remaining weighted nonnegative problem and independently
   encloses Gaussian mass by boxes or slices. Check primal/dual feasibility,
   bracket containment at analytic anchors and consistency of independent
   enclosures. Include deliberately loose solves, a missing Holm member,
   exact ties and the finite-node zero-tail trap. Record interval widths,
   projection counts, CPU and RSS, including unresolved cases.
4. For a finite validation run use a predeclared resource cap and report
   achieved bounds. Never convert overlap alone into accuracy. Existing
   frozen arithmetic tolerances remain unchanged. No geometry-conditioned
   finite-sample validity, uniformity, power dominance or release claim.
