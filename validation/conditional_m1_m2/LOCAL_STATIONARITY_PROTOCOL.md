# Fixed-point curvature exclusion and prospective 4PL stationarity check

Parent 867dee7566f6ff98bc4fe4c45601c885675bbf2b. Research only.
Bind the six-dataset ledger 0177592e0b7dd33c168e9caaad4502f78aea336266598daa8cef631320268d20.
All historical decisions, U1 and its successful H0 route, original LR,
M1/M2, physical, mapping and independent parity gates, all 699 statuses
and fixed families survive. Never pick a method by the result.

## Authorized mathematics only

Only 3-2 and 3-3 projected H1 evaluations on their 900 pilot subjects.
No optimizer, new data or holdout analysis. Verify the stored projected
coefficients are exactly the H0 embedding of z and use its logged distance
upper in the delta-first chart. H0 fixes delta to zero. Every absolute
item level, mean and SD is within that radius of its stored value, since
a shared level repeats a single coordinate. Intersect the covering box
with the original domain. The direction for the curvature test is in
the full 48-dimensional H1 space, not restricted to the H0 displacement.
Use a fixed smallest-eigenvector proposal from the stored-point common
physical stencil (sign immaterial). Enclose the continuous negative
log likelihood second directional derivative over the box with interval
product rules. If needed use its center plus the norm of its interval
gradient times the radius, mapping the gradient to H0 before taking
the norm. A strictly negative upper excludes recovery by any more exact
metric projection in this ball. Ambiguity is inconclusive. No statement
about other points or maximizing the likelihood. Independent R verification
at the same direction, separate arithmetic proofs.

Use moving Gaussian nodes. Half-strip .45, cutoff 14, reciprocal spacing
32 Python and 34 R. Require a<2, |b|<2, |mu|<1, SD<1.4, SD>0 throughout.
Thus |Im eta|<1.26, both logistic factors have modulus <=1. With
t=|Re z|, each coordinate or fixed direction component bounded by one,
the first and mixed second predictor derivatives are bounded by
12(1+t) and 6(1+t), third zero. Logistic derivative bounds 1,3,13.
For a response factor the first three derivative bounds after removing
(1+t)^order are 13, 462 and 26000 by the chain rule, including g.
Leibniz over 12 factors gives a simultaneous bound 2^30 (1+t)^4
through order three. Use the existing shifted contour and normal tail
inequality with fourth moment bound 32. Its bound is
2^30 [64 exp(.45^2/2)/(exp(2 pi .45 k)-1)
+32 (14^3+3*14+3/14) phi(14)] < 2^-84.
Add arithmetic uncertainty separately. Require positive pattern lower
bounds. No Hessian direction is discarded by one negative witness.

## 4PL design only. Separate approval required for all optimization

All six original H0/H1 returns are fixed seeds for an explicitly labeled
numerical sensitivity analysis, never new independent evidence. Existing
diagnostics show native stationarity but all six common and continuous
scores fail, and each computational wall has strict outward pressure.
Do not pay for repeated starts. No optimizer run is part of registration.

1. First screen the unchanged points with retained interval scores.
Reuse physical equality maps and continuous-normal likelihood derivatives.
No changes to likelihood, constraints, chart, native grid or GH201 check.
Use one analytic pass per distinct point with pattern compression,
shared quadrature tables and all group incidence maps. For 4PL derivatives
use both asymptotes including the correct sign for u versus 1-u.
Scale all scores and information by pilot N. Work with maximization
score s and observed information H. At a feasible box point x use
r = s minus its projection on the outward normal cone at the exact face.
Keep the existing activity diagnostics separately.

2. Cheapest exclusion before a step. On the exact active face find a
verified neighborhood of radius R in free coordinates, with all remaining
slacks positive and interval free curvature H_FF >= kappa Id > 0.
If ||s_F|| < kappa R the face maximizer lies strictly inside the ball
and within rho=||s_F||/kappa. This follows from the inward gradient
on the sphere and strong monotonicity. If for every active row its
outward signed score exceeds rho sup ||H_iF|| over that face ball, the
sign persists at this maximizer. It is a strict constrained local maximum
by strict complementarity and free curvature. A computational wall
therefore remains disqualifying on this local branch. Stop that branch.
Do not assert global exclusion. Free blocks here serve only a proof,
never a replacement for the required full information diagnostics.

3. Otherwise, if separately authorized, propose one coupled physical
Newton correction by solving H_FF h_F=s_F on the current exact face,
h_A=0. Certify the linear residual. Only use verified positive free
curvature. If a strictly inward multiplier requires release, include
that coordinate and resolve the coupled system. No sign guessing,
coordinate clipping, ridge or inverse fallback. Limit steps at the
first physical blocking bound, move exactly to it on a blocking step
and bind tied coordinates together. Require a feasible strict ascent
direction and verified actual continuous likelihood improvement.
If these checks cannot be proved stop unresolved. No second accepted
step, restarts or tuning in this minimal study. A failed one-step
correction is not an impossibility result.

For a nonblocking step and unchanged active signs the residual on F
is bounded by ||s_F-H_FF h_F|| + L||h_F||^2/2 for interval Hessian
Lipschitz constant L on the segment. Direct endpoint score verification
is generally cheaper than bounding L. On a certified strongly concave
feasible patch containing the relevant maximum, total likelihood loss
is <= N ||r||^2/(2 kappa) by the supporting quadratic. No global claim.

4. Never infer simultaneous stationarity from continuous correction.
On shared free coordinates, a native/common score gap > 2e-5 per person
excludes joint KKT at that point by triangle inequality. Exclusion
throughout a neighborhood requires subtracting the certified variation
bound R sup ||H_native,i - H_common,i|| and showing the coordinate
stays free under both activity rules. No gate is traded for another.
Every correction requires all original per-fit and paired checks in
their own roles, including no computational wall, original KKT <=1e-5,
positive stable information, condition <=1e8, provenance and parity.
No promotion of the old fits. An unresolved or persistent wall refuses.

Independent verification plan: Python fixed-theta normal-density jets,
R moving-node item jets and directed MPFR with the candidate-specific
strip and higher derivative majorants. Enclose all group scores, full
information, wall signs, slacks and solve residuals, verify eligibility
independently, then check same-input native and common grids and existing
parity limits. Keep all failures and costs. Require a separate executable
freeze including certified neighborhood radii before any 4PL correction.
No production changes or resumed screen.
