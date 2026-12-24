# Archived optimizer certificates

Research starting at e233a0a5. See OPTIMIZER_REGISTRATION.md and
TUBE_REGISTRATION.md. Only the four physical own-chart objectives are
examined. The empirical failures at embedded H0 in H1, earlier Fisher
certificates, genuine face counts, hypothesis constraints and historical
statuses are unchanged. Neither the proof locations nor their derivative
enclosures are proposed replacement estimates.

## Construction

Write f=L/n for the continuous-normal average log likelihood (n=2000).
Use the same unshifted H1 or restricted H0 chart as archive_cert.py.
In particular the fourth item parameter is 1-u. The score and J=-f''
at the archived point c come from the retained intervals, checked against
the recorded byte hashes. Let T be the binary64 inverse Cholesky proposal
from the midpoint. Verify ||T J(c) T' - I|| <= e < 1 by interval row sums,
so T is nonsingular. No trust in factorization accuracy is necessary.
Use coordinates c+T'v. Normal distances are bounded by ||T(s-a)|| for
any exact outward normal a, with s the physical average gradient. Only
exact zero genuine distances permit nonpositive multipliers. The initial
ellipsoid at twice this residual divided by 1-e had rectangular envelopes
too wide to certify positive curvature. All four failures remain recorded.
They do not prove any curvature sign change.

For the registered linked proof choose h by fixed degree-three formal
coefficient extraction at c. Specifically use a zero polynomial on the
active slots. In the other slots set the first coefficient to the
solution of the center positive-block equation with right side s. For
degrees two and three take the coefficient of the score using only
lower-order terms, then solve with the same matrix. Sum the coefficients
as a proposed geometric displacement. Only the archived input point is
used in the polynomial algebra. No nonlinear solve, replacement fit,
convergence rule or adaptive optimization trajectory. The certificate
would be valid for any h passing the independent checks. In particular
there is no assumption about convergence of a formal series. All active
coordinates and cross terms are in the full curvature and score checks.

At q=c+h enclose f and its full gradient. Let r bound the transformed
normal residual there. Take B=max(1e-10,up(2r)) as in the supplement.
Prove uniform curvature on the **convex** feasible intersection of

    c+t h+T'v,    0 <= t <= 1,  ||v|| <= B.

This includes relative neighborhoods of both endpoints. Coordinate widths
are B times the corresponding column norms of T. Active coordinates
have zero displacement in h. Every other coordinate stays inside the
model's bounds throughout. Hence for any feasible v the entire linked
segment is feasible. The tube has full ambient dimension, even though
it can be extremely thin. It does not contain the entire initial ellipsoid.

## Verified interpolation

The matrix of interest is A(t,v)=T J(c+t h+T'v) T'. At 12 fixed
near-Chebyshev dyadic nodes (see tube.py) bound all entries simultaneously
for every allowed v by interval evaluation on the containing rectangle.
Use the end cap calculation for the last node. For each node take an
entrywise absolute majorant D of A-I. For any computed strictly positive
weight vector w, max_i (Dw)_i/w_i bounds the operator norm of the true
symmetric difference, by weighted maximum norm and spectral radius.
All upper quotients are outward. This is not an eigenvalue assumption.

For real unit direction d and fixed v extend the log likelihood to
complex parameters c+t h+T'v+zeta T'd for |t|<=10, |zeta|<=1e-7.
The bound in exterior.py allows independent absolute coordinate changes
10|h_i| + (B+1e-7)||T[:,i]||. Use the moving standard-normal variable.
For a real baseline logistic predictor eta, L=logistic(eta), F=1-L,
let b bound the predictor change and Q=exp(b)-1. Directly using either
exponential form gives

    |Delta L| <= LF Q / (1-min(L,F) Q).

The denominator is verified positive. For either response value bound
factor variation by F dg + L du + (u-g+dg+du)|Delta L|, using absolute
radii dg,du. Propagate the product difference by
D_new = D(old_factor+change)+old_product*change. Integrate this positive
upper bound by suprema on bins of width 1/64 on [-12,12]. For the tails
|Re eta_new|>1 because the original slopes exceed .19, the item radii
are below .02, SD>.85, |mean|<.6, |b_item|<2.1 and the latent radii
are below .001. Indeed the lower bound at |x|>=12 is
.17(.85|x|-2.7)-3.12(.021+.001|x|)>1.
There are no poles, each perturbed response factor has modulus <4
(use the smaller exponential with modulus <=exp(-1)), and the two tails
contribute <2^-80 by Mills with factor 4^12+1.

Divide by simultaneous positive lower bounds for the archived pattern
probabilities. For every observed cell the resulting relative complex
change is <.02. Thus analytic log ratios on this polydisc are bounded
by -log(.98)<.021. This avoids an assumption that a real likelihood
admits a zero-free complex extension of the required size. Cauchy's
inequality in zeta bounds each scalar d'A(t,v)d by 2*.021*10^14.
Use 10^13 as a bound for the difference from one.

Let omega be the monic product of distances with signs to the 12
nodes. The contour interpolation remainder on |t_complex|=10 is at
most 10^13 (10/9)|omega(t)|/9^12. On 4096 dyadic subintervals bound
each absolute Lagrange weight and |omega| by products of factorwise
endpoint maxima using exact integers. The weighted sum of the node
bounds plus the remainder gives delta with

    (1-delta) I <= A(t,v) <= (1+delta) I

by taking the supremum over all real unit d. No grid agreement is used
as a proof. Physical eigenvalue bounds follow from the center bounds
scaled by (1-delta)/(1+e) and (1+delta)/(1-e), respectively.

## Local optimality and loss

Put k=1-delta. Along a feasible radius from q the derivative at distance
B is <= r-kB < 0. Compactness gives a maximum on the closed feasible cap,
and moving inward rules out the spherical surface. The cap maximum is
therefore a genuine constrained local maximum in the original domain,
including possible model faces. Strong concavity on the tube implies it
is the unique maximum throughout the linked neighborhood. In particular

    L(q)-L(c) <= L(local maximum)-L(c)
               <= L(q)-L(c) + n r^2/(2k).

Use simultaneous directed intervals for both endpoint log likelihoods,
not a quadratic proxy for their difference. Strictly positive lower
bounds refute exact optimality of the archived points. They are compatible
with the original numerical gates. For LR the local correction is twice
the H1 loss minus twice the H0 loss. This bounds only local error, not
global loss, an asymptotic rate, or all solutions in an arbitrary basin.

## Exterior KL

Let D(c)=L_sat-L(c) and use empirical within-group distributions f_g.
For any box of candidate predictions, a lower bound on sum n_g KL(f_g||p_g)
strictly above the archived D(c) excludes every point in the box as a
competitor. Group weights are fixed. The binary pooled M1 proportion is
1752/2000=.876. Data processing permits a cheap first bound

    2000 KL_Bern(.876 || sum n_g p_g(M1=1)/2000).

The two outward exclusion cutoffs in exterior.jsonl use directed bisection
on the two monotone branches, retaining endpoints that prove strict
exclusion. In particular probabilities <=.2825 or >=.99991 are excluded
in all four problems. Both are nonempty regions. For example take all
group latent laws standard normal and the shared M1 parameters a=4,
g=0, u=1, b=5 or -5. By the normal MGF the smaller tail is <=exp(-12).
This example uses a genuine endpoint allowed in either model. These
bounds yield screening rules for prediction boxes, not parameter estimates.

**Falsified shortcut.** For each group and deletion of item j, use
the full-to-reduced conditional KL gap

    G_gj = sum_y fcount_g(y) log[
       fcount_g(y)/(fcount_g(y)+fcount_g(flip_j y))
       * (p_g(y)+p_g(flip_j y))/p_g(y) ].

Only occupied terms enter. exterior.py encloses the necessary sibling
probabilities and checks the exact count identities. By chain rule and
data processing every proper coordinate subset in group g loses at least
min_j G_gj at c. A nonempty exterior witness is a shared +.01 change
to anchor M1 difficulty alone. It is feasible and outside both the initial
ellipsoid and tube. For either response the absolute difficulty derivative
of its log conditional probability is <=a, by logistic differentiation.
Averaging with positive weights preserves this bound for every marginal,
so the upper increase of the projected deviance is at most 2000 a*.01
with a the shared M1 slope. Even the sum of the best proper-coordinate
deviances chosen separately within each group is therefore below D(c)
by more than 251 total log units at this witness in every case. This
also rules out convex pooling of those bounds. Adding overlapping KLs
without an inequality would double count. The proof is about this lower
bound, not about whether the witness attains a superior likelihood.

Global localization is unresolved. Even injective marginal maps would
not repair that finite-sample comparison. Full-pattern information or a
sharper valid joint lower bound is needed in the unexcluded region. A
possible next exterior test preserves chain-rule conditional terms using
simultaneous interval conditional probabilities on parameter boxes.
Only discard a box when the sum over one complete disjoint chain
exceeds D(c). An actual global proof must cover every exterior point
including limiting latent distributions. No such cover was assumed.

## Enclosure arithmetic

The parent continuous strip error 2^-58 applies per integrated entry
through order two over the full real boxes by the explicit support checks.
The tight probability-only bound 2^-76 applies to the archive sibling
calculation. The box intersects the genuine constraints and uses analytic
monotonicity of response factors. No coefficient or estimated distance
is moved to a wall. Differentiate the normal density in mean and SD at
fixed theta before changing variables. For the observed negative Hessian
use the parent decomposition into score outer products and p''/p terms.
Contract the latter against a 64-by-64 pattern-count-over-probability
matrix before reducing the two six-item products. This is algebraic
reassociation, including both mixed item/latent blocks. Intra-item second
asymptote derivatives vanish by affinity, not by dropping coordinates.

All interval operations assume IEEE binary64 nearest and gradual underflow
as in ARCHIVE_RESULTS.md. A computed midpoint is a proposal with radius
the outward maximum distance to both endpoints. Short products use the
parent dot guards. The longest inner product sums 36928 terms. Its
2^-35 guard exceeds gamma_73856 allowing guard rounding, with 1e-270
absolute allowance. Exact rational interpolation and loss calculations
are rounded outward on export. Only the proposed geometry, formal series
and positive weights use unverified solves. Each is tested independently
by the actual inequalities. The first rectangular check initially stopped
on an array reshape error before any result. It was corrected by taking
the 64 by 577 contraction as one axis.

## Executed results

Lower curvature is for the negative average physical Hessian on the
entire tube. Loss is in total continuous log likelihood units. Values
in the following table are rounded outwards.

| row | own chart | curvature lower | condition upper | local loss |
|---|---|---:|---:|---|
|44|3PL H1|.00035524|28068|[4.8789e-7,5.5373e-7]|
|45|3PL H0|.00029443|32832|[6.4521e-7,7.1116e-7]|
|76|4PL H1|.00019339|112156|[8.9991e-7,9.6565e-7]|
|77|4PL H0|.00015707|135649|[1.1455e-6,1.2114e-6]|

The local LR corrections to the archived continuous LRs are contained in
[-4.466e-7,-1.829e-7] and [-6.229e-7,-3.597e-7], respectively.
Both are below .001 in absolute value. This does not waive any other
gate or prove that the observed maxima are global. The simpler preliminary
rectangular bounds had deviations 81.9984, 65.7732, 835.8077 and 707.2277
or less, all inconclusive. The tube deviations are below .054 in every
case. The interval interpolation remainder is below 9.29e-6.

An additional literal containment test of the original point intervals
inside the node-zero rectangles failed on 168,64,168,64 entries respectively.
Every exception is proved identically zero by the coordinate incidence map
(no group contains both coordinates). Both calculations enclose exact zero.
The original chart transformation has wider rounding there. All other
entries passed literal containment. No use of agreement to establish
curvature. The earlier Jensen lower bounds are retained for comparison.

### Reproduction

Use the earlier Windows arithmetic environment with one BLAS thread and
Python assertions enabled. In a scratch copy reuse the checked pt files
and jet44,45,76,77.npz from ARCHIVE_RESULTS.md. local_metric.py checks
the latter hashes. Use the original script paths in this directory.

```
python loc.py
python cap.py
python tube.py
python exterior.py > exterior.jsonl
python tube_check.py 44 45 76 77 > tube_bounds.jsonl
python optimizer_summary.py
```

The files exterior.jsonl, tube_bounds.jsonl and optimizer_summary.json
retain the executed results. Intermediate proof objects are local only.
The initial boxes, cap checks, remaining tube nodes and exterior checks
took 21.594, 20.453, 206.375 and 28.094 process CPU seconds respectively
(rounded). Largest peak working set among those stages was 265605120
bytes. No fits, optimizer iteration, simulation, production edit or
historical mutation. No inference promotion.
