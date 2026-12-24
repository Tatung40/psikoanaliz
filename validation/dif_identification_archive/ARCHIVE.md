# 3PL/4PL DIF identification research archive

Research only. No production code, gates, tests, statuses or ledgers are
changed. All 699 scientific statuses, the original LR gates, Holm M=2/6,
the continuous-normal estimand and historical failures are preserved.
Nothing here is a certification. The proofs have not been independently
reviewed.

Scope: registered multigroup continuous-normal 3PL/4PL model. Studied
items M3 and M7; ten anchors M1, M2, M4, M5, M6, M8, M9, M10, M11, M12.
Groups: reference N(0,1), focal N(-.5, 1.2^2) and N(.5, .9^2). Box
a in [.1,5], b in [-6,6], g in [0,.5], u in [.5,1]. Genuine faces are
g=0 and u=1. Computational walls are a=.1, a=5, b=+-6, g=.5 and u=.5.

## 1. Identification (proved unless marked)

* Lemmas A-D (Chebyshev exponential systems): studied curves, focal
  normal latents and shared curves are identified given the other
  components. The anchor map N_A is an analytic embedding.
* Theorem 1 (no persistent normal correspondence) and Theorem 2: generic
  DIF identification. The exceptional set is a null F_sigma (meagre) set.
  This is generic, not pointwise, identification.
* The reference map R is real-analytic on {all a_j>0}. Analyticity at
  a_j=0 is not established.
* H2 (full reference-Jacobian rank) holds on every genuine face and every
  registered wall. Certificates in v6 (Python ball arithmetic and an
  independent R SVD/Weyl check):

  |certificate|Python lambda_min lower bound|
  |---|---|
  |3PL, all g=0|1.99e-4|
  |4PL, all g=0 and u=1|4.95e-5|
  |W1: a=.1 and a=5|6.2e-10|
  |W2: b=-6 and b=6|1.25e-8|
  |W3: g=.5|4.32e-5|

* Leave-one-anchor-out lift: full rank of any nine-anchor marginal implies
  full rank of the ten-anchor model. The omitted item's score difference
  has at most 3 sign changes, against at least 10 exponentials. The
  deficiency locus lies in all ten marginal cylinders. A common
  hypersurface would have to contain every parameter block. Induction
  from minimal bases (3PL with 4 anchors, 4PL with 5, certified in
  v6/nwit.*) gives interior deficiency codimension >= 7 (3PL) and
  >= 6 (4PL).
* Face theorem: generic identification on genuine anchor faces of
  codimension c <= m+6 (3PL) and c <= m+5 (4PL), where m=2 for joint
  charts and m=1 for pairs. This covers the registered law-1 face in all
  six charts.

UNRESOLVED:
* pointwise identification at the law-1 point;
* deeper faces;
* studied-item non-persistence.

## 2. 4PL computational walls (v7)

Commit 867dee75 recorded 0/3 4PL completions. The pilot uses 400 persons
per group and the holdout 600 per group.

* Weak identification (proved by Bretagnolle-Huber with explicit
  box-feasible wall points). Total pilot KL divergence kappa per wall:

  |wall|kappa (nats)|
  |---|---|
  |M11 u=.5|.703|
  |M9 a=5|1.10|
  |M1 a=5|1.48|
  |M4 a=5|1.48|
  |M8 a=5|1.58|
  |M1 g=.5|2.13|
  |F2 M7 a=5|6.77|

  The cheapest 3PL wall is 2.17. Any rule separating the truth from a
  wall point has summed error >= .5 exp(-kappa). Local Fisher z-distances
  do not predict wall hits.
* Reparametrisation, compactification and tail exclusion at n=400:
  falsified as recoveries.
* Conditional holdout validity (proved): lambda <= b dist^2(p0/q-1,
  span{1,s_eta(q)}). At the constructed wall points the exact lambda is
  <= 6.7e-3, against 25.4 for registered law-3 DIF.

## 3. Truth-independent bias certificates (v7)

* Exact multilinear bias expansion (proved). The single-item kernel
  integrates to zero because the g and u directions sum to one. So
  ||beta_j|| <= 2 sup||Gamma_j|| for any monotone true curve.
  Single-anchor bound, certified on the continuum: lambda <= .135-.717.
* Not useful at n=400 (falsified):
  * true-null covariance (data-free eta >= 1.24);
  * multi-anchor terms: first-order lambda <= 7, pairs <= 1e6; a
    box-admissible witness has lambda = 8.51;
  * local curvature: 133-161;
  * law-ball bound: >= 2 log(1/eps) at every n;
  * canonical-correlation noise floor, independent of n;
  * finite-sample CLT: Berry-Esseen gives >= .168 at b=1800.
* Asymptotic: lambda = O_p(b/A^2), assuming global identification.
  Unconditional E[lambda] ~ .10 at n=400.

Corrections recorded:
* "analytic on all R^p" was replaced by positive slopes.
* Kernels summed across groups by node index were wrong. Corrected
  |Delta|<=1 bound: 234-832 per anchor.

## Files

v4-v5: earlier rank and single-group certificates. v6: rank witnesses
(w, wall, nwit). v7: wall geometry and bias certificates. Binary
matrices were regenerable and are omitted. These scripts need
python-flint, numpy and scipy, or base R. Scripts that read the
validation fixtures (v4 and v5) also need parent-directory sources. CI
does not run them.
