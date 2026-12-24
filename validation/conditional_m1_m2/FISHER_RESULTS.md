# Expected Fisher at the archived multigroup points

Research only, registered in 21c19ce0 on 2f7a0aaf. The observed-information
failure in ARCHIVE_RESULTS.md stands. This study asks whether the population
metric evaluated at the same parameters has the defect. It does not change
any existing gate, method, fixture, family or status.

## Result

Per-person information. Each language proved positivity by its own bounds.
Here are lower bounds on the minimum eigenvalue and upper bounds on condition
of the efficient matrix. H1 rows are auxiliary. Only 45 and 77 are embedded
nulls. The full matrices and all 32-dimensional nuisance blocks also passed
independently. Maximum certified condition upper across all blocks <936504.

| row | model | full / retained | Python lower | R lower | Python condition | R condition |
|---|---|---|---:|---:|---:|---:|
|45|3PL|48 / 16|.002160223|.001607375|702|975|
|77|4PL|60 / 28|.000300761|.000071878|24405|110701|
|44|3PL|48 / 16|.001052251|.000680175|1363|2183|
|76|4PL|60 / 28|.000301383|.000114739|25315|71723|

All 12 group-point alphabets have 4096 positive cells each (minimum >2.86e-9).
Each mass interval contains one and each derivative sum contains zero.
Compatibility checks passed for 11808 full and 2080 Schur entries including
both triangles. The largest interval-midpoint differences were 3.29e-10
and 1.59e-8 or less, respectively. Midpoints need not be optimal estimates.
Intersection is a consistency check only. Initial rejected calculations and
their causes are retained in fisher_results.json. In particular the first
Python SD denominator was variance. The independent comparison detected
it. Only Python required recomputation after the R matrices were complete.

## Arithmetic proof

Use the identical group order, weights 3/5,1/5,1/5, checked coefficients,
exact square root of variance, signs, shifts and equality chart of
ARCHIVE_RESULTS.md. Let D be the derivative matrix with pattern columns.
For each group form D diag(1/p) D' and pull it back through the physical
chart. All probabilities and derivatives are integrals against the
continuous normal, computed by splitting the 12 items into two six-item
tables and integrating their products. This avoids a response-by-node-by-
parameter array. No cell filtering or estimated active-set reduction.

Python differentiates the normal density at fixed theta with mean and SD
ratios z/SD and (z^2-1)/SD, multiplying leave-one-out products for item
derivatives. R recursively builds both half tables and differentiates the
integrands at moving theta, with latent derivatives d/dtheta and z d/dtheta.
R uses 703 nodes versus Python's 577. For the strip in ARCHIVE_RESULTS.md
the extra moving first derivatives have modulus <=12*3.1*(1+|Re z|)
on |Im z|<=3/8, covered by the same 4096(1+|Re z|)^4 bound. Hence 2^-58
per integrated entry suffices in each language, separately from rounding.
The parent Taylor exp bound applies since |eta| <64 on both real grids.
Python splits the normal exponent before squaring. R uses directed MPFR.

Assume IEEE nearest binary64, gradual underflow and conventional dot
products without fast math. Matrices with inner length <=4096 have absolute
roundoff <=gamma_8192 times the absolute dot plus underflow, with
gamma_k=k*2^-53/(1-k*2^-53). Python evaluates left endpoints and charges
width(A) maxabs(B)+abs(left(A)) width(B). R uses midpoint products and
charges full widths times the corresponding absolute matrices. The 2^-38
guard in Python and 2^-39 guards in R exceed the errors in the products
and the rounding in forming their radius bounds. Subnormal allowances,
outward endpoint additions and the frozen scalar interval primitives cover
the remaining operations. The 2^-40 reduction guard for the small matrices
only covers sums of <=1024 entries. Require positive lower endpoints for
all divisions.

Python uses the verified congruence and Gershgorin routine in archive_cert.py.
For T=[I,-W], residual R=WC-B, the Schur correction to TJT' is
-R C^-1 R', bounded by the squared Frobenius residual divided by the
certified nuisance lower bound. R independently proposes V from Cholesky,
bounds r=||V'JV-I||_infinity<1 and proves
lambda_min(J)>=(1-r)/||V'V||_infinity. Its upper bound is ||J||_infinity.
It encloses the solution of CX=B' via the Frobenius residual divided by
the nuisance lower bound and propagates that error through B. Both
arguments use symmetry of the exact targets. No proposed solve, spectrum
or factorization is assumed correct. In particular no ridge is used.

## What this identifies

For any vector h, h'Ih is a positive weighted sum of squared directional
probability derivatives divided by the cell probabilities. Thus the
certificates give full Jacobian rank. A nonsingular row minor and the
inverse function theorem give **local** identification, also after
restriction to the feasible side. The fixed reference and all anchor
equalities are essential. Distant aliases are not excluded.

At a fixed null with independent subjects and those limiting proportions,
the finite marginal alphabet stays strictly positive locally, even when
g=0 or u=1. The marginal cell functions extend smoothly to an open
neighborhood by the normal integrable derivative majorants. Only marginal
probabilities need stay positive in that extension. Their sum is identically
one, so the expected score vanishes and the negative expected log Hessian
equals the Gram matrix above, including genuine-face directions. This
argument uses one-sided feasible paths and never evaluates an invalid
conditional response law. Taylor expansion, the finite-alphabet CLT and
LLN then give pointwise LAN on bounded local feasible sets. For a root-n
consistent embedded null, plug-in expected information differs by o_p(1)
from the population metric. The positive nuisance pivot permits continuous
profiling and whitening. Thus the population metric is compatible with the
parent translated experiment **conditional on its localization and numerical
assumptions**. The finite empirical Hessian may be indefinite at a constrained
null in H1 directions. There is no identity equating these two finite
matrices. No uniform LAN, finite-sample calibration, or inference release.

## Localization and loss strategy

Use the cheaper of these sufficient checks that is actually justified.
No new fits. Do not estimate optimization loss using expected information.

1. For pointwise asymptotics under separated identification, use the
   already available saturated gap D/n=o_p(1), followed by sqrt(n) times
   the physical per-person normal-cone residual tending to zero, in each
   fit's own chart. See M1_TRANSFER.md. A cheaper localization witness is
   any separating subvector of probabilities with empirical discrepancies
   o_p(1). The certified Jacobian permits selecting a full-rank minor
   locally, but a minor alone does not prove global separation. On a
   verified local patch the LLN supplies curvature, giving o_p(1) loss.
   One finite sample cannot establish either sequence condition.

2. Finite local check reusing the archived own Hessians. For f=L/n, let
   r bound dist(grad f(c), outward normal) and let a>0 lower bound
   lambda_min(-f''(c)). On the feasible ball of radius R=2r/a,
   certify ||f''(x)-f''(c)|| <= M ||x-c|| with 2Mr<a^2.
   Along any admissible unit ray the derivative at R is at most
   r-aR+MR^2/2 < 0. Strong concavity holds on the ball, and the maximum
   cannot occur on its outer sphere by moving inward. In addition
   f(c+h)-f(c) <= r t-a t^2/2+M t^3/6 <= r t-a t^2/3
   for t=||h||<=R. The total local loss is at most 3 n r^2/(4a).
   If r=0, use continuity and the first-order conditions directly.
   Use only directions feasible in the physical chart. A metric version
   whitens by verified own curvature and transforms the normal witness
   by the dual map. This can avoid paying for the least curved direction
   everywhere. A still cheaper sufficient check is an interval lower
   curvature kappa on a ball of radius >r/kappa, with loss <=n r^2/(2 kappa).

Illustrative requirements, from the prior archived exact-face residual
upper bounds and own curvature lower bounds. Test M on the slightly
enlarged radius shown. **The M column has not been established**. No
loss value here is an attained certificate.

|row|cover radius|sufficient M below|conditional total loss upper|
|---|---:|---:|---:|
|45|.006135|.04823|.000004176|
|44|.004729|.07547|.000002993|
|77|.016555|.00986|.000016790|
|76|.012074|.01691|.000011164|

3. For actual global exclusion, first bound the per-group marginal KL
   on cheap coarsenings of any exterior parameter box. Use data processing
   and never add overlapping coarsenings. Discard a box when its lower
   weighted deviance exceeds the upper D(c). For surviving boxes use
   interval upper bounds on observed pattern probabilities. A sharper
   upper likelihood bound maximizes sum f log p over those probability
   intervals with unit total mass, including mass left for unobserved
   patterns. Its dual at any positive multiplier is a sum of scalar
   concave suprema plus the multiplier. This gives an upper certificate
   even if the multiplier is approximate. Subdivide only unresolved
   boxes. Cover the entire exterior, including any noncompact ends via
   separate analytic limits. This procedure need not terminate. Without
   that cover or a separation theorem, global localization stays open.
   The archived gaps >1500 by themselves are insufficient.

## Multiprecision full derivatives

full_mp.cpp computes the complete archived observed likelihood, score
and observed negative Hessian including all mixed derivatives in the H1
chart. At each node form the joint weights, then cell probabilities and
their first derivatives. Accumulate the outer term by cell. For the
second derivative term reduce joint weights times f/p by item-outcome
pairs, with one extra normal factor. Distinct factors use products of
first ratios, same-factor entries use second ratios. This avoids computing
a dense Hessian at every pattern-node pair. Coefficients are exact binary64
inputs. Every arithmetic step before export uses MPFR nearest at the
declared precision. The 577 nodes are unchanged. The benchmark tests
full observed derivatives, not a timing estimate for interval Fisher
or an inference call.

|row|bits|process CPU s|elapsed s|peak working set bytes|
|---|---:|---:|---:|---:|
|45|80|1.437500|3.973|88829952|
|77|80|1.140625|4.808|89268224|
|45|160|1.953125|5.011|98574336|
|77|160|2.390625|6.274|98988032|

All 12028 scalar checks against previously retained continuous intervals
passed (two precisions times 1+48+48^2 and 1+60+60^2). Benchmark agreement
does not prove MPFR roundoff bounds. Single Windows process per precision
and row, timers around the computation, peak includes imports. No
extrapolation to larger grids, production deployment or unbounded precision.

## Reproduction and output schema

Use a scratch copy with the parent README dependencies, direct.dll, ROOT
and AUX as in ARCHIVE_RESULTS.md. Use single-thread BLAS, Python assertions
enabled and Rscript --vanilla. Keep prior jet45.npz and jet77.npz as
inputs. Their hashes are recorded. Without retained arrays the original
archive_jet.py generates them in a fresh scratch copy. This audit reused
the existing files without reexecuting that calculation.

```
python points.py
python fisher.py
Rscript --vanilla fisher.R
python compare_fisher.py
g++ -std=c++17 -O3 -static -shared full_mp.cpp -lmpfr -lgmp -o full_mp.dll
python bench_full.py 45 80
python bench_full.py 77 80
python bench_full.py 45 160
python bench_full.py 77 160
```

In fisher_results.json Python spectral tuples give minimum lower and
upper, maximum upper and condition upper. R gives minimum lower, maximum
upper, condition upper and a descriptive midpoint minimum. Cumulative
pairs are process CPU seconds and peak bytes. Comparison J and S tuples
give entry count, maximum midpoint difference, maximum Python width,
maximum R width. The benchmarks give maximum distances to archived
midpoints and numbers outside. Failed development checks are excluded
from accepted timing and preserved separately.
