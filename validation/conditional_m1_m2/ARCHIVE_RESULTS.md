# Archived M1 implementation audit

Registered in 1f133dbe after 81154401. Two contrasts only. No response fit,
simulation, eligibility change, inference or M2 execution. **Both embedded
observed Schur matrices are indefinite.** This falsifies their positive
definiteness at these points, not positivity of population Fisher information
or the parent pointwise theorem. Do not whiten these matrices.

## Inputs and coordinates

points.py checks four Git blobs. Use the PR baseline data and coefficients,
V5 reference for 77 and original V3 GH201 for 76 from f479d650. The original
GH61 4PL table is never used. Conditional on the archived binary64 coefficients
and exact real SD = sqrt(archived variance), evaluate the continuous-normal
likelihood. There are 1200,400,400 people in reference,F0,F1 with 469,255,260
unique patterns. Check all 12 response columns and all item equality links.

The first four coordinates are M3 (a,b) shifts for F0 then F1, followed by
item-major g[,1-u]. The remaining 32 are 12 reference (a,b) pairs, two
additional M7 pairs and two focal (mean,SD) pairs. No tested or genuine
direction is removed from the efficient matrix. The upper-face reflection
is an orthogonal sign change. H0 fixes the four shifts to zero. H1 own-point
diagnostics undo the shift chart before taking physical residuals. The two
own charts have sizes 44/48 and 56/60. At H0 compute the full H1 Hessian
before profiling, not an H0 Hessian with zeros inserted.

## Verified continuous derivatives

Use a fixed-theta derivative of the normal density before substituting
theta=mean+SD z. The first ratios are z/SD and (z^2-1)/SD. Second ratios
are (z^2-1), z(z^2-3), z^4-5z^2+2 divided by variance. For item derivatives
differentiate each response factor directly. For distinct items multiply
the first ratios. For the same item use the second derivative of the
factor divided by that factor. Completion by binary indicator masks
contracts the weighted second derivative before forming dense matrices.
At each pattern with count f, use J = f[ss' - p''/p], s=p'/p. Interval
weights f/p include probability quadrature error before contraction, and
the p'' integration error is charged again as sum(f/p) times its bound.
The derivative formulas target continuous integrals, not derivatives of
an approximate fixed-node reweighting.

At all points a<3.1, |b|<2.1, |mean|<.6, .8<variance<1.44. For strip
s=3/8, 3.1*1.2*s < pi/2. With t=|Re z| the logistic, its complement
and 1-2L have modulus <=1. A response factor has modulus <=1, its item
derivatives <=5(1+t), and second derivatives <=26(1+t)^2 since
|theta-b|<= 2.7+1.2(t+s). Distinct item derivatives use distinct factors.
From the density ratios above, 4096(1+t)^4 simultaneously dominates each
entry through order two after removing the normal weight. E(1+|Z|)^4
<32. Apply the parent shifted-contour and decreasing-tail formula at
k=24, A=12. The bound

    4096 [ 2 exp(s^2/2) 32 / (exp(2 pi s k)-1)
           + 32 (A^3+3A+3/A) phi(A) ] < 2^-58

uses (1+t)^4 <=16 t^4 beyond A and the Gaussian fourth tail moment.
For probability alone the bound with unit majorant is below 2^-76 at
(24,12) and 2^-102 at (32,15). These bounds are specific to the points.

Python uses the frozen I operations with directed nextafter and positive
binary masks. Matrix and vector reductions have at most 2048 terms.
For binary64 nearest arithmetic with gradual underflow, no unsafe
reassociation or reduced precision, the standard dot error is bounded by
gamma_4096 times the absolute dot plus underflow. gamma_j=ju/(1-ju),
u=2^-53. Even allowing rounding of the absolute dot and final guard,
2^-40 times that dot plus 1e-290 suffices. Decimal logs are widened.
Positive denominators are required. R independently differentiates
the moving-node response product via conditional log derivatives,
using mean and SD columns equal to minus the sum of difficulty
derivatives and minus z times that sum. It uses 703 nodes instead of
577. R is an independent numerical check, not the proof of enclosure.
R uses the same checked input bytes, no Python derivative outputs.

## Spectral and optimizer checks

For any computed orthogonal proposal Q (rows), bound Q J Q' and
r=||Q Q'-I||_infinity <1 by interval arithmetic. Use the Gershgorin
lower bound and the first Rayleigh upper bound on the minimum, dividing
by the interval [1-r,1+r]. For blocks A,B,C and any proposed W put
T=[I,-W], R=WC-B. Exactly

    Schur = T J T' - R C^-1 R'.

After proving C positive, charge ||R||^2/lower(C) entrywise. Bound
the efficient average score correction by ||R|| ||s_phi||/lower(C).
Entrywise absolute sums dominate these norms. No inverse approximation
is trusted. The first, looser one-sided computation is retained in the
results as preliminary bounds. Its row 76 lower bound was inconclusive.
Only postprocessing changed, with no new quadrature.

| H0 | retained | nuisance minimum lower | efficient minimum enclosure | R minimum |
|---|---:|---:|---|---:|
|45|16|.001781|[-.011156945,-.011156943]|-.011156944|
|77|28|.001652|[-.011950567,-.011950564]|-.011950564|

The R values are rounded. Each matrix also has positive directions
(e.g. retained M3 diagonal after profiling). Neither a positive own-fit
Hessian nor dropping boundary coordinates would validate the required
efficient matrix. R entries are checked against interval endpoints.
Maximum absolute midpoint discrepancies across four points were below
4e-12 for log likelihood, 3.3e-16 for average score, 3.6e-14 for average
information, 4.5e-14 for Schur entries and 2.4e-16 for efficient gradients.

| archived row | exact projected infinity upper | own minimum lower | condition upper | saturated gap upper |
|---|---:|---:|---:|---:|
|45|4.796e-7|.0002958|32513|1546.972|
|44|4.989e-7|.0003569|27809|1518.041|
|77|7.403e-7|.0001633|125580|1537.085|
|76|5.665e-7|.0002042|100854|1508.574|

The 1e-6 activity diagnostic and exact-face classifications agree here.
Physical KKT and own-point curvature/conditioning meet the stated numerical
checks. The continuous LR at archived points differs from the archived
common Python LR by at most 5.52e-8 in either comparison. These are
pointwise diagnostics, not a bound on LR error relative to the maxima.

**Loss.** For an unrestricted focal mean change h at fixed variance v,
Jensen applied to the posterior density ratio bounds the total gain below
by h times the current total mean score minus n_g h^2/(2v). Maximizing
this scalar lower bound gives the reported sum v score^2/(2 n_g).
Each witness shift is under .000005 in magnitude from the reported
physical score bound, well inside the mean range. These strictly positive
bounds show the points are not exact optima. No parameter update was run.
A global upper bound is the saturated gap since no model likelihood exceeds
the empirical multinomial likelihood. The resulting intervals are far too
wide for negligible loss. The own Hessian at a single point cannot be used
as a neighborhood lower bound. Local stationarity to tolerance is supported,
exact local maximality is not, and global localization remains unproved.
A finite-sample exterior likelihood bound plus verified basin curvature,
or the sequence conditions in M1_TRANSFER.md, would be needed. More
starts alone could falsify a claim of optimality but cannot prove one.

## Increasing precision

Directed MPFR computes positive-factor likelihoods over every observed
pattern of both H0 rows, not Hessians or fits. At each node evaluate
g+(u-g)L for success and (1-u)+(u-g)(1-L) for failure with opposite
theta monotonicities. Enclose the standard-normal weight and charge the
unit strip error before log. Both precision settings use both grids,
separating arithmetic precision from grid choice. For example continuing
k=24+ceil(8(q-11)/41) and A=ceil(sqrt(120+2q)) from q=ceil(log2 n)=11
gives k=32, A=15 at q=52. These are numerical workloads on the same data,
not samples of size 2^52. Summing group intervals after outward binary64
export limits the displayed likelihood widths to about 1.1e-11.
Neither fixed precision nor these costs prove an unbounded precision schedule.

| bits | nodes | CPU s for 45 + 77 | peak working set bytes |
|---|---:|---:|---:|
|80|577|.375000|54710272|
|80|961|.687500|55468032|
|160|577|.515625|55529472|
|160|961|.765625|55525376|

Single Windows measurements. Each grid/precision uses a fresh process.
For all four full binary64 derivative points Python used 6.796875 CPU s,
98013184 peak bytes and R 3.36 CPU s, 146206720 peak bytes. These timers
exclude build, imports, extraction and verification postprocessing.
R emitted locale startup warnings. Multiprecision values are feasible here.
Multiprecision full-jet runtime and production deployment remain unmeasured.

## Reproduction

Use a scratch copy with README dependencies, the frozen python_audit.py,
audit.R and direct.dll, Rtools45 gcc and single-thread BLAS. Set ROOT to
the PR checkout and AUX to the f479d650 checkout. Run Python with assertions
enabled. The temporary binary files never enter the repository.

```
python points.py
python archive_jet.py
Rscript --vanilla archive_check.R
Rscript --vanilla profile_check.R
python archive_cert.py
gcc -O2 -shared precision.c -lmpfr -lgmp -o precision.dll
python precision.py 80 24 12
python precision.py 80 32 15
python precision.py 160 24 12
python precision.py 160 32 15
```

archive_results.json retains measurements. In own and schur triples,
entries are lower and upper bounds on the minimum followed by an upper
bound on the maximum. The Schur matrix at H1 is auxiliary only. CPU
measurements do not extend to a new fit. Historical statuses and Holm
families are unchanged.
