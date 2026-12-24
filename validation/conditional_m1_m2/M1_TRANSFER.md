# M1 transfer at a fixed regular null

Research addendum to 809b8167, checks registered at 6a3f159c. No inference
release. Read with the parent translated conditional protocol. No M2 rerun.
Keep the H1 chart, embedded H0, all 12/24 genuine coordinates, and Holm
M=2/6. No uniformity across degenerating true parameters is asserted.

## 1. A two-point verification route

There is no need to prove that a black-box optimizer globally maximizes a
quadrature likelihood. Verify its two returned feasible points against the
continuous model. This is a sufficient test, with inconclusive outcomes
allowed. Fix the finitely many groups, positive limiting proportions, fixed
12 items, positive pattern probabilities, reference constraints and independent
subjects. Assume correct specification at a fixed null, a separated identifiable
parameter (outside each neighborhood the grouped probability vectors stay a
positive distance away), smooth local extension with nonsingular full Fisher
information, and locally convex restrictions in physical free coordinates.
Compactness plus continuity and identification suffices for separation.
A local rank test alone does not. Require the same properties on both charts.
Boundary derivatives are of marginal probabilities which remain positive on a
local extension. No extension of individual Bernoulli laws needs to be sampled.

Let L denote total continuous log likelihood. For each returned point c, compute
only the observed pattern terms of

    D(c) = sum_g n_g KL(f_g || p_g(c)) = L_sat - L(c).

Here f is empirical within group. A rigorous upper bound uses log probability
lower bounds. Zero-count patterns cost nothing. No fitted saturated model is
required. Even the less demanding D(c)/n = o_p(1) suffices to localize.
Indeed Pinsker bounds every group L1 discrepancy by sqrt(2D/n_g).
The empirical vectors converge to truth. Separation implies consistency.
A global continuous maximum automatically localizes since D(true)=O_p(1)
by the finite multinomial variance bound KL(f||p)<=sum (f-p)^2/p.
The stronger D(c)=O_p(1) already gives root-n consistency by the full-rank
probability Jacobian and Taylor expansion. For a checkable sufficient
asymptotic sequence one can use any deterministic diverging o(n) cap on D
plus the residual below. This is no new release threshold. Statements on
passing events bound unconditional probabilities of passing and being wrong,
not validity conditional on selection. To use the result without refusal one
must also prove that both checks succeed with probability tending to one.

Let r be distance of grad L(c)/n to the outward normal cone at c **in the
fit's own chart**. A feasible normal witness and an interval gradient give
an upper bound. Interior coordinates have normal zero even when close to
a wall. Exact active lower (upper) walls permit negative (positive) normal.
The full raw embedded H1 score must still be evaluated for inference.
By finite-alphabet LLN and continuity, -Hess L/n >= kappa I throughout
some fixed convex local neighborhood with probability tending to one, for
some kappa>0. For a continuous maximizer c* in that region, concavity gives

    0 <= L(c*)-L(c) <= n [r ||c*-c|| - kappa ||c*-c||^2/2]
                     <= n r^2/(2 kappa),
    ||c*-c|| <= 2r/kappa.

Hence sqrt(n) r=o_p(1) gives negligible loss. The true-point gradient is
O_p(n^-1/2) per person, so the same concavity comparison to truth gives
c*-truth=O_p(n^-1/2), hence also c-truth. This resolves localization without
assuming the returned optimizer reached the global basin. It does require
the deviance and residual conditions. No numerical lower curvature constant
is needed for the asymptotic argument. For a finite loss certificate require
verified separation of exterior competitors and an interval lower curvature
bound on the common region. A point Hessian alone cannot certify either.

**Cheapest LR check.** With h=sqrt(n)(c1-c0) in H1 coordinates, use

    2[L(c1)-L(c0)] = 2 h' z0 - h' J0 h + o_p(1),

where z0 is the full continuous H1 score divided by sqrt(n) at embedded c0
and J0 the per-person observed negative Hessian. Bounded third derivatives
give absolute remainder <= M3 ||h||^3/(3 sqrt(n)). Use the parent's log-jet
bound for M3 if a finite enclosure is needed. Thus two sets of values and
gradients and **one** H1 Hessian suffice. Require reported LR to agree to
o_p(1) with that expansion, or bound the continuous increment directly.
Different native rules may have incompatible constant offsets. Do not use
their difference unchecked. If comparing at fixed c0, score enclosure error
b and information error E add at most 2||h|| b+||h||^2 E. Optimization adds
at most n(r0^2/kappa0+r1^2/kappa1). Verify coordinate arithmetic also.
This tests an existing estimate without changing it. It cannot rescue a
failed residual. A fixed grid is admissible only if the tests actually pass.

## 2. Full score and efficient information

Use constant linear incidence matrices B_g taking physical chart increments
to (a,b,g[,1-u],mean,variance) by item and group. Include equality copies,
fixed reference rows, signs, and any additional registered chart transform.
For nonlinear charts include the score-weighted second derivative term.
For each observed cell use simultaneous interval p,p',p'' and require
p lower >0. Compute s=p'/p, J=ss'-p''/p. Accumulate f_gr B_g' s and
f_gr B_g' J B_g with overall frequencies and outward rounding before norms.
Scale the score by sqrt(n). Full componentwise radii give Euclidean b
and Frobenius E dominating operator error, including any midpoint mismatch
against a native result. Observed information is consistent under the stated
LLN. If expected information is required sum all patterns as p ss' instead.

Partition the midpoint information into retained and nuisance blocks A,B,C.
Retain tested and all genuine coordinates. Let W=B C^-1, T=[I,-W].
Verify solves and a lower bound a on lambda_min(C) with a>E. Write star for
the exact target. Subtract the two normal equations to obtain

    ||W*-W|| <= rho = E ||T||/(a-E)
    ||z_eff* - T z|| <= (||T||+rho)b + rho ||z_nuis||
    ||S*-S|| <= E [1+(||W||+rho)^2].

For the last inequality use the minimum quadratic form characterization
of each Schur complement. Test each minimizer in the other form. The norm
of its lifted vector is at most sqrt(1+||W||^2) or the starred counterpart.
This avoids a large cross-block norm. Account separately for verified solve
rounding or use exact midpoints. Require the residual pivot lower bound
to exceed the Schur error before whitening. At a fixed regular point,
b,E=o_p(1), z=O_p(1) suffice by continuity. A physical residual alone
provides no such full score. This supplies the numerical transfer to the
parent pointwise theorem, not an independent proof of its other premises.

## 3. Explicit quadrature and error arithmetic

For the deterministic audit use the fixed compact example a in [.9,1.25],
|b|<=1.25, |mean|<=.5, variance in [.75,1.25], g<=.125, u>=.875,
including both genuine faces. These are proof-domain bounds for the examples,
never fit restrictions. Use standard-normal z and the unnormalized positive
trapezoid sum j=-Ak,...,Ak with z=j/k. Its constant total mass cancels in
log derivatives and same-rule increments. Enclose continuous p itself for
the deviance. Do not use unnormalized masses as multinomial probabilities.

On |Im z|<=1 put t=|Re z|. The imaginary linear predictor is at most
1.25 sqrt(1.25)<pi/2 in magnitude. Therefore L, 1-L and 1-2L for the
logistic function have modulus <=1 (the exponential has nonnegative real
part). Response factors have modulus <=1 by convexity. First and second
physical entries of eta=a(mean+sqrt(v)z-b) are bounded by 4(1+t)
and 2(1+t), respectively, by direct differentiation, including variance.
Since L'=L(1-L), L''=L'(1-2L), each response first and second derivative
is bounded by 6(1+t) and 24(1+t)^2 including asymptotes. For the product,
12*6<128 and 12*24+132*36<8192. Thus for each entry of orders 0,1,2
use constants 1,128,8192 multiplying (1+t)^2. No dimension reduction.

For A>=12, k>=7, each entry error is at most its constant times

    delta = 32 * 2^(-8k) + 2^(-A^2/2).

Indeed the parent contour formula gives strip contribution at most
2 exp(.5) * 4 / (exp(2 pi k)-1), using E(1+|Z|)^2<=4.
Integrating the two tails gives 2[(A+2)phi(A)+2 Phi(-A)] <=
2(A+2+2/A)phi(A) <= 2^(-A^2/2) by Mills and monotone ratio.
With q=ceil(log2 n), k=7+ceil(q/14), A=ceil(sqrt(120+2q)),
sqrt(n) delta tends to zero. The three checks use 193,235,301 nodes
at n=2^10,2^20,2^40. At 1024 both implementations charge the larger
2^-58 per unit constant. Positive local minima of finitely many pattern
probabilities and bounded jets transfer the rate to log derivatives.
The same fixed smooth mathematical rule on the neighborhood therefore has
the parent's LAN increment bound, including at random centers. Elsewhere
choose a strip s with s max(a sqrt(v)) < pi/2 and recompute the constants
and spacing using the parent formula. No assertion that these example
constants cover the entire production box.

In exact arithmetic complexity per integrand is O(log(n)^1.5). Rounding
is a separate budget. Require interval radii o(n^-1/2) on average gradients,
o(1) on average Hessians and o(1) per person on deviance. At finite n
subdivide the error budget between analytic truncation and outward
evaluation, increasing precision when needed. For example increase precision
until arithmetic jet radii alone are <=delta, before adding analytic errors.
This terminates for fixed finite sums by inclusion convergence using directed
arbitrary precision and enclosing irrational constants to matching precision.
The scripts only execute finite binary64 checks at 1024 with explicitly
charged rounding, not this arbitrary-precision schedule. The schedule tests
at larger n evaluate analytic errors only. Fixed double precision cannot
supply an asymptotic guarantee.

## 4. Falsification and evidence

* Bernoulli truth p=1/2, approximation r=p+1/1024. The expected numerical
  score (p-r)/(r(1-r)) is nonzero. Even two identical quadratures can
  disagree with the continuous LAN experiment on the root-n scale.
* On x>=0 with L=-n x^2/2 every fixed interior error x>0 attains the loss
  bound n x^2/2. Constant per-person KKT tolerance alone is insufficient.
* For f=-x^2(x-2)^2+x^2(3-x)/8, zero is a strict local maximum with
  exact stationarity and negative Hessian, but f(2)=1/2>f(0). Thus local
  curvature and KKT cannot replace localization. This is a logical
  counterexample, not a claim about the number of 4PL maxima.

Run in an empty scratch copy using README dependencies and direct.dll.
Use extract.py once for the frozen CSVs. Execute python transfer.py,
Rscript --vanilla transfer.R, then python check_transfer.py with assertions
enabled. No response fitting. transfer_results.json records regenerated CSV
hashes (Windows), resources and interval diagnostics. Python uses the parent
outward arithmetic and product rule, including split exponentiation of the
normal weight. R uses MPFR and the parent IEEE envelopes with log factor
gradients and Hessians. On these two genuine-face examples the factors
are strictly positive at all real nodes. The continuous enclosures follow
from each arithmetic proof and the strip and tail bounds, never from overlap.
All 2106 scalar comparisons and 12 contractions against prior records
were consistent. Radii refer to exact interval midpoints. The two full
group jets are building blocks, not an empirical multigroup Schur certificate.
Synthetic block checks use C=I, B=I/2, A=5I/4, with a negative 1/16
perturbation to the first nuisance pivot and a unit nuisance score.
Only that scalar channel changes. The exact change in W is 1/30 and
the Schur change is 1/60. Removing the pivot entirely must be refused.
No claim of positivity for a single response pattern.

**Open** — separation for unrestricted production designs, actual
same-fit residuals and exterior localization, empirical full-chart pivot
certificates, and increasing-precision runtime have not been established.
No fixed GH61/GH201 transfer follows. All historical gates stand.
