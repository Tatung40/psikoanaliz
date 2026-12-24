# Global localization audit

Parent fc3438fb. Research registrations 707bd919, bd926db7 and f7849acb.
**Global exclusion unresolved.** The strongest negative result below is
a complexity lower bound for a specified relaxation, not for the statistical
problem. All historical gates, failures, 699 statuses and Holm M=2/6 stand.
No fits, simulation, optimization iterates or inference release.

## Results

Each row denotes its own objective. Natural item order and M1 last (M2
through M12 first) each enclose the retained continuous log likelihood by
a sum of all occupied conditional nodes. Each M1-only slice has 233 slabs
outside the central open difficulty interval of radius 2^-12, covering both
walls. The following are rigorous exclusion counts out of 233 per row.
The last two columns also vary all other free coordinates within radius
eta of their archived values, intersecting the original feasible set.

|row|M1 last independent|linked|linked eta=2^-42|linked eta=2^-35|
|---|---:|---:|---:|---:|
|44|101|233|205|149|
|45|101|233|203|148|
|76|103|233|205|149|
|77|101|233|203|147|

Counts compare to the lower bound on the value already achieved at the
archive. The rest of the box remains open whenever an upper bound fails.
For the full original domain the independent conditional relaxation is
vacuous near the optimum, as quantified below. These narrow positive-volume
tests do not cover the remaining coordinates. They show concretely why
retaining the shared parameter matters.

## Certified full-chain bounds

For any prefix, let n be its count, h the next-item success count and p
the model conditional probability. Its contribution to the log likelihood
is h log p + (n-h) log(1-p). The saturated value minus this contribution
is n times binary KL, including deterministic empirical outcomes. The
chain sums exactly to the full pattern deviance. A conditional range
permits the saturated upper likelihood if h/n is inside, otherwise the
nearer endpoint by concavity. Outward ambiguity takes the larger bound.
Never sum different orderings.

With M1 last, preceding probabilities do not depend on b1, and each
conditional p decreases in b1. The prefix mass times the final probability
is the full probability. Thus endpoint log contributions can use the
full cell directly. An unresolved node uses its empirical maximum plus
the log prefix mass. In contrast the linked calculation keeps a single
b1 across the chain. Each complete response probability at fixed theta
is a mixture of a logistic response and a constant. Its log has curvature
at least -a1^2/4. Indeed a positive mixture preserves a common log
curvature minorant, by the variance term after two differentiations.
This also holds on integration over ability. Adding n a1^2 b1^2/8 to
the log likelihood makes it convex in b1. Its chord gives the upper
bound max(endpoint log likelihoods)+n a1^2 width^2/32.

For simultaneous nuisance perturbations use a common standard normal
variable. For each response factor the expected absolute change is at
most eta times 1+(1.8+6+5*2)/4 by the logistic derivative, E|Z|<=1,
the reference archive |mu|+SD<1.8 and the original bounds. Sum over
12 factors by telescoping. Thus each endpoint probability increases
by at most 66 eta. Use a1+eta in the chord bound. The outer offsets
are rounded out beyond the two walls by at most a few ulps, absorbed by
the strict slack in 66. For all endpoint probabilities the parent
strip proof still applies (a1<1.6, real b1, 577 nodes). Use 2^-76 on
probabilities and 2^-58 on derivative integrals. The log routine uses
binary argument reduction and 19 terms of twice the atanh series,
|t|<=1/3, remainder <=2(1/3)^39/(39(1-1/9)) <1e-18. Other operations
use the earlier outward guards. All mass and probability calculations
preserve the continuous-normal estimand.

## Why independent conditional intervals cannot finish this search

Consider any axis-box exterior cover using only the upper likelihood
obtained by allowing each occupied conditional node its own best
probability in its exact range or an enclosing interval. Even the
better of the two registered orders is allowed per box or group.
A coupled likelihood inequality, another ordering, curvature, a global
cut, or a previously proved larger basin is outside this lower bound.

Use eleven standardized difficulty offsets x=a Delta b: M4 through M12,
with M7 separate in each group. Each person sees nine. Hold every
other coordinate fixed. In [-r,r]^11 use just [r/2,r] or [-r,-r/2]
in the M4 coordinate, with sign away from the tube displacement.
This slice is feasible, and exterior since r/10 exceeds the certified
physical transverse width and a<=5. For any feasible subbox center the
log likelihood is within the following amount below the certified local
maximum plus optional slack s:

    E = local loss upper + s + 2000 (9r^2/8 + 110r*10^-6).

This follows from the same joint log curvature minorant in standardized
coordinates and the retained physical score bounds on free difficulties.
The factor 110 covers eleven reciprocal slopes. It does not assume
stationarity at the archive.

For a given occupied node compute at the archive p and
D=E[(u-g)L(1-L) | prefix], using the prefix posterior. For its own x the
conditional probability derivative is -D. A prefix product has log drift
at most 9r by the response bound, so does either child product. Thus
logit drift <=18r, probability drift <=18r/4. D is at least its archived
value times 1-18r throughout: the earlier factors contribute at most
8r, the logistic derivative another r and the denominator at most 8r
in log scale. The own absolute logit derivative is at least 4D there.
A lower bound on the absolute node log likelihood derivative with stable
sign, interpreted as zero if inconclusive, is therefore

    4 D_archive (1-18r) max(0, |h-n p_archive|-18nr/4).

Sum this lower bound over prefixes for each coordinate. Use the smaller
order bound in each group before summing shared coordinates. Call these
numbers c_i. The independent relaxation can move each node separately
from the subbox center to its favorable face. For side lengths w_i its
upper likelihood exceeds the center value by at least sum(c_i w_i)/2.
Hence pruning requires sum(c_i w_i)<=2E. AM-GM bounds each subbox volume
by (2E/11)^11 / product(c_i). Intersecting a larger search box with the
slice cannot widen its pruning power. Covering volume (2r)^11/4 gives
the stated lower bound even allowing overlaps.

At r=2^-15 and s=0 the minimum across rows is >6.55e35 boxes. At
r=2^-10, s=.001 the minimum is >1.70e17. The latter is a stress
calculation, not a changed gate. It uses the stored coefficient minima
with lower bound (1-18r)(min c_old - 4.5*2000*r) by D<=1/4. The first
summary attempt rounded min c_old down to 22, which was too coarse for
its auxiliary >13 assertion. Using the actual saved lower endpoint proves
that same assertion. No probabilities or thresholds were changed.

## Eliminating noncompact ends

All bounds below are in total log units. Write f for empirical proportions
in a group. Conditional on any configuration of other outcomes, two
items have nonnegative covariance by monotonicity in the common ability
(integrate the product of differences over two independent latent copies).
Thus q00 q11 >= q01 q10 within every two-item face. Moving equal empirical
mass from 01 and 10 to 00 and 11 increases or preserves E log q. Any
nonnegative cumulative combination of these transfers ending in a
probability law v proves

    n KL(f||q) >= n [H(v)-H(f)].

This follows by Gibbs' inequality. It also holds at closure points by
a limit, or infinite deviance for an impossible occupied cell.
The witnesses are integer transfers with exact mass conservation and
nonnegative final coefficients. For counts a,b,c,d on a face the integer
proposal is floor((bc-ad)/(a+b+c+d)), zero on empty faces. The second
construction may undo earlier transfers only up to their cumulative
coefficients. It reconstructs the result from those coefficients. Products
fit signed int64 since (1200*2^20)^2 < 2^63. No optimizer or fitted
distribution is required. The two lower bounds use a maximum, not a sum.

|group|first entropy lower|second lower|finite near-product lower|
|---|---:|---:|---:|
|reference|427.35|509.04|fixed latent law|
|F0|295.67|334.92|666.15|
|F1|309.67|354.39|667.68|

The item box is compact. For a focal distribution N(mu,sigma^2) every
escaping sequence has a subsequence of one of the following types.

* sigma tends to zero: a product law at mu, including limiting endpoints.
  Any one cell differs from that product by <=150 sigma^2 by Taylor
  and zero first moment, since the product second derivative is bounded
  by 12*25/4+132*(5/4)^2.
* |mu| diverges with bounded sigma: the lower or upper endpoint product.
  For |mu|>=1024 and |mu|>=20 sigma the cell error is below 2^-60 by
  the probability of a ten-SD tail plus 12 exp(-.1(512-6)).
* sigma diverges with arbitrary drift: a mixture of two products with
  mixing weight Phi(mu/sigma) for the high component. Replace ability
  by its sign endpoint. The conditional TV error is bounded by
  min(1,12 exp(-.1(|theta|-6))). Its integral against the maximum normal
  density is <=2(6+10 log 12+10)/(sqrt(2 pi) sigma)<34/sigma.

Use delta=2^-60 for sigma<=2^-34, for the stated mean end or for
sigma>=2^66 in the last case. These sufficient cutoffs are not fit bounds.

### Transferring a product bound without a probability floor

Let v be the product of empirical Bernoulli margins, using the appropriate
subset of observations. For any product P and occupied y, set
A_y=sum_j [P_j(y_j)/v_j(y_j)-1]. Then P(y)<=v(y) exp(A_y),
A_y>=-12 and E_f A<=0. For a law with q(y)<=P(y)+delta,

    q(y) <= v(y) exp(A_y) (1+delta exp(12)/min_observed v).

Hence the usual sum of marginal entropies minus joint entropy loses at
most n delta exp(12)/min_observed v. This proof never changes zero
probabilities. The numerical penalty uses exact integer products.

In 3PL a diffuse high component is all successes. Separate that cell and
let t be the mass of its complement under the limiting mixture. Elsewhere
the mixture is bounded above by t P(y)/(1-2^-12) for a low product P.
Apply the preceding inequality to the empirical sample excluding all
successes with multiplier t+delta exp(12)/min v. On all successes the
upper bound is 1-t+delta. Maximizing these two masses after normalization
charges at most n delta (exp(12)/min v+1). Since exp(12)+1<163000 (sum
through order 60 plus twice term 61 is already below 162999), the
recorded penalty covers this extra term as well.

Indeed at least 370 observations in each focal group are not all successes
and the archived M1 counts are 339 and 326. The remaining M1 proportion
is >=.8. Use v_1=.5 on this subset. Since P_1<=.5, E_f A<=0 still holds.
The entropy lower bound gains >=370*2*(.8-.5)^2=66.6 by Pinsker. The
minimum product on occupied cells decreases by at most a factor two.
The sharpened lower bound therefore exceeds 728.10 and 723.91 respectively.
Combined with the two other universal bounds this excludes **either**
3PL diffuse end even for row 45. The raw diffuse3 values in the machine
output omit this sharpening. The conservative finite correction is
included in global_summary.py.

### Conclusions and gaps

For the two simultaneous product ends the total lower bound exceeds 1842.88.
For 3PL, including arbitrary combinations of product and diffuse ends,
use the smaller bound per group. The same >1842.88 holds after sharpening.
For row 44 the F0 product end alone is excluded; for row 76 either single
product end is excluded. Single-product exclusions not established are
F1 for 44 and both for 45 and 77. These failures concern the bounds only.

For 4PL there is no all-success high component in general. For a selected
set of low-zero and high-one faces, use the event of any selected success
and any selected failure. Under the two endpoint products its probability
is at most the sum of low g and high (1-u) on the selected coordinates.
Add 34/sigma and apply binary KL, plus universal bounds from other groups.
For the archived sets even allowing a total selected departure <=1/32,
sigma>=1088 is excluded in either focal group for both 4PL rows. Other
diffuse 4PL configurations are not covered. The unrestricted-control
universal entropy sum is only about 1198.37, below every archived deviance.

### Observable separation at infinity

There is also a population result independent of these finite KL bounds.
For a regular group with positive finite SD, take two disjoint pairs of
strictly increasing items. Each 4 by 4 joint table between pairs has
rank at least three. First undo the four itemwise Bernoulli channels by
invertible two by two matrices (determinants u-g>0). The ideal logistic
pair probabilities are proportional to exponentials with exponents
0,a,b,a+b, times positive constants and a common positive denominator.
Select 0,a,a+b on each side. For ordered distinct abilities each resulting
three-point determinant is strictly positive: up to scaling it is the
determinant of 1,x,x^p with x increasing and p>1. Expand the determinant
of the integrated cross-products as the integral of the two determinants
over ordered triples, by permutations and exchange of variables.
It is strictly positive. Every escaping focal limit has rank at most
two. This proves population separation from infinity for such a true
group by compactness, not exclusion of a finite-sample maximizer.
For M1,M2 versus M4,M5 the empirical count tables have maximum absolute
three-minors 186495, 22091 and 19568. Sampling noise alone can inflate
empirical rank. No p-value or finite exclusion follows from those numbers.

## An inferential route without optimizing the joint likelihood

For a contrast whose null includes the same entire studied ICC across
the two groups and a prespecified invariant increasing anchor, let
A be studied success with anchor failure, B the opposite. Write p_g,s_g
for their rates respectively. Then p_g+s_h<=1 for ANY two group ability
laws. For ordered abilities x<=y bound P_x(A) by studied success at x
and P_y(B) by studied failure at y. For x>y bound by anchor failure at
x and anchor success at y. Integrate over any coupling of the abilities.
No normality, asymptote estimate, response drawing or global fit is used.

Consequently compare the count of A in g with the count of non-B in h
by an upper one-sided Fisher exact test. Under the null the first binomial
rate is no larger than the second. Given the total the mass is proportional
to the central hypergeometric mass times odds-ratio^k, with odds ratio
<=1. Monotone likelihood ratio gives super-uniform inclusive tails,
including limits by continuity. Use independent people and fixed groups.
This is not vacuous: at common slope 4 and endpoints 0,1 take anchor
difficulty 2, studied difficulties -2 and 4, reference N(0,1), other
N(3,.01). On |x|<=1 the first event has conditional probability at least
(1-exp(-4))^2. On |y-3|<=.5 the second has at least (1-exp(-2))^2.
Using masses >=2 phi(1) and >=.96 gives sum >1. This is an analytic
example, not an executed power experiment.

A prospectively specified two-sided version takes twice the smaller
directional tail, capped at one. For a three-group item take the minimum
over the six ordered comparisons multiplied by six, capped at one.
Additional anchors require prespecification and valid multiplicity control.
Then retain Holm M=2 for joint items and M=6 for pooled pairwise items,
including unit slots for unavailable members. This construction tests a
necessary implication of the full-curve null. It may have very low power
and does not test slope equality with free difficulties. It cannot replace
the registered LR analysis or its gates. No inferential values were run.

A more general fallback research design, including other null families,
is a predeclared normalized predictive mass Q on a holdout sample given
independent training data. If U is any verified upper log-likelihood for
the *entire* null on the holdout, E=Q exp(-U) has conditional expectation
<=1 by summing Q. Markov and the same planned Holm then apply. Loose bounds
lose power, possibly all power if the relaxation also contains the predictor.
An achieved local null value is a lower bound and is invalid here.

## Reproduction

Windows scratch copy, one BLAS thread, earlier dependencies and checked
pt and jet files from ARCHIVE_RESULTS.md. Reuse the archived tube_bounds.jsonl
and exterior.jsonl from fc3438fb. Set EXTERIOR_DEADLINE to one Unix timestamp
1200 seconds after the start of the numerical window and enforce the same
external timeout. Run with Python assertions enabled. No experimental
output here is used in production.

1. Run global_chain.py for four ordered center checks per order and the
   complexity certificates. Keep box_lower as a full decimal integer.
2. Run global_boxes.py for the conditional and chord controls.
3. Run global_dual.py to global_dual.json, then global_limits.py.
4. global_results.json combines the four chain rows (large integers
   stored as strings), four box rows and the limit output. Run
   global_summary.py against these saved outputs for exact rational checks.

The wall window started at 06:04:12 UTC on December 24, 2026. The last
numerical check finished before 06:18 UTC. Cost arrays are cumulative
process CPU seconds and peak working set bytes within each instrumented
script. No search tree was launched. The obstruction concerns only the
specified independent-node relaxation and registered order choices.
A useful next computational target would retain shared curvature on
multi-parameter blocks. The present proof cannot certify global LR loss.
