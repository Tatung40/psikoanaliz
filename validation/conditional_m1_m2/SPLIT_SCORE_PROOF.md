# Pointwise validity of the translated holdout quadratic score

Companion to SPLIT_SCORE_PROTOCOL.md (9ccf7947). Theory only.
No numerical execution. The claim concerns the new statistic at a fixed
correctly specified null, not global LR localization.

## Claim

Under the design and regularity below, let p+ be the verified upper endpoint
when all gates pass, and one internally on refusal. For 0<t<1,

    limsup Pr_null(p+ <= t) <= t.

More precisely, with A the event of passing all pilot-only gates,
Pr(p+ <= t) <= t Pr(A) + o(1). This allows random pilot selection among
different regular null representatives of one response law, without
requiring their tangent spaces to agree. If all checks, including precision,
succeed with probability tending to one, the limiting p is uniform.
The theorem supplies neither that success probability nor a conditional
guarantee given an arbitrary accepted subset. No statement uniform over
true laws, finite-sample guarantee, or claim about a global maximum.

## Localization without choosing the true label

Use the fixed group-specific finite pattern laws p_g and the actual
registered H0 submodel of the H1 physical chart. Assume independent iid
sampling within groups, fixed numbers of items and groups, positive
limiting proportions in both parts, full H0 feasibility of the truth,
and nonflat increasing ICCs. Locally require smooth positive marginal
probabilities with bounded derivatives through order three, flat linear
equality constraints in this chart, and only genuine one-sided faces.
The information used below is expected under the candidate law. All
claims on acceptance mean that the probability of accepting and violating
the stated stochastic bound tends to zero in the usual tightness or
convergence sense. No division by a vanishing acceptance probability.

Write c for the pilot candidate, f_g for pilot frequencies, and
F for the null fibre of the true pattern laws. The saturated-gap rule
and Pinsker imply on A

    max_g ||p_g(c)-p_g(true)||_1 = O_p(sqrt(log a / a)).

This uses the empirical multinomial rate and holds even for adaptive
pilot estimators. A different prospective rule could use per group

    U(c)=||f-p(c)||^2 - (1-||f||^2)/(n_g-1)

with pilot group size n_g. It is unbiased for fixed c by the trace of the
multinomial covariance. This does NOT hold generally at a fitted c.
Nevertheless U(c)<=log(n_g)/n_g implies the same distance rate by an
identity for every c. Do not truncate negative U or use it post hoc.

Here is why it suffices to consider a compact regular fibre in this model.

1. The item box is compact. Any escaping focal mean/SD has a subsequence
   with a product or two-product limit, including SD going to zero.
   Each two-pair table would have rank at most two. The true table has
   rank at least three by the population determinant argument in
   GLOBAL_RESULTS.md: undo invertible item channels, select the exponents
   0,a1,a1+a2 per pair and integrate products of strictly positive
   three-point determinants. This applies to each modelled group.
   Rank <=2 is closed. Thus probability convergence excludes escape,
   without asserting exclusion at any observed sample size.
2. A limiting flat item would be independent of the others, impossible
   because nonflat increasing response functions have strictly positive
   covariance under the true nondegenerate normal. Fixed computational
   activity refusals exclude accepted limits on the other artificial walls.
   Smoothness on the feasible side now follows from Gaussian domination
   locally and the finite positive alphabet. Marginal probabilities,
   not pointwise Bernoulli probabilities, extend smoothly to a neighborhood
   of the genuine faces.
3. Require regularity at every possible accepted limit, not just at one
   truth. In the registered design the additional full expected condition
   gate enforces it: a shared g column changes a reference item mean by
   E[1-L]>0, uniformly bounded below over the compact item box with
   reference N(0,1). Cauchy-Schwarz against that binary observation gives
   a positive lower bound on at least one full information diagonal,
   including the reference fraction. Thus the condition gate implies a
   positive lower eigenvalue at limits. The H0 restriction is full column
   rank. Without this argument, positive definiteness at individual
   computed points alone would not exclude singular limits.
4. The resulting closed subset of F is compact. Full rank of the probability
   Jacobian gives a locally invertible square minor, even at a boundary by
   smooth extension. Each accepted limit is isolated in F, hence there
   are finitely many, say theta_j. Empty set implies asymptotic refusal.
   No enumeration is required. With probability tending to one on A,
   c is near one of these points, by compactness and continuity. Label
   it j by its nearest representative for the proof only. The inverse
   minor also gives the same preliminary rate in parameter distance.

For the stronger root-a rate let s_a be the average pilot H0 score,
d0=c-theta_j, and v an outward normal within the registered residual
bound of s_a(c). Then v'd0>=0. The finite-alphabet LLN and positive
expected H0 information give local negative Hessian >= kappa I for
some kappa>0 with probability tending to one simultaneously in these
finitely many neighborhoods. Integrate on the feasible segment:

    kappa ||d0|| <= ||s_a(theta_j)|| + ||s_a(c)-v|| = O_p(1/sqrt(a)).

The inequality is immediate for d0=0. The raw score at each representative
is centered under the same law, whether or not a coordinate is on a face.
No global separation calculation or consistent label estimate is needed.
Even the preliminary distance rate alone suffices for the registered split.

## Quadratic program and the large translation

Let b be holdout size, z the full raw H1 score at c divided by sqrt(b),
I the per-person expected H1 information there with holdout weights.
Use coordinates (delta,gamma,phi) = (tested shifts, all g and 1-u,
regular nuisance). Profile phi in both z and I by the same Schur map.
Call the resulting score (s,t) and information

    J = [ A B ; B' C ],     H=C^(1/2),    D=(A-B C^-1 B')^(1/2),
    X=D^-1(s-B C^-1 t),    Y=H^-1 t,      R=H^-1 B' D^-1 .

Use symmetric positive roots. These inverse symbols denote solves.
The whitened local displacement for (h_delta,h_gamma) is
(u,Ru+H h_gamma) with u=D h_delta. With l=-sqrt(b) gamma(c)
and K=H{w:w>=l}, compute

    T=||X||^2 + dist^2(Y,K)
      - min_{u,w>=l} [||X-u||^2 + ||Y-Ru-Hw||^2].

This is a quadratic score contrast. It does not require a fitted H1
maximum. Non-genuine walls are asymptotically inactive around the
representatives. The program need not approximate a global LR, and a
bounded-displacement LAN formula about c alone would be insufficient
for a vanishing pilot fraction.

Let Z_j be the standardized holdout score at theta_j. Finite pattern
frequencies or a score Taylor expansion give on A

    z = Z_j + I(c) sqrt(b)(theta_j-c)
        + O_p(||d0|| + sqrt(b)||d0||^2).

Indeed the centered empirical derivative discrepancy is O_p(b^-1/2)
per person, and substituting I(c) for I(theta_j) costs the second term.
The fixed pilot rule has a of order n^(2/3), so sqrt(b)/a tends to zero.
The potentially divergent first-order displacement is not a small error.
Use **the same information** for the displacement and the maps. Regular
nuisance drift cancels under profiling. Both representatives are null,
so the tested displacement vanishes. For (X0,Y0) obtained by applying
the maps at c to Z_j,

    X = X0 + o_p(1),    Y = Y0 + H q + o_p(1),
    q = sqrt(b)(gamma(theta_j)-gamma(c)).

Subtract Hq from Y and from both feasible sets simultaneously. The new
lower vector is exactly l-q = -sqrt(b) gamma(theta_j). It is zero on
true genuine faces and tends to minus infinity on interior coordinates.
This identity also holds for every Gaussian comparison argument x.
It is a proof device only. No true faces are supplied to the algorithm.
It avoids multiplying an estimated-minus-limit rotation by a diverging
translation. Replacing H by its limit before cancellation is unjustified.

For estimated arithmetic the score error must be o_p(1) after scaling
and information error times 1+sqrt(b)||d0|| must vanish. The registered
M1 budgets suffice. The numerical program must enclose the same exact
object, even when large terms cancel. Earlier M1/M2 point examples do
not prove that numerical requirement on future analyses.

## Limit, random selection and refusal

After translation the sets all contain zero. On bounded arguments the
minimizers stay bounded: the objective at zero bounds both residuals
and H is uniformly invertible along convergent sequences. The remaining
lower bounds are eventually inactive on bounded sets. This proves
convergence of both distances via bounded minimizers and feasible
approximation. The limit retains all m physical directions, with free
lines for interior coordinates. The fixed finite representative set
allows simultaneous approximations.

Take the conditional Gaussian upper-tail rank with X' standard normal,
fixing Y and the maps numerically. For each limiting representative,
X0 and Y0 converge to independent standard normals by the score CLT
and whitening. For fixed y, write q(u)=dist^2(y-Ru,K). Then T(x)
is a constant plus the conjugate of ||u||^2+q(u) at 2x. Its strong
convexity modulus is at least 2/(1+||R||^2) since the primal gradient
is 2(1+||R||^2)-Lipschitz. Each line meets a level set in at most
two points. Thus the comparator has no atoms, the rank is continuous
under the preceding convergence by dominated convergence, and the
limiting rank is uniform conditional on limiting Y. There is no assertion
of finite-sample conditioning on an estimated geometry or a lattice Y.

For each j take the ideal limit-geometry rank applied to Z_j. It depends
only on holdout responses, has cdf tending uniformly to the identity
and is independent of the pilot. The actual ideal rank on A differs by
o_p(1) from the selected one. Sum over pilot events A and label j,
using finiteness. This proves the stated size bound, even if selection
probabilities oscillate. Using a rigorous upper endpoint and refusing
later can only shrink the rejection event. Conditioning on final success
can instead inflate size: accepting only ranks below .05 makes rejection
certain among those accepted. Count all refusals in the denominator.

For each true family member its own null model must be correctly specified,
including the restrictions on other items. Under this condition the usual
first true rejection argument and a finite union bound give asymptotic
strong Holm FWER under arbitrary dependence: the first rejected true
rank must be <=alpha divided by the number of true hypotheses. A
misspecified joint null under partial alternatives is not repaired by Holm.

## Sharp failure modes

* Consider two independent Bernoulli bits with means 1/2+s and
  1/2+delta+s^2 near zero. Test delta=0 at s=0. At a pilot center s,
  the efficient tested direction removes the linear nuisance signal
  but leaves mean standardized drift 2 sqrt(b) s^2 to leading order.
  Indeed the two whitened mean discrepancies are asymptotically
  (-2s,-2s^2), and the tested normal to the nuisance tangent is
  proportional to (-2s,1). An exact pilot null MLE has sqrt(a) s
  converging to N(0,1/4). With a asymptotic to sqrt(b) the limit is a
  noncentral mixture, yielding excess two-sided rejection even with
  exact KKT. At a proportional split, mere consistency plus o(1)
  average KKT and D/a going to zero also fail: take s=b^(-1/4).
  Neither counterexample passes all registered rate requirements.
  Independent genuine-face nuisance blocks can be appended.
* Two separated charts for three independent bits with probabilities
  (1/2+delta,1/2,1/2+s) and (1/2,1/2+delta,1/2+s) share exactly the
  null laws. Each is regular. The null optimizer in s can be identical
  on both, with the very same saturated gap and KKT. Selecting the
  larger absolute tested score on the analysis data gives limiting size
  1-(1-alpha)^2, not alpha. This falsifies unrestricted same-sample
  selection even with exact geometry in each chart. It is a logical
  counterexample, not evidence of two aliases in these archived IRT fits.
* The fixed diagnostic tolerance for KKT alone cannot establish a rate.
  Information positivity at just one representative cannot control other
  singular limits. The pilot must be independent of the holdout also
  for anchor choice, solver tie breaks and any branch selection.

## Power and comparisons

Under a contiguous path with full-sample local mean shift h, holdout
fraction beta and matching representative, the Gaussian mean becomes

    (sqrt(beta) D h_delta,
     sqrt(beta) [R D h_delta + H h_gamma])

after translation. Power is the probability of the limiting conditional
rank rejection region at that mean, before refusals. With another selected
representative use the whitened, profiled score mean from the cross
moment sum_g pi_g sum_y score_j(y) dot_p_g(y), where dot_p is the true
local law derivative. It can have zero tested component. With vanishing
pilot fraction the pilot law under contiguous alternatives has TV distance
o(1) from its null law by the finite-alphabet KL expansion. Along any
subsequence with limiting pilot selection weights, average the branch
powers with those weights, including zero for pilot refusal. Further
refusals can reduce that upper bound. Accurate upper endpoints and
asymptotically absent refusals are needed for equality. No general power
guarantee follows for fixed alternatives outside the acceptance region.

* **Registered split.** beta tends to one. No first-order information
  penalty at a matching regular branch, unlike a fixed half split
  (root signal multiplier 1/sqrt(2)). Small pilots can increase
  numerical refusals and wrong-branch selection. A pilot-only saturated
  gap gate may reject fixed alternatives with probability tending to one:
  this is a local test proposal, not an omnibus consistency result.
* **Full sample with stable selection.** Same expansion and calibration
  if accepted labels converge to one deterministic representative, or
  every possible label gives the same limiting rank almost surely.
  Independence is then unnecessary. More generally, joint asymptotic
  independence of the selector and the vector of ideal ranks suffices.
  Stability is an assumption to prove, not demonstrated by convergence
  flags. At a unique regular branch this route has the same first-order
  local power and potentially fewer refusals. It is not a fallback after
  a split refusal.
* **Exact anchor discordance.** For invariant increasing studied and
  anchor curves, the probability of studied-only success in one group
  plus anchor-only success in another is <=1 by ordering abilities.
  The one-sided conditional Fisher comparison in GLOBAL_RESULTS.md is
  finite-sample valid under independent sampling and a fixed anchor.
  It avoids geometry, optimization and pilot refusal. Under strict slack,
  contiguous alternatives have vanishing rejection probability, while
  sufficiently separated violations can be detected consistently.
  It cannot test equal slopes with free difficulties. Preserve its own
  within-item multiplicity as well as planned Holm.

The registered pointwise theorem is a sufficient alternative when random
regular-fibre selection cannot otherwise be controlled. It proves no
global LR equivalence, optimality, feasibility at current sample sizes,
or improvement over the other methods in every design.
