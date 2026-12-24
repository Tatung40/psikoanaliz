# Full-span orthogonal score: independent audit

Prospective design e6fca6ec on 2765fd09. No change to LR, its reference
distribution or its receipts. Pivotality below concerns only the newly
defined score. This distinction is essential even at a fixed null.

## Pointwise theorem

Let the pilot and holdout have sizes a and b. Assume the complete finite
alphabet, independent people, fixed positive limiting group fractions,
registered identification and smooth local marginal likelihood of
SPLIT_SCORE_PROOF.md. The true law belongs to the tested null, with
strictly increasing nonflat item curves. The same fixed physical H1 chart
embeds each accepted null representative theta_j=(0,eta_j), collecting
all shared asymptotes, common reference levels and latent terms in eta.
Every possible accepted limiting representative must have full expected
information and no computational wall. Genuine endpoints are allowed.
The result holds at each such fixed distribution. It is not uniform near
loss of identification or vanishing probabilities.

For a score sample with weights pi_g use the candidate expected Fisher
and the notation of ORTHOGONAL_PROTOCOL.md. Define

    L_c = J_c^(-1/2) [Id, -W_c],    psi_c(g,y) = L_c grad log p_g(y;c).

These are solve identities. No unconstrained fit or infeasible
probability is required. At c the score has groupwise mean zero and
pooled covariance Id. Exact orthogonality gives

    L_c I_c = [J_c^(1/2), 0],
    sum_g pi_g sum_y psi_c(g,y) D_eta p_g(y;c) = 0.

The second identity uses matching design weights. Consequently the
derivative in c of the expected estimating function under the fixed
law at c is also zero in every nuisance direction. The finite alphabet
and strict positivity give a smooth extension of the marginal laws
around genuine endpoints. One-sided nuisance directions span their
entire linear space. Orthogonality to the span annihilates all first-order
nuisance drift without classifying the active faces. It does not identify
the feasible tangent cone with a linear space for the LR problem.

### Selection and rate

Let A be pilot acceptance. The inherited gap rule gives probability-law
error O_p(sqrt(log(a)/a)) there. By the previous rank argument, escaping
latent parameters would force a two-pair table of rank at most two,
whereas the true law has rank at least three. Flatness would make an
item independent of all others. Fixed wall refusals and the full expected
condition gate exclude improper limiting charts (a shared g derivative
on the reference group bounds the information scale from below).
Compactness and a nonsingular probability minor at each accepted limit
then give finitely many isolated possible representatives. Local inversion
gives the preliminary parameter rate to one such representative j.
This requires no global likelihood ordering. Without these premises
localization is not automatic.

In the pilot H0 chart, strong local curvature by the finite-alphabet LLN,
physical normal residual and feasibility give

    kappa ||c-theta_j|| <= ||average pilot score(theta_j)|| + a^(-3/4).

Thus c-theta_j=O_p(a^(-1/2)) on A. The proof uses the raw score at
theta_j and the candidate normal's nonpositive product with theta_j-c.
The physically constrained estimator need not be asymptotically normal.

### Holdout

Put X_b(c)=b^(-1/2) sum psi_c and Q=||X_b(c)||^2. On the pilot event for
label j the exact linearization about that law gives

    X_b(c) = X_b(theta_j) + O_p(||c-theta_j||)
                             + O_p(sqrt(b)||c-theta_j||^2).

For the stochastic term, multiply the centered vector of holdout pattern
frequencies by the smooth difference of the two score maps. For the
mean term expand the true law at c, using both identities above. All
bounds are simultaneous near the finite set. This needs o_p(b^-1/4)
nuisance error, not necessarily a root-b pilot. The registered pilot
gives sqrt(b)/a -> 0.

The vector at each fixed j tends to standard Gaussian by the score CLT,
independent of pilot selection. For an arbitrary sequence of selection
probabilities sum over the finite events A_j. For 0<t<1, with p+ the
upper survival enclosure or one internally on refusal,

    Pr(p+ <= t) <= t Pr(A) + o(1).

This follows by enlarging the ideal rejection event by a vanishing
perturbation and using continuity. It does not require convergence of
the label probabilities or identical nuisance tangent spaces. Later
refusals can only decrease the unconditional rejection event. No
conditioning on an arbitrary final acceptance event is legitimate.
If all checks pass with probability tending to one and widths vanish,
Q tends to chi-square_d and the rank is asymptotically uniform.
No conditional cone program is needed for Q. In the earlier translated
Gaussian coordinates Q is ||X||^2, not the difference of two distances.

The exact matrix is continuous-normal, not a fixed GH likelihood.
An average score error o(b^-1/2) and information error times
1+sqrt(b)||c-theta_j|| tending to zero suffice with verified pivots.
The latter accounts for potentially large raw nuisance scores before
projection. The parent M1 budgets imply these rates. A fixed KKT
tolerance, agreement between engines or a single matrix certificate
does not imply them. Bound solve and arithmetic errors through Q itself.
Use the smallest certified nonnegative lower endpoint of Q for the
upper survival probability (the mathematical norm is nonnegative).
Do not substitute a raw signed LR.

## Comparing sampling schemes

* **Pilot point, holdout score (registered).** Only one H0 candidate
  is required for the statistic. With a of order n^(2/3), drift is
  O_p(n^-1/6). Hence convergence can be slow. No pilot observation
  contributes directly to the tested score. Independent pilot geometry
  allows the bias sensitivity analysis below.
* **Full-sample local H0 refit anchored by the pilot.** Prove that the
  full candidate stays in the same pilot-selected patch, e.g. require
  distance <= log(a)/sqrt(a) from c, full physical residual o(n^-1/2)
  and the other gates. Local curvature then gives root-n error to the
  same theta_j. Mere initialization is insufficient. Recompute expected
  information and scores with full design weights. The same expansion
  holds despite score dependence by finite-alphabet equicontinuity.
  At each fixed j the pilot's centered score contribution is
  O_p(sqrt(a/n))=o_p(1), simultaneously for all labels. Thus the
  full statistic and holdout version differ by o_p(1) in standardized
  score on joint acceptance. The second-order mean remainder is now
  O_p(n^-1/2). Even full scoring at the original pilot point has the
  same first-order limit, without this improved remainder. Reuse of
  a nonvanishing pilot fraction would require a new argument.
* **Cross-fitting.** Select the patch once by the independent pilot.
  Use a fixed number of disjoint holdout folds with positive limiting
  proportions and matched limiting group mixtures. Require each
  training candidate to remain in that patch with o_p(n^-1/4) error.
  Use evaluation-fold weights, a common physical orientation and
  continuous symmetric whitening. Sum fold scores with weights
  sqrt(b_k/b) before squaring. Centered terms reduce to the common
  holdout influence sum, remainders vanish for fixed fold count.
  No independence between trained folds is assumed. Cross-fitting alone
  removes neither quadratic bias nor alias selection. It adds solves
  without first-order benefit in this fixed-dimensional setting.

### Failure examples

Use the two regular Bernoulli charts in SPLIT_SCORE_PROOF.md. Selection
by the larger absolute full tested score yields 1-(1-alpha)^2 instead
of alpha under the null. Even individually independent training folds
can fail: give two equivalent null charts opposite tested derivatives
(e.g. Bernoulli means 1/2 + delta and 1/2 - delta on disjoint patches).
Choose each fold's sign by the other fold's standardized score. For
independent limiting normals Z1,Z2 the absolute combined score becomes
(|Z1|+|Z2|)/sqrt(2), the maximum of the absolute independent sum and
difference rotations. Size is again 1-(1-alpha)^2. These are logical
counterexamples, not evidence for an actual second IRT fibre.

## Quadratic bias and a defensible correction

Put h=eta_j-eta_c. Under the null the conditional mean of the independent
holdout score is

    m_c = sqrt(b)/2 sum_g pi_g sum_y psi_c(g,y) D_eta^2 p_g(y;c)[h,h]
          + O(sqrt(b)||h||^3).

It is the probability Hessian, not just the log Hessian. The covariance
is Id+O(||h||) under regularity. The leading shift is vector-valued
and random. Its sign is not known from KKT or from the smallest
information eigenvalue.

For independent Bernoulli means 1/2+s and 1/2+delta+s^2 under truth
s=delta=0, projection at a null pilot s leaves mean 2 sqrt(b) s^2
to leading order (the tested normal is proportional to (-2s,1) in
mean coordinates). With a/sqrt(b)->1 and an exact regular pilot MLE,
sqrt(a)s tends to N(0,1/4). The limit is a mixture of noncentral
chi-squares with random noncentrality, not a central tail, even without
a boundary. Cross-fitting does not force such shifts to cancel.

**Sensitivity rule only.** Suppose ||h||<=r on an event failing with
probability at most beta, and B bounds the operator norm of the pooled
vector-valued second derivative of sum pi_g sum psi_c p_g along that
whole segment, holding psi_c fixed. Then

    ||m_c|| <= rho = sqrt(b) B r^2/2.

Use a verified null-law confidence set instead if easier: maximize the
norm of sqrt(b) sum pi_g sum psi_c (p_g-p_g(c)) over that set, retaining
all observational aliases. An H0 KKT receipt does not by itself certify
a finite r. A finite-alphabet simultaneous multinomial confidence box
alone can be too wide. A local inverse bound needs evidence that a
representative of the true law lies in the covered patch.

For independent holdout scoring, conditional CLT for the centered score
and covariance convergence give an asymptotic upper p-value

    min(1, beta + sf_ncx2(Q_lower; d, rho^2)).

Indeed Gaussian ball probability is decreasing in displacement norm
(slice along the mean direction). On the coverage event the reported
tail dominates the correct Gaussian rank. Pay beta once for coverage
failure per marginal p. The conditional approximation is simultaneous
over pilot choices near the finite regular set: bounded summands,
nonsingular covariance and a subsequence CLT give uniform ball error
there (for bounded shifts by compactness and continuity, for unbounded
shifts by the limiting half-space along a convergent direction).
For finite-sample validity an explicit additional approximation error
bound, including covariance mismatch, is indispensable. Without independent
scores, do not condition on a fitted shift. A plug-in squared bias, a
noncentrality at the mean bias, or a smaller selected radius after seeing
Q is not justified. The registered primary rule needs no correction in
the pointwise limit. It has no certified finite-sample tail.

## Efficiency and the exact minimax scope

At a matching branch, under contiguous tested shift h/sqrt(n) and
feasible nuisance drift, Q has ideal noncentrality
(b/n) h'J h to first order. This is the local power law before
refusals. A different alias uses the covariance with the true path
score instead of J h and can have zero power beyond size. The pilot
law changes by o(1) in total variation for contiguous paths since
a/n->0. No universal branch-independent power conclusion follows.

The residual is the L2 projection off the linear nuisance span.
Among regular asymptotically linear procedures insensitive to every
feasible nuisance drift, orthogonality to the cone implies orthogonality
to its span. The efficient influence J^{-1} times the residual attains
covariance J^{-1}: subtract it from any normalized influence with the
same derivative constraints, and the difference is orthogonal to the
efficient influence. This is a span efficiency statement. One-sided
nuisance information can help other procedures.

A sharper maximin result holds **in a fixed Gaussian branch**. In
whitened coordinates X and Y are independent, with means h and Rh+k,
respectively. The nuisance cone K has interior in its full space.
Under the null h=0. Require size <=alpha for every k in K. Take all
directions ||h||=r and arbitrary k in K under the alternative. Choose
y0 deep enough in K that y0-Rh is in K simultaneously on the sphere
(scale an interior ball). Against that subfamily Y has exactly its
null law at k=y0. Mixing h uniformly on the sphere gives likelihood
ratio exp(-r^2/2) times the spherical average of exp(h'X), strictly
increasing in ||X|| by symmetry and the even power series. The
Neyman-Pearson bound on this average bounds every test's worst-case
power. The radial test attains it for every h,k on the sphere. This
also gives the bound for ||h||>=r by radial monotonicity. It is a
maximin theorem for the standardized spherical criterion with
unrestricted nuisance, not a general minimax verdict for physical
effect sizes, selected aliases, finite samples or actual refusal rules.

Counterexample to blanket optimality: take d=m=1, K=[0,infinity),
R>0, alternative h<0 and k=0. Reject for small (X+RY)/sqrt(1+R^2).
This is level alpha for every null k>=0 and has alternative standardized
shift h sqrt(1+R^2), strictly improving on even the X-only directional
test at that boundary. Extra independent coordinates can be appended.
Thus exact cone conditioning and the radial score do not uniformly
dominate one another by a span efficiency argument.

## Families, selection and size

Same linear chart as POINTWISE_BOUND_PROTOCOL_V2. Entries below give d
and the dimension of the entire nuisance span (3PL / 4PL). All 12/24
genuine coordinates are included.

|scope|tested|d|nuisance|
|---|---|---:|---:|
|three-group omnibus|a,b|4|44 / 56|
|three-group uniform|b|2|42 / 54|
|three-group nonuniform|a|2|46 / 58|
|pairwise omnibus|a,b|2|40 / 52|
|pairwise uniform|b|1|39 / 51|
|pairwise nonuniform|a|1|41 / 53|

Use group-minus-reference contrasts in physical a and b. In the uniform
chart slopes of both studied items stay common. In the nonuniform chart
both difficulties can differ. In omnibus and nonuniform allow the other
studied slope to differ. Preserve all other equalities, anchor identities
and focal latent freedoms. A pooled pairwise family consists of separate
two-group analyses on their own reference metrics. Transformed parameters
must be feasible and regular on each. No label-invariance assumption.
Check d against the actual parameter counts. No theorem for a misspecified
null, contaminated anchors, unregistered purification, or an item with
uniform b interpreted under unequal slopes. Only omnibus geometry at the
two archived H0 points was checked here.

With true null set H and fixed planned M, a first true Holm rejection
requires min_{i in H} p_i <= alpha/|H|. Sum the marginal bounds. Thus
strong asymptotic FWER <=alpha for each family under arbitrary dependence
when every corresponding true null is correctly specified in the actual
configuration. Missing results occupy one internally; do not shrink M or
report their p. M=2 for each joint family and 6 for each pooled pairwise
family. No across-family correction is implied. Conditioning on final
success is unsafe (accepting only p<.05 can give conditional size one).
Refusal-adjusted power is the probability of both acceptance and rejection.
Vanishing pilot fraction removes first-order sample loss at a matching
branch, not loss from alias selection or refusal. Fixed alternatives
outside the null image may trigger asymptotic pilot refusal.

## Executed algebra checks

Only retained interval matrices from FISHER_RESULTS.md were used. The
scratch-file SHA-256 values in orthogonal.py were recorded for this audit.
The earlier repository stores spectral summaries, not those transient arrays.
No likelihood, quadrature, response, optimization or M2 experiment was run.

|row|direct Python minimum lower|staged R minimum lower|condition upper Python / R|
|---|---:|---:|---:|
|45|.0023298416|.0018434297|33.14 / 46.57|
|77|.0007422034|.0006250771|104.92 / 131.05|

Both proofs use a proposed elimination [Id,-W]. With full blocks A,B,C
the congruence exceeds the true Schur matrix by
(WC-B) C^{-1} (WC-B)'. Its norm is bounded by the squared Frobenius
residual over the verified nuisance minimum. Python uses the full
48/60-dimensional arrays directly. R uses independent retained matrices
after the 32 regular directions were profiled. The first R row 77
calculation failed the sufficient Cholesky residual test r<1 on the
propagated staged interval. That check remains inconclusive. Retaining
the staged coefficients and lifting the rows to the original full chart
allows a single rigorous residual bound. This works because the first
four columns remain identity and the minimum over both nuisance blocks
is the same joint minimum. No changes to pivots or thresholds. The
32 corresponding entries are compatible. Maximum midpoint difference
2.087e-11 or less. Overlap is not the proof. R emitted startup locale
warnings. No accepted inference or actual p-values follow.

For reproduction with the exact retained files in a scratch copy, run
python orthogonal.py PATH_TO_RSCRIPT with assertions enabled. Supply
the earlier direct.dll and pinned dependencies. Both scripts use the
existing independent spectral tests. The output JSON records both
4 by 4 interval matrices, maximum midpoint differences and residual
penalties. Spectral tuples use the FISHER_RESULTS.md conventions.
