# Separate research protocol U1 | null pilot feasibility only

Parent 1bac8eb4d2e0274d3e4c91e7a4c5845ee5b7517e. Authorization pending.
The saturated-gap study at 89130351 is closed for futility. Its B and C
remain stopped. This separate procedure replaces that study's localization
screen and studentization prospectively. It cannot change any LR result,
gate, historical refusal, ledger, evidence, status, public output or
method after seeing data. No activation, size or power study here.

## Frozen method

In each full group of N_g people take the first a_g=ceil(k N_g^(2/3))
by response-independent order, k=3 for 3PL and 4 for 4PL. Compute by
smallest integer with a_g^3 >= k^3 N_g^2. Fix assignment across all
hypotheses. Write b_g=N_g-a_g. For the actual scope let n=sum N_g,
A=sum a_g and b=sum b_g. Use scope totals also for a pair. Require
b_g>=600 in this study, positive group shares, at least two people per
group and b-number_of_groups >= d. The latter is a rank necessity.
600 is a design restriction, never proof of accuracy. Require actual
full rank. No shrinking the pilot, reverse split or replacing groups.

|N_g|3PL pilot / holdout|4PL pilot / holdout|
|---|---:|---:|
|1000|300 / 700|400 / 600|
|8000|1200 / 6800|1600 / 6400|

Use exactly the null laws 0,1, group order, fixed 12-item design, anchors,
levels, all six charts and 24 slots per dataset in
ORTHOGONAL_VALIDATION_PROTOCOL.md. Reuse STAGE_A_CLOSURE.md for
truth witnesses. Pilot-only H0 candidate as in its B solver specification,
one deterministic cold return. Keep all inherited convergence, source,
parity, physical feasibility and KKT, wall, ridge, observed curvature,
expected H1, nuisance, residual and M1 gates of ORTHOGONAL_PROTOCOL.md
including actual pilot and holdout weights, condition <=1e8 and Euclidean
average exact-normal residual <= A^(-3/4). The saturated gap is absent
from U1. No candidate, branch, sign, direction, information projection
or retry may be chosen using holdout results.

For each group let f=(N_r/b_g)_r denote its vector of holdout frequencies,
N_r the holdout pattern counts, q=p_g(c) the continuous-normal candidate
probabilities at the frozen pilot c. Require in **every** group

    U = sum_r N_r(N_r-1)/(b_g(b_g-1)) - 2 f'q + q'q
    V(q) = sum q_r^2 - 2 sum q_r^3 + (sum q_r^2)^2
    U <= log(n) sqrt(2 V(q)) / a_g .

Use natural log, positive V, all 4096 cells, and the signed U without
truncation. Use outward arithmetic to prove the inequality. Missing or
ambiguous checks refuse. This threshold scales with pilot accuracy.
It is not a holdout critical value.

Use actual holdout design proportions for expected information I(c) and
full-span W and J as in ORTHOGONAL_PROTOCOL.md. Preserve all m=12/24
directions including genuine boundaries. Set r_gi=s_delta-W s_eta from
the **raw** physical H1 scores at embedded H0. Let bar r_g be the group
average. Use

    Z = sum_{g,i} r_gi / sqrt(b)
    C = sum_g (b_g/b) sum_i (r_gi-bar r_g)(r_gi-bar r_g)'/(b_g-1)
    Q = Z' solve(C,Z).

Center only the covariance. Require C separately verified positive and
condition <=1e8. Keep J and every parent check. No ridge, pseudoinverse,
clipping, active-set selection or diagonal approximation. Enclose all
sums, solves, and Q, including M1 uncertainty. Require averaged score,
expected information and empirical covariance errors <= b^(-3/4) in
the parent norms. For engineering parity only enclose central chi-square_d
survival for this score, use the upper endpoint and retain width
<= min(.01,1/log(b+2)). Never apply this law to a boundary LR.
Ties, refusals (unit internal slots) and planned Holm M=2 joint, M=6
pooled pairwise follow the parent. No release.

## Independent audit of the supplied proposal

These results concern the user-supplied formula. The external scratch
implementation was inaccessible. Assume fixed finite alphabet, independent
subjects, positive limiting group proportions, fixed regular null and the
compactness, full-rank fibre, linked chart, smoothness, numerical and
nondegeneracy conditions of SPLIT_SCORE_PROOF.md and ORTHOGONAL_AUDIT.md.
They apply to the actual chart of each true null. Witnesses at generating
points alone do not establish regularity of every accepted limit.

**Exact identities.** Put S(p)=diag(p)-pp', p the true group law. Given
the pilot, U is the pair average of inner products of independent
one-hot observations minus q in each factor. Its mean is ||p-q||^2.
The linear Hoeffding term is 2(f-p)'(p-q). The centered degenerate
kernel is the inner product of independent residuals about p. Hence

    Var(U | pilot) = 4 (p-q)' S(p) (p-q)/b_g
                     + 2 tr(S(p)^2)/(b_g(b_g-1)),
    V(p) = tr(S(p)^2).

V(q) alone is not the variance at an estimated q. Also
U=||f-q||^2-(1-||f||^2)/(b_g-1). This identity handles a holdout
screen without assuming its independence of the score.

**Localization on passing.** V<=1. On the joint pass event the triangle
inequality and the empirical multinomial rate give, simultaneously,

    ||p-q|| <= ||p-f|| + sqrt(log(n)*sqrt(2)/a_g + 1/(b_g-1))
             = O_p(sqrt(log(n)/a_g)).

All on-pass statements bound intersections with pass, without dividing
by pass probability. Reuse the parent escape exclusion, compactness and
local inverse minors. They give the same preliminary parameter rate
to a finite set of regular null representatives. No global optimization
claim. The exact pilot normal residual and local pilot curvature then
give O_p(A^(-1/2)) by the parent variational inequality. Even the
preliminary rate suffices since sqrt(b) log(n)/A -> 0. A singular fibre
would invalidate the inverse-rate step.

**Null acceptance is conditional on pilot quality.** For a root-A pilot
at a matching regular representative, V(q) tends to V(p)>0 and
a_g U=O_p(1), while log(n) sqrt(2V(q)) diverges. Thus the U screen
alone passes with probability tending to one on such pilot branches,
provided numerical error is negligible relative to log(n)/a_g.
Require certified U and threshold widths <=1/a_g each. Localization
on pass cannot be inverted to prove pilot success. A solver returning
a fixed wrong law at positive distance makes U converge to a positive
constant even under a true null. Other gates can also refuse. No
unconditional convergence or acceptance guarantee follows.

**Studentization and genuine faces.** Pick the nearest limiting label
by pilot coordinates alone with fixed ties, extending the rule arbitrarily
outside the regular patches. This theoretical label uses no holdout
selection. At each true representative the pooled expectation of
r times the nuisance score transpose is zero by W. A one-sided feasible
derivative has the same linear cancellation because projection uses
the entire nuisance span, including g=0 and u=1. Positive smooth
marginal probabilities suffice for these derivatives. The numerator
differs from that label's oracle sum by
O_p(||h||+sqrt(b)||h||^2)=o_p(1), h the parameter error. By finite
alphabet LLN and continuity the group-centered C tends on that patch
to the weighted within-group covariance J at the label. Centering
does not correct a biased numerator. The oracle standardized statistic
has the central chi-square_d limit at each fixed label. Summing the
independent pilot label events and bounding the rejection intersection
by the oracle events yields limsup Pr(reject at t)<=t, 0<t<1. Later
holdout refusals only remove rejections. No conditional-on-final-pass
calibration follows. Planned Holm retains pointwise asymptotic strong
FWER per correctly specified family by the first-true-rejection bound.
No uniform, finite-sample, or LR chi-square conclusion.

**Fixed alternatives.** If the true group laws have positive distance
from the closure of the joint null image in maximum group L2 norm,
the same triangle bound forces pass probability to zero. Consequently
unconditional rejection probability tends to zero even for a strong
fixed effect. This is an inconsistent general-purpose DIF test against
such alternatives. No such separation is presumed for a particular
alias. Contiguous shifts need not incur this failure, but fibre choice,
information and refusals can eliminate power. No universal power claim.
Never drop the screen after observing this effect.

## Smallest null-only feasibility request

Eight cells (both models x both N_g x both null laws), three independent
datasets per cell, 24 total, 576 planned slots. No power alternatives,
LR refits, translated comparators, calibration or promotion. Primary
sentinels fixed to M3 joint omnibus at N_g=1000, law 1, one per model.
Three is minimal for a zero-success screen against .80 using a 95%
simultaneous two-sided Bonferroni guarantee across both sentinels.
At .80 the zero-success chance is .008 < .0125, versus .04 for two.
Use 97.5% two-sided Clopper-Pearson for those two marginal acceptance
rates. All other intervals are descriptive 95% exact by dataset.
No treating correlated slots as independent replicates. This cannot
establish high acceptance or estimate Type I error.

Primary success per dataset is completion through all score gates for
that sentinel. Record separately the counts entering, converging,
passing pilot checks, U checks, C checks and final parity, plus every
failure flag, CPU, wall and peak aggregate RSS. Zero successes in either
sentinel is a futility signal. Otherwise feasibility remains uncertain.
Require independent R verification of the first dataset per cell through
every reached gate, including early refusals, and independently check
the first completed slot per model if outside that subset. Use the parent
B tolerances, enclosures, exact classifications, p.adjust checks, raw
data replay and source binding. Missing parity is inconclusive. No
additional dataset to obtain a pass.

Use the parent SHAKE256 sampling specification with new ASCII domain
"psikoanaliz/1bac8eb4/U1/null/v1", stage integer 1, laws 0,1 only,
replicates 1..3. Freeze source, dependency and seed manifests before
any execution. Order by replicate, model, size, law. Retain append-only
reservations, outcomes, timeouts and exceptions. No redraws, retries,
pilot changes or replacement. Single worker and one BLAS thread,
aggregate 6 CPU hours including R, 12 wall hours, 900 s wall per dataset,
2 GiB aggregate peak RSS. Any infrastructure, identity, resource or
parity failure stops execution with partial results only. No execution
until separately authorized.
