# Orthogonal DIF validation | prospective decision sequence

Frozen against cae3903fb1d776164d47222e7847ba1c7d358668. Registration
only. No execution authorized. Primary method exactly ORTHOGONAL_PROTOCOL.md
with SPLIT_SCORE_PROTOCOL.md, ORTHOGONAL_AUDIT.md and their inherited
gates. Preserve every LR requirement, every historical failure, all 699
statuses and the stopped ledger. No public inference. No tuning after
seeing results. Each later stage needs explicit approval.

## A. Deterministic witnesses and futility first

Independent Python and R. Reuse the archived omnibus proofs as controls
without rerunning them. For each new **null** truth below, certify the
complete 4096-pattern probability and physical derivative tables once per
group under the continuous normal. Reuse within charts. Use independent
FISHER_RESULTS.md density versus moving-node derivatives and M1 enclosures,
rechecking strip and tail hypotheses for these new points. Never inherit
a point-specific error bound by analogy. Verify mass, derivative sums,
strict positivity and actual equality maps. Certify both studied items
in each joint chart and every ordered-by-index pair i<j, first group
reference. For a pair use a'=a sigma_i, b'=(b-mu_i)/sigma_i,
mu'=(mu-mu_i)/sigma_i, sigma'=sigma/sigma_i. Check walls after linking.
Use per-person equal group weights within scope. Balanced pilot and
holdout give the same weights. Rank witnesses do not require two sizes.

|chart|d|full ranks 3PL / 4PL|
|---|---:|---:|
|joint omnibus|4|48 / 60|
|joint uniform|2|44 / 56|
|joint nonuniform|2|48 / 60|
|pair omnibus|2|42 / 54|
|pair uniform|1|40 / 52|
|pair nonuniform|1|42 / 54|

Use the exact parent physical chart including common levels, both studied
items and all 12/24 asymptotes. Pull back by full equality and difference
maps. Verify H0 rank full minus d, full, nuisance, inherited intermediate
and final d-dimensional Schur blocks by independent positive eigenvalue
lower bounds, condition upper <=1e8, verified solves, no regularization.
Omnibus and nonuniform may share the physical full matrix, never their
tested columns. Record 2 models x 2 truths x 24 slots. These are local
witnesses only. Actual candidates must pass anew.

**Cheap, solver-independent exclusion.** Before requesting even one pilot,
bound the chance of meeting the existing total saturated gap <= log(A),
A the total pilot count for the actual joint or pair analysis. Compute
for all registered laws including alternatives. In each pilot group of
s people stratify by the ten responses other than anchors M5,M6. Pool
strata appearing exactly once with anchor outcome 10 or 01. Let r,t
be the respective pooled counts. For ANY admissible candidate the two
anchors remain conditionally independent given ability and the selected
stratum union, with increasing probabilities. Mixing over ability gives
nonnegative covariance. For its conditional table q this implies
sqrt(q10)+sqrt(q01)<=1 by q00 q11 >= q10 q01 and AM-GM.
Conditional KL contraction gives the following lower bound on that
group's saturated gap, writing 0 log 0 as zero.

    r log((r+t)/r) + t log((r+t)/t) >= 2 log(2) min(r,t).

Indeed the best discordant probabilities under that constraint are
(r/(r+t))^2 and (t/(r+t))^2. The inequality follows by binary entropy
concavity. An empty pool costs zero. This holds pointwise for the realized
partition, even though it depends on outcomes. No test of association
or selection correction is involved. Sum over groups. A strict violation
is a proved refusal without a fit.

For an a priori bound let k=floor(log(A)/(2 log(2))) by integer comparison.
Acceptance requires min(r,t)<=k in every included group. Poissonize
pattern counts independently with means s p. For each orientation j,
the count of qualifying strata is a sum of independent Bernoullis with
probabilities s p(x,j) exp(-s p(x)), where x indexes the ten other items.
Enclose its CDF at k by truncated Poisson-binomial recursion, using lower
probability endpoints for an upper bound. Add both CDF upper bounds,
divide by a lower bound for Pr(Pois(s)=s), cap at one. This conditions
back to exactly s people by an inequality. Multiply across independent
groups. No independence between the two orientations is required.
Report this upper bound U on pilot acceptance, hence also on unconditional
raw and adjusted power per slot. Family probability of any rejection is
at most min(1,sum U) over its slots. Compute with certified arithmetic
in both languages. This is deterministic integration, no Poisson draws.

If U<.80 in any complete-null slot, the prespecified .80 usability floor
for the full design is impossible. Finish A and stop before B. Report all
bounds, never substitute zero rates or claim measured size or power.
Rank failure, incompatible enclosures or unresolved proofs also stop
progression, distinguished from proved infeasibility.

## Frozen populations and streams

Twelve complete binary items M1 to M12 in this order. M3 and M7 studied,
ten fixed invariant anchors. Conditional independence, logistic
g+(u-g) expit(a(theta-b)). Exact decimal generating values, deliberately
varied slopes and difficulties. Group means (0,-.5,.5), SDs (1,1.2,.9).
Each group has n=1000 or 8000 independent people. Pilot first 100 or 400
per group, respectively. No reordering, same split and people for all
analyses of a dataset. No nesting across n.

    a = (.85,1.25,1.1,1.4,.9,1.05,1.2,.8,1.3,1,1.5,.95)
    b = (-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1,1.3,1.6,-.6)

Both models start with g=.12 everywhere. 3PL fixes u=1. 4PL starts
with u=.92. Law 0 is interior. Law 1 additionally sets g=0 on M1,M3,M7
and, for 4PL, u=1 on M2,M3,M8. These two complete nulls cover genuine
faces on studied and anchor items. Laws 2 to 5 start at law 1 and add
one effect only to M3 in group 3.

|law|coordinate|positive increment|
|---|---|---|
|2|b|.4 sqrt(1000/n)|
|3|b|.6|
|4|a|.4 sqrt(1000/n)|
|5|a|.6|

Analyze all charts for laws 0,1,2,3. For 4,5 exclude both uniform
families by design since the common slope assumption is false. Omnibus
and the shifted family have false M3 nulls jointly and in pairs 13,23.
Pair 12 and all M7 hypotheses remain true. Under 2,3 nonuniform is all
true with difficulties free. No across-family pooling or claims about
other slopes, sample sizes, aliases, imbalance or contaminated anchors.

Frozen independent bit streams. Concatenate ASCII
"psikoanaliz/cae3903f/orthogonal/v1" with seven uint32 big-endian integers
(stage 1=B or 2=C, model 3 or 4, law, n, replicate, group, person).
Replicate, group and within-group person indices start at one. Read
SHAKE256 output MSB first as the binary expansion of a uniform per person.
Invert the certified marginal pattern CDF in lexicographic binary order
(M1 most significant, 0 before 1), first CDF strictly above the uniform.
This integrates ability out exactly. Use 128 then 256 then 512 uniform bits with
directed CDF refinement. Ambiguity at the limit or a seed collision stops
the study. Never take another uniform. Independently replay in R from
the same stream specification. The statistical sampling model assumes
independent uniform streams. Freeze code, manifests, versions and hashes
before any draw. No reuse of previous study data or seeds.

## B. Independent engineering screen, only if A clears

Eight fresh datasets per complete-null cell and one per alternative cell
(80 total). No B dataset enters C. Use the exact H0 call of
core/python_mirt_dif.py analyze_joint at the base SHA with mirt 1.2.0,
original cold start, order, bounds and defaults (20000, 1e-9, 61).
One returned candidate only, no optimization against truth or holdout.
The candidate must independently satisfy continuous-normal checks.
For each slot first apply the deterministic gap lower bound. Record a
proved gap refusal even when no solver was needed. Distinguish screened,
attempted, converged, feasible, gap-passing, fully pilot-accepted, and
scored counts with exact denominators. Record every failure flag including
KKT, wall, ridge, observed and expected information, M1 and precision.
Use total pilot gap, Euclidean average normal residual <= A^(-3/4)
and existing physical KKT <=1e-5/person. Preserve both stencil scales,
stability <=.001, condition <=1e8, source, environment, parity and
all parent gates. For score size b use M1 average errors <= b^(-3/4)
and certified tail width <= min(.01,1/log(b+2)). No fixed GH substitute.
Gate failure refuses. No selection using holdout diagnostics.

On replicate 1 of each B cell, independently verify data, chart, probabilities,
continuous pilot gap, physical scores, observed diagnostics, expected
information, projections, Q, tails and Holm in R at identical supplied
coefficients wherever reached. Independently implement the calculation,
including R intercept -a*b and physical chain rule. Verify early exits
too. This checks the pilot output, without claiming independent agreement
between optimizers. Use independent outward proofs, compatible enclosures,
same classification, raw and Holm endpoint arithmetic within 1e-12 on
shared scalar inputs and exact decisions. Compare identical-input
midpoints for probabilities <=1e-10, log likelihoods <=1e-8 and KKT
<=1e-5/person. Require enclosure widths no larger than those tolerances
for these scalar comparisons. Preserve any tighter inherited limits.
Unknown or discordant parity stops advancement. Require one independently
completed Q per chart and model and at least 4/8 scored per complete-null
slot per cell to advance. This is a workflow screen only.

## C. Fixed independent rate study, contingent on A and B

Per model and size, 1900 replicates for each complete null and 625 for
each alternative. Maximum 25,200 datasets, each reused across all valid
hypotheses. These are ceil(.05*.95/.005^2) and ceil(.25/.02^2).
Design MCSE at size .05 is .005 or .00872 (partial null), worst-case
power MCSE .020. Record observed SE sqrt(rate*(1-rate)/N), including
for zero counts, always accompanied by two-sided 95% Clopper-Pearson
intervals. Unit of replication is a dataset, never an item or pair.

At .05 use certified upper endpoints. Holm sorts by ascending p, then
pair then item, with capped cumulative maxima of (M-k+1)p_(k).
M=2 jointly, M=6 pooled over the three pairs separately by family.
Retain refusals internally as one, report missing externally. Verify
against R p.adjust with explicit planned n. Count attempted-denominator
pilot and final acceptance, raw rejection of each true null, any Holm
rejection of a true null per family, raw and Holm rejection of each
false null, and at least
one false-null rejection per affected family. Refusal earns no rejection.
Report actual rejection of false nulls as power. Never pool partial and
complete nulls. Log conditional rates separately as descriptive only.

Prospective feasibility criteria for the orthogonal method, no release
rule. For **every** complete-null slot require pilot and final acceptance
lower endpoints >=.80, raw size point >=.025, raw size and family FWER
upper endpoints <=.075. For all alternative laws also require each
true marginal and family FWER upper <=.075. Require observed MCSE
<=.006 for complete-null error, <=.011 for other error, <=.020 for
power. Failing precision is inconclusive. Report power endpoints by
effect, including collapses from gap refusal, without a minimum power
claim. The .075 screen detects gross inflation, never proves level .05.
Use only an all-cells conjunction, no selecting passing cells or claiming
simultaneous interval coverage. No early success, redraw or enlargement.

## Comparisons and cost

On the same B datasets and, if budgeted below, all C datasets, pair
the score with the translated conditional statistic using the same pilot,
holdout, expected geometry and full translations under SPLIT_SCORE_PROOF.md
and certified M2 upper tails. Also evaluate the original full-sample
LR conservative envelope only through its own unchanged eligible route
and receipts, fixed m=12/24. Never apply the score tail to LR, substitute
Q for a missing LR, or manufacture a parity certificate. A structurally
unavailable method is labelled unavailable with the reason. Within an
available method its refusals count as nonrejections. Report paired
rejection differences with sample SD of dataset differences divided
by sqrt(N), both discordance counts, common acceptance and costs.
Different sample usage precludes interpreting this as pure calibration
efficiency. No winner selection, fallback, superiority or certification.

Single worker, one BLAS thread, aggregate CPU including R and children.
A <=1200 CPU seconds, B <=8 CPU hours, C <=60 CPU hours. Hard wall
limits respectively 1, 16 and 120 hours, peak aggregate RSS <=2 GiB,
900 s wall per B/C dataset. Record cold and incremental CPU, elapsed
and peak RSS by stage, fit, integration, solve and comparator. No paid
resources. Before C multiply each B cell mean CPU and wall by planned
C counts and sum, including available comparators. Require both totals
times 1.25 within C caps or stop at B. This is a cost screen, no
promise of completion. No dropping expensive comparators after seeing B.

Run by increasing replicate, model, n, law, skipping only unplanned
indices. Append and fsync immutable reservation before generation and
each outcome before advancing. Bind code, design, seeds, hashes, data,
timings, candidate and refusal records. No retries or replacements.
Infrastructure loss, timeout, memory or budget breach stops the stage.
Retain partial records and missing counts, no fixed-N conclusion.
No new fit, draw, experiment or activation is authorized by this file.
