# Independent audit of PR #305 at 945fc2a

## Current numerical reconciliation: V4 / V5 / V6

3PL is **NUMERICALLY RECOVERED, 32/32 / INFERENCE WITHHELD**: immutable
31 passing V3 rows plus the independently cold-started V4 row 56; maximum
|Delta logLik| 2.6260404411e-6, |Delta LR| 5.1234164857e-6.
4PL is **NUMERICALLY RECOVERED, 32/32 / INFERENCE WITHHELD**: immutable
28 passing V3 rows plus V5's frozen Python references and the four V6 recoveries;
maximum |Delta logLik| 7.1384874900e-6, |Delta LR| 1.1149460988e-5. The R candidates
are R EM plus independent-evaluator active-set polish of the R native objective.
RSM remains **NUMERICALLY RECOVERED / INFERENCE WITHHELD**. NRM remains
**numerical FAIL/WITHHELD** under common GH201 KKT (1.2977003349e-5 > 1e-5).
All joint p/Holm/automatic decisions remain **WITHHELD**. Both 3PL and 4PL have
24/24 boundary-active contrasts; numerical recovery is fixture-specific.

The V5 mapping discrepancy is **OUR_BUG** in validation-only evaluate mode,
not an mirt defect: free_means changed supplied means before TOL=NaN evaluation.
The V6 correction fixes group parameters and checks constructed values; it is not
a production R path. Protocols, estimands, thresholds, historical failures, prior
evidence hashes, licences and all 699 statuses remain unchanged.

The broad pilot was stopped for cost/scope: **INCOMPLETE_EXPLORATORY /
INFERENCE_WITHHELD / OPERATOR_SCOPE_REDUCTION**. Its local output and stop
report remain untouched; no resume, replacement, new fit or simulation is part
of this integration. Historical sections below describe the earlier evidence.
See `RECOVERY_INTEGRATION_MANIFEST.json` and the immutable V4/V6 reconciliation
reports under `validation/evidence/`.


## Phase A verification at 6c91e3c

Confirmed in source: joint numerical-PASS models exposed uncertified chi-square
p/Holm; the helper shrank Holm m after missing values; item-only bound detection
omitted latent state. Public joint p/Holm are now unconditionally withheld pending
model x family x design certification, including when the legacy override is used.
Planned Holm is separate from the historical default-NA-omitting helper.

Source correction to broad audit claims: mirt 1.2.0 MultigroupLatentDensity.update
uses posterior moments with REGULARIZATION_EPSILON=1e-6; the default joint route
does not use the ordered-mean optimizer's log-covariance box. Dedicated RSM really
does use an exp([-7,7]) sd box and checks its full parameter vector. Native latent
floor/nonfinite diagnostics are added without changing either estimator.

Complete-data-only refusal and reference N(0,1) were already present and are
preserved. Fixed-slope reference variance is not an arbitrary label convention.
RSM configural group-specific steps alone do not prove an upstream defect; an
intended cross-group equality contract must be established independently. No new
R defect is asserted. The prospective pilot is not inferential certification;
no stochastic execution precedes a committed protocol and generator manifest.

## Historical V3 reconciliation (base 590e856)

Historical sections below remain unchanged. RSM's corrected dedicated global-step
block is NUMERICALLY RECOVERED / INFERENCE WITHHELD (12/12). 3PL remains 31/32
and 4PL 28/32, both model-wide WITHHELD.

NRM's archived summary accepted rows using native KKT; common GH201 KKT was
reported but omitted from row acceptance. Rows 185 and 192 fail the unchanged
1e-5/person common gate (maximum 1.297700334908737e-5). Production equivalence
therefore returns FAIL/WITHHELD. Native KKT, likelihood/LR agreement and the two
boundary-active contrasts remain valid archived observations. The raw V3 files
are preserved byte-for-byte; the additive NRM_KKT_RECONCILIATION.json records the
correction. No fit or adaptive retry was run and no threshold was changed.

This audit preserves architecture, public APIs, licences, provenance, historical failures,
mandatory disclosures and the original 699 statuses. Recovery code is validation-only;
it does not silently replace the public Python mirt estimator. No inference is certified.

## Implementation and mathematics

The explicit-anchor add design, H0/H1 family definitions, caching, common asymptotes,
omnibus degrees of freedom and nominal baseline-category coding are valid. With G groups,
df=(G-1) times the number of newly shared item parameters. Uniform tests require equal
slopes; the nonuniform family leaves intercepts free. NRM correctly has no ordinal split.
All decisions remain WITHHELD. No LR clipping or tolerance relaxation was introduced.

Corrected demonstrated defects:

1. Duplicate family requests could produce duplicate tests and change Holm's family.
   They are now rejected. The original Holm algorithm, including its NA handling,
   is preserved: direct R 4.6.1 execution confirms default `p.adjust` omits NAs from n.
   The preliminary audit suspicion was disproved by R; no adjustment policy is changed.
2. Pairwise reference invariance was asserted too broadly. Fixing a reference variance,
   fixed item slopes and finite boxes can change the estimand. Each pair's first group
   now explicitly defines its N(0,1) metric.
3. The UI silently reintroduced an unchecked reference group. It now rejects this
   selection; fingerprints retain typed levels and the actual selection.
4. Joint CSV omitted metadata and mandatory limitations. CSV, XLSX, Markdown and ZIP now
   carry provenance, scope, withholding and limitations; spreadsheet formula handling
   uses the existing CSV safeguard and disables formula interpretation in XLSX.
5. Model-name PASS labels overstated the archived fixture evidence, and the inherited
   two-group limitation text contradicted the new numerical p/Holm outputs. Current-fit
   R validation is now explicitly unverified in tables, metadata, UI and exports.
6. NRM raw scores were mistaken for failed stationarity at an active bound. Both failed
   rows already meet physical projected KKT. R's higher solutions lie outside Python's
   intercept box. Analytic roots are archived and rejected for infeasibility.
7. The 4PL comparison used unmatched bounds: Python a in [.1,5], b in [-6,6], c in [0,.5],
   u in [.5,1]; archived R a reaches 20.52. Numerical likelihood discrepancies are real,
   but do not establish disagreement between identical constrained estimands.
8. Independent probability evaluation silently clipped invalid asymptotes or reversed
   GRM thresholds. Invalid inputs now fail; binary tails use stable log mixtures.
9. CI omitted relevant report/locale/source-integrity paths and refitted all passing
   models on each change. PR CI now verifies pinned historical bytes and mathematical
   regressions; the full cold-start gate remains an explicit opt-in, preserving failures.
10. Exact additive source reversals and amendment blob identities are refreshed. Tests
    require the original two-group bytes and reject an unregistered edit; no blanket
    source hash exemption is added.
11. The published five-model likelihood bound was rounded down to 1e-6, although the
    archived GRM maximum is 1.3914e-6. The displayed bound is corrected to 1.4e-6;
    the protocol limit remains .001.

## Independent R audit

The recovered artifact asserts R 4.6.1 / mirt 1.48. Earlier 1.49 evidence remains historical;
it is not relabelled 1.48. Rasch/PCM reference variance correction and fully shared item
declarations are valid. The slope/intercept and nominal a1*ak coefficient mappings are
consistent with the archived independent likelihood checks. No R coefficients are used
to manufacture independent cold-start evidence. New cross-starts are labelled as such.

Legacy common GH201 discrepancies (absolute maxima, unchanged limits .001 for loglik/LR):

| Model | loglik | LR | Interpretation |
|---|---:|---:|---|
| 3PL | .0041839022 | .0063652044 | Python higher in 17 cold-start fits |
| 4PL | .0618578918 | .1191827047 | R higher in 6, Python in 15; unmatched bounds |
| NRM | .0794273226 | .1588547742 | Two R solutions outside Python intercept bounds |

The five passing model fixtures are reused unchanged. Neither the older protocol nor
these scoped checks establishes stationarity/curvature for every new user dataset.

## Preregistered recovery results

Exact R 4.6.1 / mirt 1.48 was installed from the CRAN source archive; nloptr 2.2.1
enforced the reconciled constraints, including d-6a<=0 and -d-6a<=0. Native R mapping
errors are below 5e-11. These are explicitly cross-start results, not independent
cold-start evidence. Full raw outputs are in the adjacent evidence directory.

| Selected fit | Common GH201 absolute likelihood discrepancy | Result |
|---|---:|---|
| 3PL row 47 | 1.4643e-9 (formerly .0041839) | Selected fit checks pass; native R converged in 56 cycles |
| 4PL row 107 | 1.7828e-6 (formerly .0618579) | Likelihood agrees; stationarity differs by quadrature; native R converged in 46 cycles |
| NRM rows 193/194 | Roots within 2.5e-7 of archived R | Rejected: intercepts -6.76235 / -6.72889 are outside [-6,6] |

Both 3PL completions have projected scores below 1.3e-6 per person, positive inactive
information, condition around 6530, and stable curvature. The targeted R cross-start
also passes both quadrature diagnostics. This recovers one selected fit; the remaining
historical failures do not disappear, and the full model LR/p/Holm gate is not released.

All four deterministic 4PL starts reach GH61 likelihoods within 2e-8. Conditions are
around 35475 and curvature is stable. Python's GH61 solution has a GH201 projected
score 1.1083e-5 per person, exceeding the unchanged 1e-5 requirement. Conversely, R's
solution passes GH201 but its GH61 score is 1.1132e-5. The quadrature-dependent optimum
is a remaining limitation, not a reason to relax the requirement or claim recovery.

NRM's original constrained fits meet boundary KKT (GH61 scores below 4e-7 per person),
with positive inactive information. The analytic unconstrained roots demonstrate the
constraint mismatch and are not admissible replacements. RSM remains withheld for the
global-step/identification reason above. No production estimator was replaced.

The amended stable evaluator reproduces all 196 archived fits in both engines' own
quadratures within 5e-11; no fitting was involved. Baseline bytes and all historical
failures are unchanged. The original Holm policy is retained after direct R verification.

## Analytic likelihood and diagnostics

For fixed GH61 nodes theta, normalized masses are softmax(log(w_GH)+log(phi_mu,sd/phi_0,1)).
For h_mu=(theta-mu)/sd^2 and h_sd=(theta-mu)^2/sd^3-1/sd,
d log mass/d parameter = h - E_prior[h]. The marginal score sums posterior-weighted
centered derivatives over observed response patterns, including their frequencies.
Moving GH201 nodes instead use the response derivative times 1 or the standardized node.
These are different derivative formulas; both are independently finite-difference checked.

Binary scores use physical a,b,c,u; shared scores sum across groups. At a lower bound,
a negative maximizing score satisfies KKT; at an upper bound, a positive score does.
Logit gradients cannot establish physical boundary stationarity. Curvature is checked
on inactive coordinates at two finite-difference steps, with condition and stability
reported. Bound-active fits do not acquire ordinary chi-square/SE inference from this.

## RSM feasibility

An identified RSM needs unit slopes, item locations plus one common step vector, with
one step fixed (the native RatingScaleModel fixes its first step to zero). Shifting all
locations by delta and steps by -delta otherwise leaves probabilities unchanged.
An appropriate future joint model would share common steps across items and groups,
share anchor locations, free selected nonanchor locations, fix the reference N(0,1),
and estimate the other group distributions. A location DIF contrast has df=G-1.

The public top-level multigroup factory excludes RSM. The lower-level container alone
does not supply a safe implementation: partial-intercept invariance assumes item-major
parameters, while RSM thresholds are a single global vector; the M-step iterates over
item slots. A simple alias or independent PCM fits would lose the common-step model or
its identification. A dedicated global-step block and independently validated parameter
count/constraints are required. RSM remains withheld; no misleading substitute is added.
