# Joint multigroup LR DIF (G ≥ 3): numerical validation, not certified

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


## Inferential framework (prospective pilot)

Joint public p, Holm and automatic decisions are WITHHELD for every model until
model x family x design certification exists. Numerical R equivalence does not
provide that certification. The legacy validation override cannot release them.
LR, df, convergence and numerical diagnostics remain descriptive.

Joint planned Holm uses the prespecified family size (two studied items: m=2
omnibus and m=6 pairwise per family), including failed, bound-active and unavailable
members. The old default-NA-omitting helper remains only for historical compatibility.
Native mirt 1.2.0 latent updates use moments plus a covariance ridge, not RSM's sd
box. Item bounds, latent covariance-floor activity/nonfinite state, and RSM's full
physical box must be considered. Missing information is not evidence of regularity.

Complete-data refusal and reference N(0,1) remain unchanged. Fixed-slope reference
variance is a substantive constraint; only equal-variance truth permits reference
label-invariance tests. Pairwise fits are separate estimands.

INFERENCE_PILOT_PROTOCOL.json preregisters a 100-replication, independent-three-group
pilot for 1PL/Rasch, 2PL, GRM, PCM, GPCM and dedicated RSM only. It does not certify
inference. No stochastic draw may occur until its commit and the required generator
manifest/source checks. Historical p/Holm comparison records below are not public
inferential output and are retained unchanged.

`core.python_mirt_dif.analyze_joint` reuses the public Python mirt multigroup estimator, `check_fit` and `gate` from the two-group route.

## Model and identification

- The reference group is N(0,1). Every other group's latent mean and variance are free.
- Anchors are fully equal across all groups.
- For 3PL/4PL, guessing and upper asymptotes are equal in all groups and are never tested.

## Families

| Family | H1 | H0 for the studied item | df |
|---|---|---|---|
| Omnibus | slopes and intercepts free on all nonanchors | the item equal in all groups | (G−1)·(number of item slope + intercept parameters) |
| Uniform | intercepts free on nonanchors, all slopes equal | the item's intercepts equal | (G−1)·(number of intercept parameters) |
| Nonuniform | slopes and intercepts free | the item's slope equal; its intercepts stay free | (G−1)·(number of slope parameters) |

## Applicability by model

- 2PL/3PL/4PL/GRM/GPCM: all three families.
- 1PL/Rasch/PCM: Uniform only (a = 1).
- NRM: Omnibus only, because a uniform/nonuniform split has no meaning for nominal categories.
- RSM: Location DIF through the dedicated global shared-step block; numerically recovered on V3 fixtures, inference withheld. The public library factory still excludes RSM.

## Contrasts and Holm

- **Omnibus:** one joint G-group LR per studied item.
- **Pairwise:** a two-group subset fit with the same anchors and specification. The pair's first group in reference order is N(0,1). This defines a pair-specific metric: fixed slopes and parameter bounds prevent a general claim of invariance to changing the reference.
- **Holm:** applied within each model × contrast × family. For omnibus tests the family is the studied items; for pairwise tests it is studied items × pairs.

## What is withheld

p and Holm values are numerical outputs only. Decisions stay WITHHELD because there is no size, power or anchor-robustness calibration and no validated multigroup Hessian.

## Independent reference

`PROTOCOL.json` fixes the fixtures, solver settings and absolute limits before any R execution. CI runs `design.py` (Python), then `reference.R` (R 4.6.1, mirt 1.48 `multipleGroup`, constraints rebuilt independently from the archived free-parameter lists), then `check.py`.

Limits are never relaxed after execution; discrepancies are diagnosed and reported.

## Results: independent R gate

CI run 50303407000 compared the same estimands under unchanged limits (R 4.6.1). Correction: `any::mirt@1.48` is a minimum-version request in pak, so that run actually installed **mirt 1.49**. Its results stand as archived 1.49 evidence; protocol v2 pins `cran::mirt@1.48` exactly and asserts it.

| Model | Result |
|---|---|
| 2PL, GRM, GPCM, PCM | **PASS**: every converged/df/parameter/loglik/LR/latent/p/Holm check (max \|Δloglik\| ≤ 6.1e-4) |
| 1PL | **FAIL** (LR only): max \|Δloglik\| 9.0e-4, within limit, but LR exceeds the 1e-3 limit. Cause: integration scheme (Gauss–Hermite with reweighting vs equispaced nodes) |
| 3PL | **FAIL**: Python reached a higher likelihood than R in 18 fits (up to 3.2e-3). R's EM stopped up to 944 cycles earlier near the guessing boundary |
| 4PL | **FAIL**: different optima. R higher in 6 fits, Python higher in 20 fits, up to 0.061 |
| NRM | **FAIL**: R reached a higher likelihood in 2 fits (up to 0.079), so the Python NRM optimum is not reliable |

- **Rasch/PCM correction made before this run.** The R reference first estimated the Rasch reference variance. Python fixes it at 1, so the R reference was changed to fix it at 1 too, giving an identical estimand. The thresholds were not changed.
- **Holm algorithm:** matches R `p.adjust` to 5.0e-16.
- **Failing models (1PL/Rasch, 3PL, 4PL, NRM):** p and Holm values are withheld (`JOINT_R_EQUIVALENCE`). Fits and descriptive LR are kept.
- **No model is inferentially certified.**

## Protocol v2: exact mirt 1.48 (CI run 50332391353)

The limits are unchanged from v1.

- **Mapping check:** the independent evaluator reproduced every reported log-likelihood of both engines under each engine's own quadrature (to display precision).

**v1 checks on each engine's reported values:**
- 1PL, 2PL, GRM, PCM and GPCM pass every check.
- On 1.49 the 1PL failure was an LR difference only. On the exact 1.48 pin, 1PL passes: max |Δloglik| 2.9e-4.

**v2 checks under exact common likelihood** (GH-201 in each group's metric):

| Model | Result |
|---|---|
| 1PL, 2PL, GRM, PCM, GPCM | **PASS**: \|Δℓ\| ≤ 1.4e-6, \|ΔLR\| ≤ 2e-6 |
| 3PL | **FAIL**. Python's exact likelihood is higher in 17 fits (up to 4.2e-3; LR 6.4e-3). R's EM stops below the optimum, so this is not equivalence; R is not warm-started, by protocol |
| 4PL | **FAIL**. Different optima in both directions: R higher in 6 fits, Python higher in 15 (up to 0.062; LR 0.119). The likelihood is weakly identified with c/u near their bounds |
| NRM | **FAIL**. R's common GH201 likelihood is higher in 2 fits (0.079). The original non-stationarity diagnosis based on a raw score of 0.23 was incorrect: these are bound-active solutions. See the independent audit below. |

**Released:** 1PL/Rasch, 2PL, GRM, PCM and GPCM.

**Withheld:** p and Holm values for 3PL, 4PL and NRM. Fits and descriptive LR are kept.

## Independent takeover audit (baseline 945fc2a)

See `AUDIT.md`, `RECOVERY_PROTOCOL.json` (committed before recovery), and
`R_CROSS_START_PROTOCOL.json`. Artifact 17245735429 was produced at
**f635e9a38ab774d88730ce2a357eb962de3e1de5**, run 50332391353. Its original bytes,
including all failures, are retained in `validation/evidence/python_mirt_dif_joint_305/baseline`.

The archived PASS labels describe the registered fixtures, not arbitrary new inputs.
No current-fit R equivalence, global optimum, inferential calibration, or SE validation
follows from a model name. GH201 is a common numerical quadrature, not an exact integral.

Corrections to the original diagnoses:

- **NRM rows 193/194:** Python intercepts stop at -6; R estimates approximately
  -6.763/-6.730. Physical projected KKT scores in Python are already below 4e-7
  per person. The analytic score roots reproduce R's higher likelihood but violate
  the Python box. They are rejected as production recoveries; the limits are unchanged.
- **4PL:** Python uses a<=5, while archived R estimates reach 20.52. The earlier
  attribution solely to different optima or weak identification was incomplete.
  These legacy fits do not have identical optimization domains.
- **Holm:** the original NA handling is preserved. Direct R 4.6.1 execution confirms
  `p.adjust(c(.01,.04,.03,NA,.005), 'holm')` returns `.03,.06,.06,NA,.02`.
  Counting unavailable tests would require an explicit larger `n` in R and would change
  the adjustment policy. Duplicate family requests are now rejected.

Automatic PR CI audits pinned evidence and derivatives without refitting passing models.
The historical full cold-start gate remains available only by explicit workflow dispatch;
its known failures are preserved. No full rerun or workflow dispatch was requested here.

## Reproduce only the registered recovery (optional; do not rerun to audit stored evidence)

The durable evidence has `baseline/`, `recovery/`, source hashes and test records.
`audit_archive` verifies the baseline without fitting. To reproduce the bounded experiments
in a fresh output directory, with exact R 4.6.1 / mirt 1.48 and nloptr available:

```sh
python -m validation.python_mirt_dif_joint.audit_archive validation/evidence/python_mirt_dif_joint_305/baseline
python -m validation.python_mirt_dif_joint.recovery validation/evidence/python_mirt_dif_joint_305/baseline work/new_recovery
Rscript validation/python_mirt_dif_joint/cross_start.R validation/evidence/python_mirt_dif_joint_305/baseline work/new_recovery
python -m validation.python_mirt_dif_joint.summarize_recovery validation/evidence/python_mirt_dif_joint_305/baseline work/new_recovery
```

The recovery does not modify the baseline or the production estimator. The source-archive
hash records the installed R mirt source; the archive itself is not vendored. Source hashes
identify the final replay implementation; the two preregistration commits precede execution.

## Protocol v3: exact archive environment

- **Environment:** Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, Python mirt 1.2.0, R 4.6.1, R mirt 1.48.
- **R starts:** independent R default starts under the exact Python physical box. No Python start values were used.
- **Rows:** every archived row is reported.
- **Limits:** unchanged.

| Model | Result | Rows | max ΔlogLik | max ΔLR | max R KKT /person | min λ (R) | max cond (R) | R CPU s |
|---|---|---|---|---|---|---|---|---|
| NRM | WITHHELD/FAIL under fixed common-KKT gate; inference withheld | 10/12 common KKT; archived native gate 12/12 | 5.7e-7 | 5.6e-7 | native 7.9e-6; common 1.2977e-5 | 0.221 | 887 | 1644 |
| RSM (dedicated block) | NUMERICALLY RECOVERED / INFERENCE WITHHELD | 12/12 | 4.5e-8 | 8.0e-8 | 1.2e-6 | 8.19 | 46.8 | — |
| 3PL | UNRECOVERED | 31/32 | 2.6e-6 | 5.1e-6 | 3.0e-5 (row 56) | 0.019 | 2.3e5 | 894 |
| 4PL | UNRECOVERED | 28/32 | 0.057 | 0.114 | 5.0e-3 | 0.0096 | 1.4e6 | 1391 |

**Blockers for the unrecovered models:**
- **NRM:** archived evaluator row acceptance used native KKT, not common GH201 KKT. Rows 185 and 192 have common R KKT 1.0664116387430663e-5 and 1.297700334908737e-5 per person, above the unchanged 1e-5 gate. Native-KKT results, likelihood/LR agreement and two boundary-active contrasts are preserved. Raw V3 summaries remain historical records, not unconditional PASS authority; see NRM_KKT_RECONCILIATION.json. No new fits were run.
- **3PL row 56:** R's guessing parameter for item 8 stops at 4.4e-6 instead of 0, with score −0.049. It is neither on the bound nor stationary.
- **4PL:** R cold starts are non-stationary in rows 77, 80, 93 and 102, and R's likelihood is lower there. Python is stationary on every row (KKT ≤ 1.2e-6). The Python 201-node CPU ratio was 1.19, but GH201 is not integrated into production because not every gate passed.
- **3PL and 4PL inference:** every 3PL/4PL contrast has an active c or u bound, so their p and Holm values stay withheld.

**RSM identification:** the Jacobian rank equals the free-parameter count (18). Freeing τ₁ adds a column without raising the rank, and the location/step shift changes the likelihood by only 1.8e-15.

**RSM R convention:** mirt 1.48 `rsm` links steps only within the first group. The R reference therefore ties the studied items' steps across groups explicitly. The parameter counts are equal in both engines.

**All models:** any contrast with an active physical bound keeps p/Holm withheld. Nothing is inferentially certified.
