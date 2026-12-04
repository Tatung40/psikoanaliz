# Global scientific closure — Batch 3

Baseline main:3919426e4c0e0089ee0e6213e734597225be9847. Policy D applies. No previous RSM, binary, calibration or Monte Carlo evidence was repeated.

## One bounded EFA WLE attempt
Protocol d19af545657f0b713dc27d12dc50df9a523f2c80 was committed before execution.
Pinned R mirt1.48 source proves that the supplied triangular free-slope mask can mark a model exploratory in R/utils.R, and fscores.internal applies summary/rotateLambdas even for rotate="none".
The reference marks all coefficients nonestimated before fixed-estimate TOL=NaN evaluation, preserving archived slopes, cumulative category intercepts and covariance. It asserts nonexploratory state and matched grid probabilities/full item information before any WLE scoring. No M-step or item calibration is requested.
Actual run47286779374/source4253606ecd111932c8192515a7c4ba80aeba8d9b performed the single authorized EFA attempt. The summary failed on a nonnumeric "NA" R convergence code. This does not satisfy the original all-row {1,2}/KKT gates. The wrapper did not retain detailed aggregate metrics after the exception; no theta/uncertainty difference is claimed. The NA parser failure is confirmed; actual optimizer termination counts for this new run remain UNKNOWN because no raw artifact was retained. This is incomplete validation, not demonstrated numerical nonconvergence or mathematical impossibility. See EFA_RAW_ARTIFACT_AUDIT.json; offline parsing of the original Batch2 raw reference confirms18code1/12code2/onecode3/onemissing and remains a separate failed record. No R rerun. No retry and no person-level publication. See EFA_WLE_EVIDENCE.json.
M255 was NOT rerun; its three R nlm code3 refusals and all original evidence remain unchanged. All MIRT WLE outputs remain WITHHELD.

## Newly eligible numerical output
SEE_PROTOCOL.json commit c2ec023fb142d6a26e3e47b99f90d507e6a9ef3e prospectively fixed absolute SEE/point tolerance1e-9.
Actual independent R equate2.0.9::equate(type="linear",boot=FALSE)$concordance$se, run47287247255/sourcee397f12ca129777d1b537df28aacab877cd52567:
- ctt_eg: SEE maxdifference6.106226635438361e-16; point4.618527782440651e-14, N1000/1000, X0..20/Y0..25.
- ctt_eg_unequal: SEE4.440892098500626e-16; point5.3290705182007514e-14, N1000/700, X/Y0..20.
Every21 X scores and exact frequency counts were checked. Numerical batch .353s. No item calibration/bootstrap/Monte Carlo.
The separate core/equating_uncertainty.py uses the actual Braun/Holland analytic formula and equate sample-variance/skew/kurtosis conventions, without altering point equating. It refuses invalid counts, degenerate or invalid numerical variances; no clipping. Only independent, raw-count EG linear analysis gets SEE. Paired SG, CB, NEAT, kernel and IRT link uncertainties are not substituted. Actual equate2.0.9 sglse returns NULL.
UI/shared result table, ±1SEE graph, DOCX, CSV/XLSX and ZIP/replay use the same numerical column. Analytic SEE is not CI coverage; all confidence intervals remain withheld. Default estimators, no-refit caches, first-click producer chains and scientific gates are preserved.

## Explicit output census and inference triage
The same699 nonoverlapping module×model×estimator×data-condition×output cells are retained; Batch2 is immutable.
INFERENTIAL_TRIAGE.json individually maps all101 IV cells:87 require substantial independent sampling evidence,2 require bounded facet-model/null-reference evidence first,12 need a missing-data uncertainty runtime beyond single imputation. No existing certificate legitimately transfers to these different profiles/estimands. All101 retain their inferential status.
NUMERICAL_TRIAGE.json individually maps all139 original numeric gaps into11 common mechanisms. Only EG-linear SEE closes one cell; frozen joint-free information/covariance prerequisites, linked-anchor propagation, facet reference failures and nominal-safe fit requirements remain explicit. Missing-data calibration and scoring equivalence are not conflated.
INVENTORY.json/CSV must be generated from actual integrated source/evidence. This remains a declared frontier, not an exhaustive platform census. Global avoidable withholding UNKNOWN; zero within this declared inventory is not global closure.

## Minimum remaining protocols / costs
Reuse validation/global_output_batch2/REMAINING_PROTOCOLS.md and group-specific Batch3 triage.
At Bernoulli probability .95 or .05, MCSE .004 requires at least2969 independent calibration datasets; worst-case probability .5 requires15625. These are planning lower bounds only, not newly accepted gates or executed campaigns. Simultaneous itemwise bounds and existing original refusal/bias/convergence/coverage/size/power gates still apply; intervals within a dataset are not independent replicates.
No runtime is invented for absent stationary joint covariance/reference objects or failed TAM centers. Benchmark only after a justified center/design correction; do not repeat known failed experiments. MIRT WLE recovery is not reopened by this report.

References: actual pinned mirt1.48 source https://github.com/philchalmers/mirt/blob/v1.48/R/fscores.internal.R and R/utils.R; actual equate2.0.9 source https://github.com/cran/equate/blob/6f5dc04273ebc17de40f2153da377d672928f8fd/R/linear.R and package documentation. No invented custom R objective.

Production tests, exact-head mandatory CI and merge status must be verified from actual runs, not inferred from numerical PASS.
Scientific item calibrations0; MonteCarlo0. Software equating acceptance/replay performs deterministic score transformations only. Active/passive time not interchangeable.
GLOBAL SCIENTIFIC CLOSURE: NO.

## Four newly executed fixed-center item covariance references
Prospective protocol a8c7e0d721906f41341f5117666a0fbe14acb2d2; actual run47291296468/source6b72a601e5d499b523fbfa2d6d75c66ac9d77309. All four pass in25.10s; item calibrations0/MonteCarlo0.
R mirt1.48 actual Richardson observed-information evaluation, correct original free masks and fixed mean0/variance1, no M-step. Native mirt1.2.0 estimate_covariance(oakes) uses the full joint free-item Louis information; the fixed-density condition is appropriate for THESE models, unlike free-sigma RSM. Independent analytic/full numerical delta-Jacobian checks pass; true information centers exactly preserved; no generalized inverse or bound substitutions.
| Model | same-grid SE maxΔ | standardized full covariance maxΔ | production GH61 SE maxΔ |
|---|---:|---:|---:|
| GRM | 1.29542e-8 | 4.07764e-8 | 3.29162e-8 |
| PCM | 2.08684e-9 | 1.70428e-8 | 1.14115e-8 |
| GPCM | 1.59544e-8 | 1.05180e-7 | 9.95066e-6 |
| NRM | 4.38394e-8 | 2.37812e-7 | 5.77180e-8 |
Stationarity per person<=7.19e-9; response probability<=6.67e-16. No confidence-interval claim follows from these comparisons.

## Strictly limited production availability
core/polytomous_observed_uncertainty.py only reads the EXISTING library covariance/SE, never calibrates or substitutes an estimator. At N300/J8/C4/ML/GH61/max5000/tol1e-8/oakes, regular converged one-factor complete-data fits may expose numerical observed-information SE and the full covariance, labelled LIMITED EVIDENCE. These are not broader numerical/inferential certificates; direct independent references remain only the frozen centers. Requires finite joint PD covariance, condition<=1e8, correct fixed/reference parameters and exact agreement of covariance diagonals with library SEs. Other settings/conditions remain withheld. NRM orientation is propagated through the FULL covariance.
P4-C1 ci_status and _confirmed logic remain byte-identical: seven existing inferential certificates, every original threshold, and every outside-scope CI refusal are preserved. Numerical SE is separated from the old coverage gate only within the explicitly limited profile. No new CI or p is produced.
One shared table/actual full-matrix table feeds UI, academic Word capture, CSV/XLSX/ZIP and faithful replay. New kernels are postprocessing, never new fit records; immutable numerical evidence travels in runtime ZIP. Cache fingerprint includes new proof and source, preserving evidence withdrawal/invalidation without item recalibration.

## Actual software acceptance / generated inventory
Run47289331523 passed2tests/7.05s: actual first-click EG-linear Word/CSV/XLSX/ZIP, same cached DOCX on rerun, actual producer-chain numerical replay.
Run47294087615 passed11tests/10.89s: all four frozen-reference matrices feed SE/full covariance without CI, real GRM first-click Word/downloads, genuine producer chain and fresh-process SE/covariance equality, unchanged P4-C1 gate tests, offline NA parsing. One actual GRM fit on first click, zero fits on rerun; one additional deliberate offline replay fit. These TWO software acceptance calibrations are not a new scientific calibration campaign. Independent R/numerical item calibrations0/MonteCarlo0.
Actual generator at sourcefca298719e8da40e94b15acb5917860a7d31a217:699unique cells, BEFORE308validated/41limited/139numerical/101inferential/75runtime/13undefined/22NA; AFTER309validated/52limited/127numerical/101inferential/75runtime/13undefined/22NA. No broad or inferential promotion:11cells become limited-availability, not universally certified. Zero avoidable withholding within declared inventory; platform-global UNKNOWN.
All raw scientific covariance matrices are item-parameter matrices at the public synthetic references; no person-level rows were published. EFA raw artifacts were not retained, so no new termination distribution or maximum difference is invented. Offline parser repair does not execute a new R experiment.
