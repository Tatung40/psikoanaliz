# Global scientific closure — Batch 3

Baseline main:3919426e4c0e0089ee0e6213e734597225be9847. Policy D applies. No previous RSM, binary, calibration or Monte Carlo evidence was repeated.

## One bounded EFA WLE attempt
Protocol d19af545657f0b713dc27d12dc50df9a523f2c80 was committed before execution.
Pinned R mirt1.48 source proves that the supplied triangular free-slope mask can mark a model exploratory in R/utils.R, and fscores.internal applies summary/rotateLambdas even for rotate="none".
The reference marks all coefficients nonestimated before fixed-estimate TOL=NaN evaluation, preserving archived slopes, cumulative category intercepts and covariance. It asserts nonexploratory state and matched grid probabilities/full item information before any WLE scoring. No M-step or item calibration is requested.
Actual run47286779374/source4253606ecd111932c8192515a7c4ba80aeba8d9b performed the single authorized EFA attempt. The summary failed on a nonnumeric "NA" R convergence code. This does not satisfy the original all-row {1,2}/KKT gates. The wrapper did not retain detailed aggregate metrics after the exception; no theta/uncertainty difference is claimed. This is incomplete/failed validation, not mathematical impossibility. No retry and no person-level publication. See EFA_WLE_EVIDENCE.json.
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
