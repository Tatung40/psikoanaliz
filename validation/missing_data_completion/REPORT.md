# Missing-data completion: Phase A + Phase B
Baseline clean UI: `66762b2a669448e9967ffb964e3f622155a17b96` (PR220/221 verified merged). Policy D and all existing certificate/source locks retained.

## Delivered scope
| Method/output | Evidence | Release limitation |
|---|---|---|
| keep/listwise/zero/mode/median/KNN | 16 independent base-R deterministic cases, including two expected refusals; exact values/masks/categories/row identities | KNN reference k=1, unique donor or documented no-overlap mean fallback; no general-k inference |
| Nominal/ordinal/mixed data | raw-NA counts, label-preserving mode, explicit schema and deterministic guards | no numeric distances/rounding for nominal/ordinal declarations |
| Deterministic regression | two continuous targets, N12, statsmodels QR vs independent R lm; coefficient maxdiff4.44e-15 | single conditional-mean imputation, no chaining/residual draws/SE/CI/p |
| Normal EM | deterministic N96/p3 (95 observed rows), independent observed-normal ML BFGS vs Python EM, both converged | explicit continuous/normal-model declaration; blank rows retained NA; no coverage/Type-I claim |
| Little MCAR | same admissible normal ML fit; statistic/df/p vs independent R | asymptotic normal-model diagnostic; nonsignificance is not MCAR proof |

EM maximum differences: mean1.144745e-9, covariance2.560281e-8, observed logLik1.705303e-13. Little statistic difference1.439188e-8, df9 exact, p difference5.624795e-10. Conditional-imputation maxdiff3.435981e-8; observed numeric cells, masks and IDs exact. All prospectively registered gates passed without relaxation. The fixture is deterministic, not evidence of population coverage or Type-I error.

## Actual independent execution
Canonical [run46279581527](https://github.com/Tatung40/psikoanaliz/actions/runs/46279581527), actual checkout `18902879cde11642ace4950d424001db4b9cc9b1`, branch head `cb43f745b56dddc0a4f3cc6a0db5fe262ccca083`.
Python3.11.18, numpy2.4.6, pandas3.1.1, sklearn1.9.1, scipy1.17.1, statsmodels0.15.0; native R4.6.1/base stats. One canonical independent normal ML fit and two OLS fits; no IRT calibration or Monte Carlo. Prior failed run is preserved separately, not relabeled PASS. EVIDENCE.json stores actual CSV inputs/outputs, hashes, settings, versions and logs. Later CI verifies frozen sources and replays Python only; it does not refit R or regenerate missing evidence.

## Minimal repair ledger
1. Nominal A/B/C/D was incorrectly coerced to NA before counting. Count the original mask, preserve labels and observed cells; refuse metric methods under categorical declarations.
2. Constant-covariance test used the binary value1 and hit a different valid refusal gate. Constant fixture2.5 now tests the intended singularity path; assertions/gates retained. First128-case suite:127pass/1failure; no R executed.
3. Actual first R comparison passed all statistical numerical gates but reference CSV import stripped 001 into1. Explicit character ID import fixes reference metadata, not production estimates; original failed JSON retained in attempts/46279282412_FAILED.json.
4. Current prospective comparison passed all16 cases plus EM/Little/regression. No thresholds, registered legacy tolerances or historical certificates changed.

## UI, documentation and export contract
Existing clean presentation/navigation unchanged; app.py edits only guide prose (AST checked). Existing single-imputation path remains default. New analyses use meaningful settings, collapsed result panels, source/data/settings fingerprints, no-refit cache and fail-closed p/data gates. Generic academic Word/Python capture is reused. Real AppTests verified CSV/XLSX/ZIP parity, ID/observed-cell preservation, stale download suppression for same-shape edits/settings, Word warning retention and unchanged DOCX identity. No separate DOCX generator.
METHODS.md is separate technical methodology; the updated central guide explains practical use. No UI engine/solver/tolerance controls added.

## Tests and CI
Canonical focused suite128 passed; retained missing-data/IRT numerical gates72 passed; existing UI contracts12 passed; generator integrity14 passed. Separate general CI is tracked on the exact final PR head; counts are not additive across repeated suites. Final archive tests prove no R/subprocess execution and detect modified raw bytes. Required final-head CI must be green before merge; postmerge main CI must also complete. No full local run (execution environment unavailable).

## Remaining limitations
Normality/ignorability/linearity are assumptions, not observable guarantees. Single imputation understates uncertainty; no pooled/inferential validity is asserted. Gaussian EM/Little require admissible full covariance and stationarity; missing/unidentified variables, singularity, nonconvergence and unsupported declarations refuse. Completely blank rows remain unfilled. MICE, PMM, missForest, multilevel imputation, Rubin pooling and generic analysis-level FIML remain out of scope.

## Final integration inventory correction
The final-head standard shard detected exactly one stale generated inventory entry for the new missing_completion_view screen (544 other tests passed). Add only its five source-verified core imports; preserve every clean-UI record. Run the unchanged exact inventory regression before missing-data tests. This metadata correction changes no engine, numerical threshold or frozen reference source; actual R evidence is reused without refitting.
