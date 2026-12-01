# MIRT–R Phase 2: 3D synthetic and real-data confirmatory comparisons

## Decision
Scoped numerical implementation evidence only (Policy D); **no inferential certificate**. Five 3D synthetic profiles and four real-data cases pass the unchanged registered gates; Nihai MGPCM passes only after the pre-registered continuation (original FAIL retained); M255 MGPCM FAILS person-scoring gates; 3D MNRM is NOT EXECUTED in R (runtime). MAP, posterior covariance, TIF and AIC/BIC remain MEASURED / NOT CERTIFIED.

## Provenance
- Protocol registered before any result: `PROTOCOL.md` (commit de79469); runner/batch/dimensionality committed before calibration (317a749); amendment 1 registered before its execution (5bd416c).
- Local execution: Python 3.13.18, Python mirt 1.2.0, NumPy 2.5.3; R 4.3.3, official R mirt 1.48, nloptr 2.2.1 (built from the CRAN source mirror), psych 2.6.9, GPArotation. Phase 1 used R 4.6.1 on CI.
- Criteria: `validation/mirt_stage1/criteria.json` (unchanged). Reference: `validation/mirt_cfa_phase1/reference.R` (unchanged, `covariance_mode="full"` for 3D).
- `EVIDENCE.json`: compact hash-checked archive (settings, fitted parameters, metadata, comparisons, logs, synthetic fixtures). Real-data responses/person rows are never stored. Full local archive SHA-256 is recorded in the file.

## A. Synthetic 3D (N=350, between-item, full 3×3 latent correlation, GH15³=3375 nodes)
Fixed-parameter preflights (all 12 cases) passed before any calibration: max |Δ| probability/IIF/EAP/SD ≤ 1.4e-10.

| Model | Conv Py/R | It Py/R | k | Param Δ | Cov Δ | P Δ | IIF Δ | EAP Δ | SD Δ | LL Δ (Py−R) | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Rasch (unit loadings) | ✓/✓ | 64/102 | 18 | 1.1e-6 | 4.8e-5 | 2.6e-7 | 1.0e-7 | 9.0e-5 | 1.4e-5 | -3.5e-7 | PASS |
| M2PL | ✓/✓ | 62/98 | 33 | 6.3e-5 | 5.0e-5 | 1.7e-5 | 3.9e-5 | 1.0e-4 | 1.3e-5 | -3.5e-7 | PASS |
| MGRM | ✓/✓ | 57/79 | 78 | 9.9e-5 | 1.6e-6 | 2.8e-5 | 4.2e-5 | 5.3e-5 | 9.9e-6 | -6.7e-7 | PASS |
| MPCM | ✓/✓ | 51/84 | 63 | 4.3e-5 | 5.6e-7 | 1.3e-5 | 1.6e-5 | 3.1e-5 | 5.9e-6 | -2.8e-7 | PASS |
| MGPCM | ✓/✓ | 47/80 | 78 | 4.0e-5 | 1.7e-6 | 1.6e-5 | 2.7e-5 | 3.1e-5 | 4.9e-6 | -2.4e-7 | PASS |
| MNRM (J=12, C=4) | ✓/— | 1116/— | — | — | — | — | — | — | — | — | NOT EXECUTED (R) |

MNRM: Python converged (1116 EM cycles, tol 1e-9). The registered R reference uses derivative-free BOBYQA (mirt 1.48 has no analytic derivatives for custom nominal score matrices). The R process used one full core for 3 h 28 min (sampled 99% CPU: slow, not stalled); a diagnostic timing on a scratch copy gave 28.7 s per EM cycle, i.e. ~9 h for a comparable cycle count and up to ~24 h for the 3000-cycle cap. The attempt was terminated and recorded (`NRM/fit/execution.json`); no retry, optimizer or estimand change.

## B. Real data (complete cases; no imputation; codes 1–5 → 0–4)
Dimensionality (`dimensionality.json`): polychoric parallel analysis + minres/oblimin EFA.
- **M255** (ITEM13–24, N=1365 of 1428): PA suggests 3 factors; the k=3 EFA reproduces the candidate (13–17 / 18–22 / 23–24; first eigenvalue 6.82). F3 has two indicators → the production identification safeguard (≥3 pure items per axis) refuses it: **3F NOT EXECUTED (safeguard kept)**. Pre-declared confirmatory alternative fitted: 2F, F1 13–17, F2 18–22.
- **Nihai** (19 items, N=248 of 263): no verified published item–factor mapping found. PA suggests 3 factors; the registered rule reduced to k=2 (third factor <3 items). Structure **EXPLORATORY-DERIVED** on the same data: F1 = 9,11,21,24,25,28,29,31,35,38,39,40,41; F2 = 1,3,14,46,47; analitik17 excluded (cross-loading). Engine equivalence only; no confirmatory validity claim.

| Case | Conv Py/R | It Py/R | k | Param Δ | P Δ | IIF Δ | EAP Δ | SD Δ | Same-param EAP Δ | LL Δ | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M255 2F MGRM | ✓/✓ | 127/128 | 51 | 1.9e-4 | 4.7e-5 | 3.6e-4 | 1.5e-4 | 8.8e-5 | 1.9e-11 | -1.9e-6 | PASS |
| M255 2F MPCM | ✓/✓ | 94/95 | 41 | 1.2e-4 | 3.3e-6 | 1.0e-5 | 2.5e-5 | 6.3e-6 | 3.4e-9 | -8.0e-7 | PASS |
| M255 2F MGPCM | ✓/✓ | 168/200 | 51 | 3.3e-4 | 3.3e-5 | 6.4e-4 | **1.7e-3** | **5.2e-3** | **1.7e-3** | -1.4e-6 | FAIL |
| Nihai 2F MGRM | ✓/✓ | 199/255 | 91 | 4.2e-4 | 9.8e-5 | 2.7e-4 | 4.8e-4 | 2.3e-4 | 7.6e-15 | -3.5e-6 | PASS |
| Nihai 2F MPCM | ✓/✓ | 75/111 | 73 | 2.9e-4 | 1.5e-5 | 3.3e-5 | 1.3e-4 | 4.7e-5 | 1.5e-14 | -3.3e-7 | PASS |
| Nihai 2F MGPCM (original) | ✓/✓ | 388/388 | 91 | 7.1e-4 | **2.1e-4** | **1.1e-3** | **1.0e-3** | 5.5e-4 | 1.1e-14 | -2.7e-6 | FAIL (retained) |
| Nihai 2F MGPCM (amendment 1) | ✓/✓ | 310/177 | 91 | 1.5e-5 | 5.7e-6 | 3.4e-5 | 2.8e-5 | 1.5e-5 | 1.1e-14 | 2.7e-9 | PASS after continuation |

Latent correlations agree within 2.6e-5 in every real case (estimated r ≈ .78 M255, ≈ .72 Nihai).

## Root causes and fixes
1. **M255 MGPCM — scoring objective, not calibration.** Parameters, probabilities, IIF, covariance and common LL pass; Python EAP at R's own parameters differs by 1.7e-3. Python mirt 1.2.0 clips response probabilities at `PROB_EPSILON=1e-10` inside log-likelihoods (EM and scoring); R uses the actual probabilities. One aberrant pattern (all highest categories except lowest on ITEM18) has probabilities ≈1e-42 at posterior-relevant nodes, so the floored and exact objectives differ (native vs common LL Δ 9.1e-4 for the same reason). No production fix: changing a library likelihood floor is an estimator change outside this scope. Limitation recorded; no threshold relaxed.
2. **Nihai MGPCM — convergence-tolerance limited.** Same-parameter scoring agrees to 1e-14; the discrepancy arose in calibration on a flat likelihood (N=248, sparse lowest categories). Amendment 1 (registered before execution): each engine continued from its own solution with tol 1e-10 → all gates pass (P 5.7e-6, EAP 2.8e-5, LL 2.7e-9). Hypothesis supported; original FAIL retained.
3. **3D MNRM — runtime.** See A. No production change; Python MNRM 3D remains without an executed R comparison.
4. Execution: a second R process ran the six real-data fits while the main R batch was still in MNRM (`batch_parallel_cases.R`); duplicate refusal kept one attempt per case.

## Outputs and certification status
- PASS / registered numerical outputs (parameters, thresholds, latent covariance, category probabilities, IIF, EAP, posterior SD, common logLik): 3D Rasch/M2PL/MGRM/MPCM/MGPCM synthetic; M255 MGRM/MPCM; Nihai MGRM/MPCM; Nihai MGPCM after continuation.
- PARTIAL: M255 MGPCM (calibration outputs pass; person scoring and native LL fail).
- NOT EXECUTED: 3D MNRM (R runtime); M255 3F candidate (safeguard).
- NOT CERTIFIED (measured only): MAP (R `optim` did not report convergence for every person in 6 cases), full posterior covariance, TIF, AIC/BIC (identities checked; M255 MGPCM AIC Δ −1.8e-3 follows the native-LL issue). No item SE/CI, p-values, coverage or global fit.

## Calibrations
Python 12 + 1 continuation; R 11 completed + 1 terminated (MNRM) + 1 continuation. Three truncated scratch R runs (2, 4, 6 EM cycles) were used only to time MNRM and are not evidence.

## References
- Chalmers, R. P. (2012). mirt: A multidimensional item response theory package for the R environment. *Journal of Statistical Software, 48*(6). https://doi.org/10.18637/jss.v048.i06 ; package documentation https://cran.r-project.org/package=mirt
- Samejima, F. (1969). Estimation of latent ability using a response pattern of graded scores. *Psychometrika Monograph Supplement*. https://doi.org/10.1007/BF03372160
- Masters, G. N. (1982). A Rasch model for partial credit scoring. *Psychometrika, 47*, 149–174. https://doi.org/10.1007/BF02296272
- Muraki, E. (1992). A generalized partial credit model. *Applied Psychological Measurement, 16*, 159–176. https://doi.org/10.1177/014662169201600206
- Bock, R. D. (1972). Estimating item parameters and latent ability when responses are scored in two or more nominal categories. *Psychometrika, 37*, 29–51. https://doi.org/10.1007/BF02291411
- Reckase, M. D. (2009). *Multidimensional Item Response Theory*. Springer. https://doi.org/10.1007/978-0-387-89976-3
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika, 30*, 179–185. https://doi.org/10.1007/BF02289447
- Olsson, U. (1979). Maximum likelihood estimation of the polychoric correlation coefficient. *Psychometrika, 44*, 443–460. https://doi.org/10.1007/BF02296207
- Bernaards, C. A., & Jennrich, R. I. (2005). Gradient projection algorithms and software for arbitrary rotation criteria in factor analysis. *Educational and Psychological Measurement, 65*, 676–696. https://doi.org/10.1177/0013164404272507 ; psych documentation https://cran.r-project.org/package=psych

## Limitations
One fixture/dataset per model; GH15 per axis is a matched numerical comparison, not universal integration accuracy; complete-case real data only; between-item structures only; no M3PL/M4PL, EFA calibration or bifactor. Nihai structure is exploratory-derived on the same sample. Real-data agreement is numerical, not evidence of model fit or validity.
