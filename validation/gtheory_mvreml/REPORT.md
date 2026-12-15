# Multivariate G-theory REML and subscore PRMSE/VAR — Priority 1 result

**Original cells recovered: 0 of 3.** Their scope `other_unvalidated_designs` is the complement of the validated designs, so no finite fixture set can close it, and the VAR cell's estimand is inconsistent: VAR in GAP_AND_LICENSE.md is the value-added ratio, but the generator labels the output `variance_component`. All parent statuses and the 699 IDs are unchanged.

**New qualified evidence (non-additive):** linked p•×i• multivariate REML (`core/gtheory_multivariate_reml.py`) with Haberman (2008) PRMSE and Feinberg–Wainer (2014) VAR. Protocol preregistered at commit 4fa6034 (PROTOCOL.json).

| Gate (preregistered) | F1: K=2 balanced, P120 I10 | F2: K=3 with MCAR missing, P150 I12 |
|---|---|---|
| R glmmTMB convergence 0 and pdHess | PASS (after Amendment 1) | PASS (after Amendment 1) |
| Python interior, gradient ≤ 1e-4 | PASS (5.0e-6) | PASS (2.5e-5) |
| Σ agreement ≤ 1e-4 relative | PASS (4.1e-5) | **FAIL (1.75e-4)** |
| REML logLik ≤ 1e-4 | PASS (1.8e-5) | PASS (4.1e-5) |
| Balanced REML = matrix MoM ≤ 1e-6 | PASS (2.1e-9) | n/a |
| PRMSE/VAR formula vs explicit R covariance ≤ 1e-10 | PASS (3.4e-15) | PASS (1.9e-15) |
| PRMSE/VAR end to end ≤ 1e-3 | PASS (5.0e-6) | PASS (6.9e-5) |

**Overall: F1 PASS; F2 FAIL (Σ gate, final).** No further optimizer repair is permitted. A diagnostic (DIAGNOSTIC_objective_at_R.json) shows that the Python point has a higher exact REML value than the R point (by 1.3e-6 and 2.6e-6), so the F2 gap sits on a flat likelihood ridge. This does not change the gate.

Archived failures:
- attempt1/: nlminb false convergence; Σ gaps above the gate.
- attempt2/: an n′ scaling error in the independent R reference script (corrected under AMENDMENT_2, recomputed from the archived R matrices without refitting).

Disclosed deviation: the production `multivariate()` function caps persons at 100, so its balanced MoM formulas were applied verbatim in the validation script.

CPU: Python 12.9 s (F1) and 153.0 s (F2). R elapsed times are in r_results.json.

Limits: plug-in estimates only. There are no standard errors, intervals or coverage for the variance components, PRMSE or VAR; no nested p×(i:v) or multi-facet designs; no boundary solutions. The facet R package was not used (it depends on brms).

## Closure pass (B)

Each protocol was registered before it was executed. The REML maximiser is unchanged; only its gradient computation changed.

| Protocol | Result |
|---|---|
| B: R's TMB objective and AD gradient at both points | **FAIL (final).** TMB prefers its own point by 1.5e-5 (F1) and 4.3e-5 (F2), failing the F1 control too. The TMB objective is non-monotone between the points at the 1e-5–5e-5 level, so it cannot resolve these differences. |
| C: independent exact REML objective (base R + Matrix) | **PASS.** It equals the Python objective to ≤ 6.4e-12, and the Python point is higher than the glmmTMB point by 1.3e-6 (F1) and 2.6e-6 (F2). **F2 is RESOLVED UNDER PROTOCOL C**; the original F2 Σ-gate FAIL and the Protocol B FAIL stay archived. |
| D1: analytical REML gradient (Henderson identities) vs finite differences | **PASS** (5.3e-7 relative; gate 1e-6) |
| D2: original gates rerun against the archived R results | F1 all PASS. F2 Σ gate FAIL, unchanged (1.75e-4); all other F2 gates PASS. |
| D3: exact objective rerun | **PASS** (identity ≤ 2.3e-12; Python point higher) |
| D4: 249-score subset vs the existing `core/multivariate_reml.py` | **FAIL as registered.** The subset's REML maximum is a boundary point (item Σ minimum eigenvalue −4.6e-17 in the existing module). The new module withholds certification (status NOT CERTIFIED, item minimum eigenvalue 4.1e-9 < 1e-8) while matching all matrices to 1.7e-8 at gradient 5.1e-7. The gate assumed an interior case, wrongly; the failure stays final. |

CPU after the analytical gradient: 2.8 s (F1) and 1.6 s (F2), previously 12.9 s and 153 s.

PRMSE/VAR estimands verified: the formula agrees with the explicit R covariance construction to 1.9e-15.

Missing data: F2 (15% of events and 5% of scores MCAR) passes every gate except the archived Σ gate; ignorability is assumed (MAR), not tested.

Not done: UI integration and exports (the module is not wired into `ui/`).

Local test environment: 13 failures in `tests/test_gtheory_advanced.py` are identical on the base commit (GeneralizIT and lme4 are absent locally) and are unrelated. The new tests pass.

Merge readiness under Protocol D: HOLD. Superseded by Protocol E below; the D4 and earlier failures are preserved.

## Protocol E (registered before execution, commit 6ca3b93)

| Gate | Result |
|---|---|
| E1 boundary refusal (D4 subset, 249 scores) | **PASS.** The fit is NOT CERTIFIED and the UI shows an error with no results or exports. |
| E1 matrix agreement with `core/multivariate_reml.py` | **PASS** (1.7e-8) |
| E1 constrained KKT at the boundary point (dense exact REML, singular Σ_item; λ_min = 0) | **PASS.** Free-face gradient 3.8e-16 per observation; outward derivative −24.76 (no ascent into the interior). |
| E2 interior stationarity F1 / F2 | **PASS** (1.8e-6 / 3.6e-7) |
| E2 Hessian (finite-difference Jacobian of the analytical gradient), −2ℓ positive definite | **PASS.** Asymmetry 1.5e-10 / 2.1e-11; minimum eigenvalue 31.8 / 30.3; condition 145 / 183. |
| E2 exact independent R objective (Protocol C, reused) | **PASS** |

The certificates establish a local interior maximum only; no global optimality is claimed.

Production integration:
- Multivariate panel checkbox `gt_mvi_enable`, with REML, PRMSE/VAR and the TR/EN catalog entries `gtheory.mvi.*`.
- CSV/XLSX/ZIP exports with status, gradient, eigenvalues, scope and evidence path; academic Word capture and reproducible code through the existing recorder.
- Tests: interior run with exports and stale-data invalidation, boundary refusal with no exports, and the i18n audit (33 passed locally).
- Existing G-theory tests: identical 11 local failures on the base commit and the branch (lme4 is absent locally). CI installs lme4.
