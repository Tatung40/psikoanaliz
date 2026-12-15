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
