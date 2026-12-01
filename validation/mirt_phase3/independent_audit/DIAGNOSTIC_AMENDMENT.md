# Prospective diagnostic amendment — no new fits
The first audit (run46718549571, head2244bf332ed1dfbdc8ec3eb23398bf7a99f23109) and its coarse finite-difference results are preserved in FIRST_AUDIT.json.
Both necessary Python caches now exist and are frozen. All subsequent executions must load them; no missing-cache refit fallback.

Reason: R CSV coefficients may be one ULP from a bound. Strict x==upper projection then reports a large outward score, although its maximum feasible outward step is only one ULP. Report raw and exact-equality projected scores, the established sqrt(eps) active-coordinate diagnostic, and the standard unit-step gradient mapping x - projection_box(x-gradient). This is a diagnostic projection, NOT clipping estimates, and no new acceptance threshold is introduced.

At the original R points, halving the coarse one-sided finite-difference step reduces error approximately fourfold, consistent with truncation. Diagnose this with prospective smaller steps1e-5 and5e-6, keeping the existing derivative atol2e-6/rtol2e-5 unchanged. Preserve every original coarse-step failure. Hessian steps1e-4/5e-5 and all scientific equivalence thresholds remain unchanged.
No model is promoted from a gradient, Hessian or LL comparison alone. No R optimization, new Python calibration or Monte Carlo is authorized by this amendment.
