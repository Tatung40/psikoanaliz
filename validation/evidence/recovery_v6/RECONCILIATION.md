# RECOVERY_PROTOCOL_V6: reconciliation

## Exact cause of the V5 fixed-point gap of 5.3003

mirt 1.48 `R/03-estimation.R:469-483`: when `invariance` contains `free_means` and every item is ordinal/dichotomous, mirt overwrites every estimated `MEAN_` value with a total-score heuristic. It does this after the user-supplied `pars` are loaded. A fit then continues with M-steps, so only the start changes. With `TOL=NaN` there is no M-step, so the supplied latent means were silently replaced.

Diagnostic run 50657732546, row 80:

| Check | Result |
|---|---|
| Item a1/d/g/u after construction | exact; probabilities differ from the closed form by ≤ 2.2e-16 |
| Equality constraints | exact (spread 0) |
| F0 `MEAN_1` intended | −0.4923 (R EM S3) |
| F0 `MEAN_1` in the object | −0.3384 (heuristic) |
| Independent R marginal log-likelihood at the intended values | matches target to ≤ 3.6e-12 |
| Old evaluate-only path | −12706.6053, gap 5.2999 |

**Variant tests:**
- Every parameter `est=FALSE`, with or without constraints: mirt refuses ("Equality constraints can only be applied to freely estimated parameters" or "Equality constraints applied to items where no parameters were estimated").

**Classification:** OUR_BUG. We relied on `TOL=NaN` to honour the supplied latent means under `free_means`; this is mirt's documented start-value behaviour.

**Correction** (`v6_fit.R`; the gate verifies that it is identical to `v4_fit.R` outside the eval block):
- group parameters `est=FALSE`;
- `free_means`/`free_var` omitted;
- item constraints kept;
- every constructed value verified with `mod2values` to ≤ 1e-10.

## Tests (run 50658466113)

- Old path still broken: gap 5.2999.
- Corrected path, gap to the target:
  - EM S3: 0.0
  - polished S3: 1.8e-11
  - polished S5: 2.4e-11
- Constructed-value difference ≤ 4.4e-16.

## Recovery (run 50658990246, SHA 70884372)

The V6 and V5 gates passed: frozen protocols, V5 reference manifest and hashes, exact environment.

The unchanged V5 procedure ran: rows 80, 77, 93, 102; starts S0–S5; EM and polish; same selection and gates.

**All four rows PASS.** 4PL is now 32/32: max ΔlogLik 7.1e-6, max ΔLR 1.1e-5. The model is NUMERICALLY RECOVERED.

All 24 contrasts have an active bound, so **inference stays WITHHELD**.
