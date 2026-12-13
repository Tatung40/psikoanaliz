# lavaan robust CFI/TLI/RNI revert to ordinary indices when a scaling factor is exactly 1 — VERIFIED

Affects CRAN 0.7-4 (cran/lavaan 8c665a4) and maintainer HEAD 5e80114 (0.7-4.3502). `R/lav_fit_cfi.R` is byte-identical in both. Lines 48 (`lav_fit_cfi`), 75 (`lav_fit_rni`) and 123 (`lav_fit_tli`). Tested with R 4.3.3. Evidence only; nothing submitted.

## Definitions (Brosseau-Liard, Savalei & Li 2012; Brosseau-Liard & Savalei 2014)
T, T_b: unscaled ML statistics. c, c_b: scaling factors.
- CFI_R = 1 − max(T − c·df, 0) / max(T − c·df, T_b − c_b·df_b, 0)
- RNI_R = 1 − (T − c·df) / (T_b − c_b·df_b)
- TLI_R = 1 − [(T − c·df)·df_b] / [(T_b − c_b·df_b)·df]

These are polynomial and rational in (c, c_b), so they are continuous at c = 1 and at c_b = 1. At c = 1 they do not reduce to the ordinary indices unless c_b = 1 too.

## Defect
The robust branch is taken only if `c_hat != 1 && c_hat_null != 1`. If either factor is exactly 1, both factors are discarded and the ordinary index is returned.

| case (T=547.810, df=9, T_b=1436.251, df_b=15) | lavaan CFI / TLI | definition CFI / TLI |
|---|---|---|
| c=1, c_b=32.630 | 0.620890 / 0.368151 (ordinary) | **0.430915 / 0.051525** |
| c=1±1e-9, c_b=32.630 | 0.430915 / 0.051525 | 0.430915 / 0.051525 |
| c=32.630, c_b=1 | 0.620890 / 0.368151 (ordinary) | **0.821186 / 0.701976** |
| c=1.5, c_b=1 vs c_b=1+1e-9 | 0.62089 / 0.36815 vs 0.62406 / 0.37343 | 0.62406 / 0.37343 |

RNI behaves like CFI. The output jumps at exactly 1, so it is discontinuous. Grok's .43091/.05152 are truncations; rounded to five places the values are .43092/.05153.

## Reachable through the public API
Fit a one-factor model to HolzingerSwineford1939 x1–x6 (df 9, df_b 15) from `sample.cov` with `estimator = "MLM"`. Supply `NACOV = 0.87321763276394726 × Γ̂`, where Γ̂ is lavaan's own `lavInspect(, "gamma")` from the raw data. This NACOV is symmetric positive definite, with minimum eigenvalue 0.126; it is a positive multiple of an estimated Γ. The resulting `chisq.scaling.factor` is exactly 1 and `baseline.chisq.scaling.factor` is 1.0801.

`tli.robust` comes out 0.7597325 (the ordinary TLI); the definition gives 0.7592899. The multiplier is found by an exact-1 scan of ±64 ulps, because exact unit factors depend on floating-point rounding. The defect is in the deterministic function; this fit only shows that the public interface can reach it.

## Is the sentinel intentional elsewhere?
In `lav_fit_cfi_lavobject()`, `c_hat <- 1` is set deliberately only for saturated models (df == 0). The `df > 0` guard already excludes that case. Ordinary indices are requested by omitting `c_hat`/`c_hat_null`, which the `!missing()` checks already handle. So the `!= 1` tests add nothing intentional. Their only effect is the discontinuity.

## Correction ([robust_cfi_sentinel.diff](robust_cfi_sentinel.diff))
Delete `c_hat != 1 && c_hat_null != 1` in all three functions. When c = c_b = 1 the robust formula already equals the ordinary one. [unchanged.R](unchanged.R) shows `fitMeasures()` are `identical()` between HEAD and the patch for ML, MLR, MLMV, FIML-MLR and a saturated MLR fit.

## Duplicates
Searched yrosseel/lavaan issues and PRs for "cfi.robust", "robust cfi", "c_hat" and "scaling factor 1". The closest is #662 (open, WLSMV multigroup with equal thresholds). Its stated cause is `lav_fit_catml_dwls()` failing inside `try()` — a different defect. No duplicate found.

## Reproduce
`bash run.sh`. Expected exit statuses: CRAN 1, HEAD 1, patched 0. See [results/run.txt](results/run.txt).
