# semTools htmt(): covariance input misread as correlation — VERIFIED

Affects CRAN 0.5-10 (cran/semTools 0bfea7c) and maintainer HEAD 0.5-10.901 (simsem/semTools ed95b61), `semTools/R/htmt.R` l.111–116. lavaan 0.7-4 (cran/lavaan, pinned in run.sh), R 4.3.3. Evidence only; nothing submitted.

## Defect
`sample.cov` is treated as a covariance matrix only if `max(diag) != 1 & min(diag) != 1`. A covariance matrix whose largest **or** smallest variance is exactly 1 is therefore used raw as a "correlation" matrix. The test also uses the diagonal of the whole `sample.cov`, not of the model's indicators.

## Counterexample ([htmt_regression.R](htmt_regression.R))
Two factors with two indicators each. Within-factor r = .9, between-factor r = .8, SD = (1, 10, 1, 10). R is positive definite (asserted). S = DRD has diagonal (1, 100, 1, 100), so min = 1 and S is used unstandardized.
Correct HTMT = mean(between) / sqrt(mean(within_A)·mean(within_B)) = .8/.9 = 0.888889.

| input | HTMT 0.5-10 | HTMT HEAD | HTMT patched | HTMT2 (all three) |
|---|---|---|---|---|
| R | 0.888889 | 0.888889 | 0.888889 | 0.888889 |
| S = DRD | **2.688889** | **2.688889** | 0.888889 | 0.888889 |

2.688889 = mean(.8, 8, 8, 80)/sqrt(9·9). HTMT2 is unaffected here. With equal-count indicator pairs its geometric means cancel the SD factors exactly, so only arithmetic-mean HTMT loses scale invariance.

## Correction ([htmt_cov2cor.diff](htmt_cov2cor.diff))
Always `R <- cov2cor(sample.cov[varnames, varnames])`. This removes both the detection rule and the full-matrix diagonal issue. [htmt_unchanged.R](htmt_unchanged.R) checks Holzinger–Swineford correlation input, also with a negative correlation, under default, `absolute = FALSE` and `htmt2 = TRUE`. Patched output is `identical()` to unpatched. Patched HTMT and HTMT2 are invariant to SD = (1, 3, .2, 1, 7, .5) to 1e-12.

## Duplicates
GitHub search of simsem/semTools found 3 htmt issues: #34 (bootstrap CIs), #38 (lavaan syntax error, not reproduced) and #117 (reference). There are no htmt or cov2cor PRs. No duplicate found.

## Reproduce
`bash run.sh` (R ≥ 4.3, git). Expected exit statuses are 1 for CRAN, 1 for HEAD and 0 for patched. See [results/run.txt](results/run.txt).
