# psychmeta 2.7.0 correct_r(): restricted X-only correction uses ryy — VERIFIED

Affects CRAN 2.7.0 (cran/psychmeta 2a566a6) and maintainer HEAD (psychmeta/psychmeta master fa3a474, also 2.7.0). Tested with R 4.3.3. Evidence only; nothing submitted.

## Defect A (reported): `R/correct_r.R` l.540 (CRAN l.540, HEAD l.540)
`rtyi <- rxyi / sqrt(ryy)` duplicates `rxpi`. The documented estimand of `rtyi` is the "range-restricted correlation corrected for measurement error in X only", which is `rxyi / sqrt(rxxi)`.

Counterexample: r = .3, rxx = .9, ryy = .4, ux = 1.

| output | 2.7.0 / HEAD | correct |
|---|---|---|
| uvdrr_x `rtyi` | 0.474342 | 0.316228 |
| uvdrr_x `rtya` (unaffected code path) | 0.316228 | 0.316228 |
| uvdrr_y `rxpi` (relabelled internal rtyi) | 0.316228 | 0.474342 |

- **ux = 1 identity:** when there is no restriction, restricted and unrestricted values must agree. The function returns rtyi 0.474 but rtya 0.316, so the identity fails.
- **Internal consistency:** rtpi = rtyi/sqrt(ryyi) also fails.
- **Scope:** the defect appears only when reliabilities differ, and in both directions. With ux = .7 the wrong rtyi persists (0.474).
- **correct_d():** it wraps correct_r(), so `dGyi` (uvdrr_g) and `dgpi` (uvdrr_y) are wrong. With d = .5, ryy = .8, uy = .7, rGg = .9, pi = .7 and pa = .5, the uvdrr_g output `dGyi` changes from 0.515743 to 0.512340.
- **ma_r() is not affected.** It uses the internal `.correct_r_uvdrr()`. For the `data_r_uvdrr` IC meta-analysis, `meta_tables` are `identical()` before and after.

Patch [01-rtyi.diff](01-rtyi.diff) is one line. The only outputs it changes are `rtyi` for uvdrr_x and `rxpi` for uvdrr_y (with their CI and n_effective), plus `dGyi` for uvdrr_g and `dgpi` for uvdrr_y in correct_d(). This was checked over a 24-row grid, with and without `n`, with restricted and unrestricted reliabilities. See [uvdrr_unchanged.R](uvdrr_unchanged.R).

## Defect B (found while checking the y direction): l.447–450
For `uvdrr_y` and `uvirr_y` with `n` supplied (list output), the label swap is a no-op. It sets the names to the old names, then copies each element onto itself. As a result rxpi, rtyi, rxpa and rtya are returned with X/Y roles reversed: rxpi = .316 and rtya = .474, against the correct .474 and .316. Patch 01 alone does not fix this path (the regression script exits 2). [01+02-rtyi-relabel.diff](01+02-rtyi-relabel.diff) replaces the loop with the same swap the data-frame branch uses. Outside y-direction calls with `n`, the outputs are unchanged.

## Duplicates
Searched psychmeta/psychmeta issues and PRs for uvdrr, rtyi and correct_r. Found #115 (Fisher z), #66 and #67 (correct_r input/CI), #121 (correct_d with r > 1, not this defect) and PR #78. No duplicate found.

## Reproduce
`bash run.sh`. Expected exit statuses: CRAN 1, HEAD 1, patch 01 → 2 (defect B remains), 01+02 → 0. See [results/run.txt](results/run.txt).
