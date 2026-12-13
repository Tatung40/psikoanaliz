# metafor: `transf.*.mode()` with `tau2 = 0` — VERIFIED

Targets: CRAN `5.2-1` (GitHub mirror `cran/metafor`, tag 5.2-1) and `wviechtb/metafor` HEAD `b4168dd` (5.3-6), `R/transf.r`. Identical code in both.

## Defect
Inside `sapply(xi, function(x) { if (tau2 == 0) return(INV(xi)); ... })`, the `tau2 == 0` branch returns the inverse of the **whole vector** `xi` instead of the element `x`, in six functions (HEAD line numbers): `transf.ztor.mode` 104, `transf.ilogit.mode` 278, `transf.iarcsin.mode` 379, `transf.iprobit.mode` 462, `transf.iahw.mode` 616, `transf.iabt.mode` 715. `transf.exp.mode` is vectorized and not affected.

**Exact consequence:** for length-n input, `sapply` returns an n×n matrix with every column = INV(xi), and `c()` flattens it. The output has **length n²**: the vector INV(xi) repeated n times. For n = 1 the result is correct. With an NA element, the result is still length n² (n ≥ 2). Introduced in d4ae1aa27 ("Added various transf.*.mode() functions"); the later fix 7f9160cbd (NEWS 5.x, iahw/iabt at tau2 = 0) did not touch this.

## Evidence (executed; `regression_output.txt`)

| Check | CRAN 5.2-1 | HEAD b4168dd | Patched HEAD |
|---|---|---|---|
| tau2 = 0, length (n = 3) | 9 for all 6 functions | 9 | 3 |
| elementwise == inverse(x) | FAIL ×6 | FAIL ×6 | PASS ×6 |
| scalar input | PASS | PASS | PASS |
| NA input `c(x, NA)` | FAIL ×6 | FAIL ×6 | PASS ×6 |
| tau2 = 0.04 output | identical across all three builds (unchanged) | | |
| predict() EE meta-regression, 3 predictions (ilogit.mode) | correct | correct | correct |
| summary.escalc + forest(), reliability MA (dat.bonett2010, ABT/AHW, k = 9) | correct | correct | correct |
| Total failing assertions | 18 | 18 | 0 |

**Downstream impact: none in metafor's own functions.** `predict.rma()` (lines 624–629), `forest.rma()` (665–667) and the other transf consumers apply `transf` elementwise via `sapply(v, transf)`, so each call receives a scalar, which is the correct case. The defect affects **direct vectorized calls** (e.g. `transf.ilogit.mode(yi, targs=list(tau2=0))` in user code, or packages calling these functions on vectors) when tau2 = 0 (including `tau2 < .Machine$double.eps`).

## Patch (6 lines, `metafor_mode_tau2zero.patch`)
In each of the six lines, `INV(xi)` → `INV(x)`. The diff touches no other line, so all other functions are unchanged by construction; the tau2 > 0 outputs were confirmed identical.

## Duplicates
GitHub issues/PRs of wviechtb/metafor searched ("mode tau2", "transf mode", "sapply xi"): no matching report (only unrelated #47). NEWS entry for 7f9160cbd concerns a different tau2 = 0 issue.

## Reproduce
Build each version into its own library (`R CMD INSTALL -l lib_X <src>`), then `Rscript regression_mode_tau2zero.R lib_X` (exit status 1 on failure). Environment: R 4.3.3; dependencies from Ubuntu apt.
