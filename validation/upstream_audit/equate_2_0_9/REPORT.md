# equate 2.0.9 audit (CRAN mirror cran/equate 6f5dc04 = maintainer talbano/equate 9597165): two findings VERIFIED

## 1. `cblse` (R/linear.R:244) — VERIFIED
The CB estimator pools moments with equal weights: mu = (m1 + m2)/2 and sigma^2 = (v1 + v2)/2 for X and Y. Then e(x) = mu_Y + (sigma_Y/sigma_X)(x − mu_X).

**Derivation (delta method).** For independent groups with identical bivariate-normal population moments, each pooled moment averages two independent group moments, so its asymptotic covariance is C(1/n1 + 1/n2)/4. Here C is the per-person moment covariance. Under bivariate normality, C has Var(v_x) = 2σx⁴, Var(v_y) = 2σy⁴, Cov(v_x, v_y) = 2σxy², and mean–variance blocks equal to 0. The gradient of e(x) then gives

**SE = sqrt( σY² (1 − ρ) [z²(1 + ρ) + 2] / N_eff ),  N_eff = 4/(1/n1 + 1/n2)  (= n1 + n2 when n1 = n2),**

which is the Kolen–Brennan single-group form with N replaced by N_eff.

**The bug.** The code's `sigmay` is the pooled variance, yet it computes `sigmay^2` (σY⁴), returns that variance with no square root, and uses n1 + n2 even when the groups are unequal.

**Reproduction.** For var 4, ρ 0, z 0, n 50 + 50, upstream gives .32; the correct SE is .2828427, which the delta-method reference confirms.

**Patch.** The closed form equals the reference to 5.6e-17 over 96 cases (ρ 0/.5/.9; equal and unequal n; z 0 and ≠ 0). On real freqtabs with groups of 300 and 100, upstream returns 16.43 and the patch returns 0.764.

**Unchanged.** ρ is still taken from group 1 only. That estimator is consistent, and the normal-theory approximation is documented.

## 2. `cov.freqtab` (R/descriptives.R:103) — VERIFIED
Inside `sapply(margin[i:nx], ...)` the code uses the loop position `i` instead of `margin[i]`, both in `margin(x, unique(c(i, j)))` and in `mean(x, i)`.

**Reproduction.** Maximum error against `cov()` on the raw data:
- default margins: 0
- margins c(2,1): 9.02
- margin 2: 9.02
- margins c(3,1): 5.48
- margins c(2,3): 9.02

**Patch.** Using `margin[i]` gives error 0 in every case, including default invariance and reordered subsets.

## Status
Both defects persist in CRAN 2.0.9 and talbano/equate 95971650712e1403797c5149a0bc101afbf96cf1, as independently checked. Issue #5 and commit 4ca8b121a04cb43b5a34ffac0dc63b03d9b83b34 fixed eglse, not cblse.

The unequal-size correction assumes independent groups with identical bivariate-normal population moments. No order effects alone is insufficient. The common-moment normal-theory delta method does not cover arbitrary population differences.

Targeted stopifnot assertions cover the archived seeded fixtures, the 96-case delta-method comparison, original failures, default covariance invariance and patched reordered/subset covariance results. The original RESULTS.txt remains unchanged. ASSERTIONS.txt records the single final execution. Existing R was reused with source mode, without installing equate or dependencies. Set EQUATE_SOURCE_ORIGINAL and EQUATE_SOURCE_PATCHED to the original/patched source trees, or use the original installed-library mode.

EMAIL READY after the recorded successful assertion run. No email sent.
