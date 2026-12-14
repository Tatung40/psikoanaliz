# mice 3.20.0 / HEAD 6cc241b — three defects, all VERIFIED

The three affected files (`R/pool.r.squared.R`, `R/pool.vector.R`, `R/D3.loglik.R`) are byte-identical in CRAN 3.20.0 (cran/mice fc9f117) and maintainer HEAD 6cc241b (3.20.4.9000). Tested with R 4.3.3 and dplyr 1.1.4. Evidence only; nothing submitted. Run `bash run.sh`; expected exit statuses are 7 for CRAN and HEAD and 0 for patched (A=1, B=2, C=4). See [results/run.txt](results/run.txt).

## A. `pool.r.squared()`: forward transform is signed, inverse is not
After #700, the forward step pools z = atanh(sign(aR²)·√|aR²|). The inverse is still `tanh(z)^2`, which discards the sign.

Counterexample: x = 1..10, three outcome vectors, adjusted R² = (0.000745, −0.072143, −0.063806).
- Reference: est −0.027942, CI (−0.582265, 0.339137).
- mice: **0.027942**, CI (**0.582265**, 0.339137). The estimate has the wrong sign and the lower limit is above the upper limit.

For ordinary R² (0.1118, 0.0470, 0.0544; n=10), z_lo < 0. mice returns lo = **0.205326**, which is above the estimate 0.068770, so the CI excludes the estimate. The legitimate bound is (max(tanh z_lo, 0))² = 0.

Patch [A](A-pool.r.squared.diff): back-transform with the signed square for adjusted R², and with max(r, 0)² for R². It keeps the original tanh arithmetic, so valid cases are `identical()`.

## B. `pool.vector()` (and so `pool.table()`): line 25 `ifelse()` truncates `df.residual` to its first row
`hasName()` returns a scalar, so `ifelse()` returns `w$df.residual[1]` and every term uses that value. The `pool.table()` documentation describes column 4 as a numeric vector of degrees of freedom, "usually" constant.

Counterexample: terms a and b with ν_com = 8 and 200, m = 3. The reference is per-term Barnard–Rubin (1999): λ = (1+1/m)B/T, ν_old = (m−1)/λ², ν_obs = (ν_com+1)/(ν_com+3)·ν_com·(1−λ), ν = ν_old·ν_obs/(ν_old+ν_obs).
- Reference: df(b) = 5.732349, p(b) = 0.027060, CI (0.327145, 3.739522).
- mice: df(b) = **1.929223**, p = **0.102554**, CI (**−1.039696, 5.106362**).
- Putting b's rows first changes df(a) from 4.391470 to **29.064581**, so results depend on term order.

Patch [B](B-pool.vector.diff): keep the complete-data df per row and pool it per term. If it varies within a term across imputations, there is no standard rule; the patch uses the minimum (conservative) and the maintainers may prefer otherwise. `pool()` always passes a constant value, so its output is unchanged.

## C. `d3.loglik.lm()` / `d3.pars.lm()`: zero weights
`?lm` allows zero weights and excludes those cases, and so does `stats::logLik.lm`. The D3 code instead uses `sum(log(w)) = −Inf` and n including the zero-weight cases. The residual variance `sum(w r²)/length(r)` is also deflated by n₊/n.

Example: `lm(chl ~ age + bmi)` with 5 zero weights. `d3.loglik(f, d3.pars(f))` returns **−Inf**; `logLik(f)` is −96.712811. D3 for the same comparison returns **NaN** (statistic, df2 and p). The reference is D3 on the data with those cases dropped: F = 5.951052, df2 = 35.763387, p = 0.019801. With the patch, the log-likelihood matches `logLik.lm` and D3 matches the reference.

Patch [C](C-d3.loglik.diff): use only cases with w > 0 and n₊ = Σ(w > 0). The Gaussian `glm` path inherits the fix.

## Unchanged outputs and upstream tests
Comparing HEAD with the patched version gives `identical()` results ([mice_unchanged.R](mice_unchanged.R)) for:
- `pool()` with lm, logistic glm and Gaussian glm, and `pool(dfcom=)`;
- `summary(pool())`;
- `pool.table()` with and without df.residual;
- `pool.r.squared()`, both R² and adjusted;
- D3 for lm, weighted lm, logistic and Gaussian glm;
- D1 and D2.

The upstream `test-pool*.R` and `test-D3*.R` files pass on both HEAD and the patched version (50 tests).

## Duplicates
- #700 introduced the signed forward transform but not the inverse; A is its unfinished half.
- #706 and #707 concern the same line 25, but only dfcom precedence, not the truncation.
- #804 and #809 fixed the same `ifelse()` length bug in `barnard.rubin()`, not in `pool.vector()`.
- #783 and #784 concern weighted D3 and residual type, not zero weights.

None of these is a duplicate.
