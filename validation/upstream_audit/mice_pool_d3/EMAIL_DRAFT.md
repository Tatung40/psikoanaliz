Subject: mice 3.20.0: pool.r.squared() inverse transform, pool.vector() df truncation, D3 with zero weights

Dear Prof. van Buuren,

We found three small defects. Each is present in CRAN 3.20.0 and in GitHub HEAD 6cc241b.

1. pool.r.squared(adjusted = TRUE). Since #700 the forward transform is signed (atanh(sign(aR2) * sqrt(|aR2|))), but the back-transform is still tanh(z)^2. A negative pooled adjusted R² is returned as positive, and its CI limits can be in reverse order. Example: adjusted R² = (0.000745, -0.072143, -0.063806), n = 10. mice gives 0.0279 with CI (0.5823, 0.3391); the correct result is -0.0279 with CI (-0.5823, 0.3391). For ordinary R², whenever qbar - 1.96*sqrt(t) < 0 the squared lower limit can lie above the estimate (0.2053 vs est 0.0688); the bound should be max(tanh(z), 0)^2 = 0. Fix: back-transform with sign(r) * r^2 (adjusted) or pmax(r, 0)^2 (R²), where r = tanh(z).

2. pool.vector() / pool.table(). In

  dfcom <- ifelse(hasName(w, "df.residual"), w[["df.residual"]], dfcom)

hasName() is a scalar, so every term gets df.residual[1]. With two terms whose complete-data df are 8 and 200, term b gets df 1.93 instead of 5.73, p 0.103 instead of 0.027, and CI (-1.04, 5.11) instead of (0.33, 3.74). Reordering the rows changes term a's df from 4.39 to 29.06. This is the same ifelse() pattern as #804/#809, but at a different line. Fix: keep df.residual per row and pool it per term inside summarize(). pool() always supplies a constant df, so its results do not change.

3. d3.loglik.lm() / d3.pars.lm() with zero weights. lm() and logLik.lm() drop zero-weight cases. D3 instead uses sum(log(w)) = -Inf and an n that includes them, and computes sigma2 as sum(w * r^2) / length(r). Example: lm(chl ~ age + bmi) with five zero weights gives d3.loglik(fit, d3.pars(fit)) = -Inf against logLik = -96.71, and D3() returns NaN. The expected F = 5.951, p = 0.0198 is what D3 gives once those cases are dropped. Fix: restrict to w > 0 and use n = sum(w > 0) in both functions.

With these changes, the existing pool and D3 tests pass, and all other outputs we checked (pool, summary, pool.table, D1, D2, D3) are identical(). Patches and regression scripts are available on request.

Best regards,
