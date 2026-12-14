# ordinal 2026.7-26 — vcov(method = "eigen") with one parameter, and profile.clm.zeta index: both VERIFIED

Source: cran/ordinal 1a2775c (2026.7-26). Tested with R 4.3.3. Evidence only; nothing submitted. Known issues #76–78 are excluded. Run `bash run.sh`; expected exit statuses are 3 for the original and 0 for the patched build. See [results/run.txt](results/run.txt).

## A. `vcov.clm(method = "eigen")` fails for a 1×1 Hessian (Codex finding, verified independently)
`diag(1/values)` with a single value v builds an identity matrix of size floor(1/v), not the 1×1 matrix (1/v). The result is "non-conformable arguments" or a wrong dimension.

Reference: a threshold-only binary model (7 of 20 in the first category). For the canonical logit, observed and expected information agree, so Var(θ̂) = 1/(n·p(1−p)) = 1/(20·0.35·0.65) = 0.21978021978.
- "clm", "Cholesky", "svd" and "qr" give 0.219780219752.
- "eigen" fails in the original and gives 0.219780219752 when patched.

Patch [A](A-vcov-eigen-scalar.diff): `diag(1/values, nrow = length(values))`. The default `vcov()` (method "clm") returns the stored matrix and is untouched.

## B. `profile.clm.zeta()` indexes scale parameters by number instead of position
The code uses `alias.wz[wz]` and `(which.zeta − cumsum(alias.wz))[wz]`, where `wz` is the parameter number but the vectors follow the order of `which.zeta`.
- `profile(fit, which.zeta = 2)` stops with an error.
- `which.zeta = 2:1` silently returns NA intervals.

Patch [B](B-profile-zeta-index.diff): use `fitted$aliased$zeta[wz]`, and `rem <- wz − sum(aliased before wz)`. Patched subset and reordered profiles are `identical()` to the full profile.

Independent check: a direct likelihood refit of the scale model ([independent_scale_profile_reference.R](independent_scale_profile_reference.R)) reproduces logLik −91.8067560573 and gives the interval (−0.4862043, 0.7781858) for sca.tempwarm. The profile gives (−0.4862156, 0.7781899); the difference comes from spline interpolation, which is an approximation.

## Unchanged outputs and tests
- Unpatched and patched builds give `identical()` results ([ordinal_unchanged.R](ordinal_unchanged.R)) for:
  - default `vcov()`;
  - all four factorization methods on multi-parameter models (plain, scale, equidistant thresholds, nominal);
  - coefficient tables and `confint`;
  - the stored `clmm` vcov.
- Upstream tests: the six legacy test scripts pass on both builds. testthat gives 56 passed, 0 failed and the same 4 errors on both builds (present before the patch).

## Duplicates
No matching ordinal issue or PR was found for vcov/eigen, covariance, profile/which.zeta or confint/scale (#69 concerns Eigen test fragility).
