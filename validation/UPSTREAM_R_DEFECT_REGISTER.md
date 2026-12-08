# UPSTREAM_R_DEFECT_REGISTER (permanent; append-only)

Policy D applies. Nothing in this register has been sent upstream. Issue drafts are internal.
Classes: CONFIRMED DEFECT · SUSPECTED DEFECT · METHODOLOGICAL LIMITATION · FEATURE GAP · CONVENTION/API (not a defect).
The earlier narrative register `validation/UPSTREAM_LIBRARY_ISSUES.md` stays unchanged and is the source for rows U3–U10.
Latest-version status is given only where it was checked against source or by execution.

## Discrepancy triage used for every recovered cell
Each R-versus-Native gap is assigned exactly one of these causes:
1. Native implementation defect.
2. R package defect.
3. Optimization or convergence failure.
4. Different estimand or parameterization.
5. Non-identifiability.
6. Insufficient evidence.

A mathematically incorrect R result is never reproduced. The reference is then rebuilt from `stats` densities and `probtrace` plus independent derivatives.

## Index
| ID | Package / version | Class | Persists in latest checked |
|---|---|---|---|
| U1 | mirt 1.48 `DerivativePriors` / `d_priors` lognormal Hessian | CONFIRMED DEFECT | Yes: CRAN 1.48 (executed); GitHub master f134f60 (source) |
| U2 | nleqslv 3.3.7 `fcnval` argument aliasing | CONFIRMED DEFECT (value semantics) | Yes: CRAN 3.3.7 (executed); cran/nleqslv b3a8958 (source) |
| U3 | mirt 1.48 `fscores` recursive response.pattern drops `expected.info` | CONFIRMED DEFECT (argument propagation) | Yes: master f134f60 `R/fscores.internal.R` ll.134–141 (source) |
| U4 | mirt 1.48 ML all-min/all-max shortcut applied to nominal items | CONFIRMED DEFECT (for NRM) | Yes: master `fscores.internal.R` ll.403–408 has no itemtype guard (source) |
| U5 | TAM 4.3-25 legacy `R/msq.itemfit.R` Infit_t reuses `kurt.ii` | CONFIRMED DEFECT (legacy R helper only) | Not rechecked |
| U6 | TAM 4.3-25 fixed variance + eps 1e-10 | CONVENTION/API | n/a |
| U7 | TAM 4.3-25 `beta.fixed` without `beta.inits` | METHODOLOGICAL/API LIMITATION | n/a |
| U8 | TAM `tam_stud_prior` unnormalized finite grid | Different estimand (cause 4) | n/a |
| U9 | mirt 1.48 SIBTEST `signif(ks,1L)` crossing | CONVENTION | n/a |
| U10 | Python mirt 1.2.0 scalar-sum multidimensional WLE | Different estimand (Python, not R) | n/a |
| U11 | sirt, difR | No finding in the archived audits | — |

## U1 — mirt lognormal prior Hessian (CONFIRMED)
**Source.**
- `R/utils.R::DerivativePriors` (prior.type 2).
- `src/dpars.cpp::d_priors` (prior_type 2).
- Tag v1.48 and master f134f60d4776687b902f250bfa8d7a46599b9c47.

**Derivation.**
- ℓ(v) = −log v − log(σ√(2π)) − (log v − μ)²/(2σ²).
- g = −(log v − μ)/(vσ²) − 1/v.
- h = dg/dv = (log v − μ − 1)/(v²σ²) + 1/v².
- The package uses h_pkg = 1/v² − 1/(v²σ²) − (log v − μ)/(v²σ²).
- So h − h_pkg = 2(log v − μ)/(v²σ²). The difference vanishes only at log v = μ.

**Independent verification.**
- Batch5: run 47388459786 (21 settings; maximum gap 2768.88).
- Run 48121141025: actual installed `mirt:::DerivativePriors` on a 45-point grid.
  - Gradient gap ≤ 8.2e-10.
  - Package Hessian gap up to 1687.55.
  - Correct formula agrees with numDeriv to ≤ 2.1e-9.
  - The observed gap equals the predicted 2(log v − μ)/(v²σ²) to 1.4e-14.

**Minimal reproducer.**
- `validation/upstream_audit/mirt_lognormal_repro.R`.
- Expected (numDeriv) 0.06269; observed −1.19691 at v=2.3, μ=0, σ=.5.
- Older scalar reproducer: `global_output_batch5/UPSTREAM_REPRODUCER.R`.

**Correction.** In both files, replace `- (lval - mu)/(val^2*s^2)` with `+ (lval - mu)/(val^2*s^2)`.

**Regression test.** Compare `DerivativePriors` and `d_priors` with `numDeriv::hessian(dlnorm(·, log=TRUE))` over a (μ, σ, v) grid that excludes log v = μ, using tolerance 1e-6.

**Consequence.**
- The gradient is correct, so a converged prior-stationary point is unaffected.
- Any quantity that uses the prior Hessian (Newton M-step curvature, Hessian-based MAP information/SE) is affected.
- The SE impact is derived but has not been separately demonstrated on a fitted model.

**Our exposure: none.**
- The Native/Python derivative is correct.
- The 3PL-MAP recovery R reference sets `prior.type="none"` in mirt.
- It builds the posterior from `stats::dlnorm`/`dnorm`/`dbeta` and takes the Hessian as the score Jacobian.
- See `map3pl_cachefree_reference.R` ll.33, 88–101.

**Issue draft (not sent).**
> Title: Sign error in lognormal prior Hessian (DerivativePriors / d_priors).
>
> Body: derivation above, reproducer, one-character fix, proposed test.

## U2 — nleqslv argument vector mutated after `fn` returns (CONFIRMED)
**Source.**
- `src/nleqslv.c::fcnval`, l.145: `REAL(OS->x)[i] = x[i];`.
- The same persistent SEXP is passed to every `fn` call via `SETCADR(OS->fcall, OS->x)`, without a `MAYBE_REFERENCED` check.
- cran/nleqslv b3a89583ce1378bf9acea5d3765e41ec5e699a47 (3.3.7).

**Mathematics.** None; the solver's iterates and termcd are correct. The defect is a violation of R value semantics. Any object that `fn` retains (memo, closure, list) is silently overwritten by later iterates.

**Independent verification (run 48121141025).**
- Calls were made at (0,0), (0,0), (1,2).
- After the solve, all retained references read (1,2).
- `mutated_after_return` = TRUE.

**Minimal reproducer.** `validation/upstream_audit/nleqslv_alias_repro.R`. Expected retained values 0 0 / 0 0 / 1 2; observed 1 2 / 1 2 / 1 2.

**Correction.** In `fcnval` and `fcnjac`, allocate a fresh REALSXP each call, or duplicate when `MAYBE_REFERENCED(OS->x)`, before writing.
```c
SEXP xs = PROTECT(allocVector(REALSXP, *n));
memcpy(REAL(xs), x, *n * sizeof(double));
SETCADR(OS->fcall, xs);
/* ... eval ... */
UNPROTECT(1);
```

**Regression test.** The reproducer's `stopifnot`.

**Our exposure.**
- Root cause of the termcd=4 diagnostics failure in run 48068829760.
- Our memo `identical(memo$v, z)` aliased the working vector; this is recorded as our harness defect in `MAP3PL_CACHE_DEFECT.json`. The upstream mutation is the mechanism that enabled it.
- The Newton step itself was valid.
- Fix: the cache-free reference (run 48102189959) passed.
- Rule: never retain `fn` arguments without `x + 0`.

**Issue draft (not sent).**
> Title: fn argument vector is modified in place after fn returns.
>
> Body: reproducer, the location at l.145, proposed patch.

## U3–U10
Unchanged content, evidence and runs are in `validation/UPSTREAM_LIBRARY_ISSUES.md`.

- **U3:** the master recursion at f134f60 forwards `return.acov`, `theta_lim`, … but not the named formal `expected.info`. The pinned-path finding still holds in master.
- **U4:** the master ML branch sets ±Inf for all-min/all-max patterns for every itemtype. This is an invalid shortcut for nominal labels (`NRM_EXTREME_MLE.json`, run 47005751755).
- **U5–U10:** classification as recorded there, with no reclassification.

## Recovered-cell R parity audit (this campaign)
| Cells | R evidence | Estimand / prior / quadrature match | Exposure to U1–U4 |
|---|---|---|---|
| 3PL ML partial `item_{a,b,c}_curvature_SE` | `RECOVERY3PL_INFORMATION_EVIDENCE.json` (mirt 1.48 probtrace; full-36 covariance) | Observed ML, GH61, N01, physical a,b,c | None: no prior; Hessian = score Jacobian |
| 3PL MAP partial `item_{a,b,c}_curvature_SE` | `MAP3PL_INFORMATION_EVIDENCE.json` (run 48102189959) | Posterior curvature with lognorm(0,.5), N(0,2), Beta(2,8) (= Native `default_priors("3PL")`); GH61 | U1 avoided (stats densities); U2 neutralized (cache-free) |

All original tolerances are retained. Monte Carlo was not used as a substitute for R parity.

## Previous findings and failed experiments
All are preserved verbatim in their original files. This register only adds U1 latest-version and execution evidence, U2, and source checks of U3/U4.
