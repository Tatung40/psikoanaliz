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
| U12 | L-BFGS-B (R optim v2.3 C translation; SciPy Fortran 3.0) zero-progress WARNING → CONVERGENCE | CONFIRMED DEFECT (status propagation) | Yes: R 4.3.3, 4.6.2, R-devel r91044 (executed); patch v3 validated, not submitted |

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

## U12 — L-BFGS-B reports CONVERGENCE after a zero-progress line-search warning (CONFIRMED; R and SciPy share the lineage)
**Classification.** CONFIRMED DEFECT in termination-status propagation. Scope: the reference L-BFGS-B code (Byrd–Lu–Nocedal–Zhu). R uses a C translation of v2.3; SciPy builds the Fortran 3.0 code.

**R source.** R trunk `src/appl/lbfgsb.c` (wch/r-source trunk 2cd670ed, file sha256 bc7317b9…8748):
- l.3166–3167: `dcsrch` sets `WARNING: ROUNDING ERRORS PREVENT PROGRESS`.
- l.2543–2556: `lnsrlb` treats any `WARN*` exactly like `CONV*` and sets `task="NEW_X"` with no change of `info`.
- l.836–843: `mainlb` then sees `fold - f = 0 <= factr*epsmch*max(|f|,1)` and reports `CONVERGENCE: REL_REDUCTION_OF_F`.

This happens even though the projected-gradient test (l.830) has just failed.

**Proof.** The relative-reduction test is evaluated only for the accepted iterate. A warning with `stp=0` (no step) yields `f == fold` identically, so the test is satisfied for any `factr >= 0`, regardless of stationarity. Optimality is therefore never established.

**Minimal reproducer.** `validation/upstream_audit/u12/u12.R`, in base R. The objective is finite and C¹ (smoothstep barrier of height 1e100 at x≥.75), with an exact gradient and a unique minimiser .6.
- Expected: x→.6, or an abnormal-termination code.
- Observed in R 4.3.3: `par=.5`, `convergence=0`, `CONVERGENCE: REL_REDUCTION_OF_F`, counts (3,3), projected gradient .5 > pgtol 1e-8, `gr(par)=-2`.
- Raw output: `u12_R433_output.txt`.

**Instrumented trace** (`warning_trace.txt`): `csave="WARNING: ROUNDING ERRORS PREVENT PROGRESS"`, `stp=0`, `f == fold = .09999999999999995`.

**Independent confirmation.**
- SciPy's L-BFGS-B (Fortran 3.0) shows the same 3-evaluation zero-step "success" on the 4PL posterior (`MAP4PL_DIAGNOSIS.json`).
- An independent ChatGPT reproduction with SciPy 1.17.0 reported the same.

**Patch (final, v3).** `u12/u12.patch` is identical to `u12/submission/lbfgsb_warning_status.diff` (+24 lines in `mainlb`, against trunk r91044; also applies to 4.6.2). It acts on a no-decrease `WARN` only when the first-order full-step prediction −gᵀd exceeds factr·ε·max(|f|,1) and PGTOL fails at the evaluated point. It then returns `optim()` code 51 with the `dcsrch` message. Superseded versions are in `u12/history/`: v1 (`info=-8`, code collision, changes trajectories) and v2 (no PGTOL priority).

**Validation (2026-12-09).**
- Reproduced in R 4.6.2 (r90785) and R-devel r91044, both built from source, and in SciPy 1.18.1 / 1.14.1.
- The logic is present unchanged in every checked R tag from 1.0.1 (r8828, 2000) onward.
- v3 on 296 `optim()` runs: par, value and counts identical 296/296; 35 status changes, all 0→51; none at the default factr.
- The regression test fails before the patch and passes after it.
- The full suite was run on the patched build only; there is no unpatched baseline.
- Details: `u12/submission/DOSSIER.md`.

**Novelty.** The mechanism and symptom are previously known in the SciPy ecosystem (downstream issues 2015–2026; SciPy #23161 is related). No R report was found. Contribution: the finite R reproducer, the trace, code 51 being unreachable, and the patch. No novelty claim for the mechanism.

**Our exposure.** The MAP4PL v1 independent-R calibration stall was reported as "convergence". The root of that stall was our 1e100 sentinel combined with a boxed first step (`MAP4PL_DIAGNOSIS.json`). The current reference (v3) uses SLSQP in logit coordinates with no sentinel and is unaffected. Rule: never accept L-BFGS-B `convergence=0` without an independent stationarity (score/N) gate; all our protocols already require one.

**Upstream report.** A submission-ready package is in `u12/submission/` (`BUGZILLA_REPORT.txt`, diff, regression test, evidence). It has **not been sent**. Before submission: Bugzilla is searched manually, and the diff is regenerated with `svn diff` on fresh trunk.

## Integrated IRT U1 — confirmed in mirt 1.48 only

For a dichotomous item let z = logistic(aθ + d). The intercept derivative is
(u − g)z(1 − z), and the slope derivative is θ times this quantity.
At θ = −3, a = 1.4, d = −.5, g = .25, u = 1, dP returns .19083429
versus .006699044 by the chain rule and central differences.
At the fixed refined GH61 points, reconstruction with the package Jacobian
gives the package M2 to 2.2e−10. The analytic results are 47.642003
versus 44.503459 for 3PL, and 24.882544 versus 26.106894 for 4PL.
The 2PL control agrees at 37.492681. See integrated_irt/diagnostics.R.
Exclude this pinned package's affected M2 and derived indices as parity
references. No claim about later versions. No upstream contact.

## Rater and G diagnostics on pinned versions

See [independent controls](gt_rater/upstream.R) and [recorded results](gt_rater/RESULTS.json).
The identified values apply to the named versions only. No upstream submission.

| Reference | Observation | Independent check |
|---|---|---|
| irr 0.85 kripp.alpha | Complete four-rater alpha 0.211606 changes on inserting one unpairable unit | Coincidence normalization by raters minus one gives 0.214898, matching the empty-unit path and rounded irrCAC |
| irr 0.85 kappa2 squared | Translating scores by 10 changes 0.275392 to 0.917219 | Numeric quadratic distances give 0.917219 on both scales. Lexical ordering does not preserve numeric distances |
| irr 0.85 ICC(A,k) | Lower limit 0.772965 | Transforming the package's single-measure limits by the average-measure identity gives 0.777474, matching psych 2.4.1. The historical disagreement remains recorded |
| irr 0.85 stuart.maxwell.mh | Equal margins cause removal of a category with nonzero discordance, giving 15.655835 | Solving the full estimable contrast system gives 27.464254 |
| gtheory 0.1.2 dstudy | Facet i gives 0.958009 and Task gives 0.820237 on identical data | First matches the squared residual divisor 25. One division by 5 gives 0.820237. Object and facet were both renamed in the supplied example |

## U13–U15 — mirt 1.49 and development 1.49.6 person scoring

Checked by execution on 2026-12-28 in stable 1.49 and in `philchalmers/mirt` commit `53e56d8753993a6f02cb9ec4ac4da9e108b82fb8`. All three persist in both.
References: 40-digit closed forms and base R. Evidence, correction and regression test: [upstream_audit/mirt_1_49](upstream_audit/mirt_1_49/README.md).

| ID | Defect | Class | Largest measured error |
|---|---|---|---|
| U13 | Linear predictor limited to ±35 and probability floors: wrong exact EAP for patterns that contradict a steep item | CONFIRMED DEFECT | EAP −3.351852 against −1.491236 (2PL, 9 items) |
| U14 | Finite ML of nominal patterns reported as −Inf; diverging sign wrong for weak 2PL items | CONFIRMED DEFECT | −Inf against θ = 0, SE 15.359495 (100 items) |
| U15 | WLE returns a strictly lower local maximum of the same objective | CONFIRMED DEFECT | θ .98519 against 5.27510, objective lower by 1.52328 (3PL, 6 items) |

U14 replaces the 1.48 shortcut of U4, which 1.49 revised. Not submitted.
