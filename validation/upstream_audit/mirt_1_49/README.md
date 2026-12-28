# Person-scoring defects in R mirt 1.49 and 1.49.6 (development)

Checked on 2026-12-28. Nothing has been submitted and the maintainer has not been contacted.

| Build | Source |
|---|---|
| Stable 1.49 | CRAN source package |
| Development 1.49.6 | `philchalmers/mirt` commit `53e56d8753993a6f02cb9ec4ac4da9e108b82fb8`, the head of the default branch on that date |
| Corrected | the same commit with `proposed.patch` |

Each build was installed in its own library. The two published builds agree in every check below (WLE values to 1e-6, all others exactly),
so the development version does not resolve any of the three defects. All item parameters are fixed: no calibration is involved.

References do not use mirt. `reference.py` evaluates the closed-form likelihoods with 40 digits; `compare.R` repeats the WLE objective in base R.

## 1. Linear predictor limited to ±35

**Source.** 1.49: `src/Misc.h:22`, `src/traceLinePts.cpp:47-50`, graded floor 1e-20 at `94-96`, 1e-50 floors at `144, 212, 284`.
Development: `src/Misc.h:22`, `src/traceLinePts.cpp:35-36, 60-63, 107-109, 157, 225, 297`.

**Cause.** For z = aθ + d < −35 the response log-probability stays at −35 instead of following z, so the likelihood stops penalising
trait values far from a contradictory response. `P0 = 1 - P1` also loses its leading digits: log P0 at z = 60 is −34.945 instead of −60.

**Effect on EAP.** N(0, 1) prior, 1201 nodes on [−12, 12]; all but one item easy (b = −3) and failed, one steep item (a = 4.9, b = 5.9) solved.

| Pattern | mirt EAP (SD) | Reference EAP (SD) | Error |
|---|---|---|---|
| 2PL, 9 items | −3.351852 (.602097) | −1.491236 (.680721) | −1.860616 |
| 3PL with c = .2, 31 items | −4.742025 (.458809) | −3.907093 (.378356) | −.834932 |
| Graded, 10 items | −3.624785 (.577277) | −1.945455 (.633550) | −1.679330 |
| Generalized partial credit, 10 items | −4.245251 (.434171) | −2.595597 (.320492) | −1.649654 |

More quadrature nodes do not help. In the development version `AQ = TRUE` converges to the same wrong value (−3.351811).
**Scope.** Only patterns whose posterior mass lies more than 35 logits from a response boundary are affected. Ordinary patterns are not.

**Correction.** Limit z at ±300 for category probabilities only and compute the complement and the graded differences without cancellation:
P0 = (1 − u) + (u − g)/(1 + e^z) and P_k = F(z_k) F(−z_{k+1}) (1 − e^{d_{k+1} − d_k}). The floor becomes 1e-150, whose square is still
representable. The corrected build agrees with the reference to 1e-13.

**Side effect found and corrected.** These probabilities are also used for calibration. A first version changed one existing test
(`test-70-PLCI-refits.R`): `PLCI.mirt(search_bound = FALSE)` returned an upper limit of −.4135 (flagged as not converged) instead of −.3318.
At every fixed intercept both builds reach the same profile log-likelihood, and base R confirms it. For large fixed intercepts the slope
diverges, and `PLCI.mirt` used that slope as the starting value of the next refit. From a slope of 1100 the development version also stops at
−1925.26 instead of −1898.12. The patch therefore keeps only converged refits as starting values (`R/PLCI.mirt.R`). The test then passes on both.

## 2. Finite ML estimates reported as infinite

**Source.** 1.49: `R/fscores.internal.R:411-429` and `1139-1141`. Development: `R/fscores.internal.R:470-489` and `1192-1194`.

**Cause.** A pattern is classified as diverging when every response is the most probable category at θ = ±30. That is not the condition for
divergence. In divide-by-total models d log P_k/dθ = s_k − Σ_m P_m s_m, which keeps one sign for all θ only when s_k is the smallest or
the largest category slope. Every other pattern has a strictly concave log-likelihood with an interior maximum, hence a finite and unique
estimate. Slowly varying items can have the same most probable category at both ends of (−30, 30). A second rule replaces any estimate
with SE > 30 by ±Inf.

| Pattern | mirt | Reference |
|---|---|---|
| Nominal, 100 items, slopes (0, .01, .02), intercepts (0, 1, 0), all in category 1 | −Inf, SE NA | θ = 0, SE 15.359495 |
| Nominal, 6 items, slopes (0, .1, .2), intercepts (0, 4, 0), all in category 1 | −Inf, SE NA | θ = 0, SE 21.717533 |
| Nominal, 6 items, slopes (0, .001, .002), intercepts (0, 1, 0), all in category 1 | −Inf, SE NA | θ = 0, SE 627.048764 |
| 2PL, 5 items, a = .1, d = 4, all correct | −Inf | +Inf |

For the first pattern the information is Σ_j Var(s) = 100 · 2(.01)²/(2 + e) at θ = 0, which gives SE = √((2 + e)/.02) = 15.359495.
A large standard error describes weak information. It is not evidence that the estimate diverges.

**Correction.** Classify from the category slopes (`extreme_categories()`), and skip the SE rule when the log-likelihood is strictly concave.
Models without that structure keep the current rule. Corrected results: 0, 0, 0 and +Inf. The reported SEs are 15.3603, 21.7168 and 634.12;
the remaining difference comes from the numerical Hessian of `nlm`, which this patch does not change.

**Relation to earlier findings.** The nominal shortcut of mirt 1.48 (register row U4) was revised in 1.49; the case with slopes (0, −1, 1) is
fixed there and is not reported again.

## 3. WLE returns a lower local maximum

**Source.** 1.49: `R/fscores.internal.R:1158` (`nlm` from one start). Development: `R/fscores.internal.R:1220, 1256` (`crm_newton` from one start).

**Cause.** log L(θ) + ½ log I(θ) can have several maxima in the 3PL. One local search returns whichever basin contains its start.

3PL, a = (1, 1, 1, 1.5, 2, 2), b = (−5, −4, 0, 4, 5, 5.5), c = .2, 62 non-constant patterns: 18 have two maxima and 4 return the lower one.

| Pattern | mirt | Global maximum | Objective deficit |
|---|---|---|---|
| 111011 | .98519 | 5.27510 | 1.52328 |
| 111010 | .98163 | 4.49113 | .60272 |
| 111001 | .97565 | 3.69429 | .26448 |
| 111000 | .97225 | 3.46045 | .16572 |

The other 58 values agree with the reference to 5.3e-6 (1.49) and 2.3e-9 (development).

**Correction.** Evaluate the same objective on a grid over ±`max_theta` in steps of .1 and start Newton from the two best grid maxima as well as
from the original start. All 62 values then agree with the global maximum to 4.7e-9. Scoring 2000 persons on 30 items takes .9 s instead of .35 s.
Multidimensional WLE keeps its local search.

**Interpretation.** This is a numerical statement about the stated objective. When two maxima are nearly equal, a single WLE and its
curvature-based SE describe the uncertainty poorly, whichever maximum is returned.

## Regression test

`proposed.patch` contains `tests/testthat/extratests/test-101-scoring-extremes.R` with four tests. All four fail on the development commit and
pass with the correction.

The 109 standard and extra test files of mirt give the same result on the development and the corrected build: 2578 expectations with one
failure on both (`package_tests.csv`). That failure is a class attribute compared in `test-51-mixture-plausible.R`. The change to `PLCI.mirt` was
added last; the files that use this function, the new test and `check.R` were run again on the final build. The three files in
`longtests` are not part of this table.

## Earlier reports

A search of the issues and pull requests of `philchalmers/mirt` on 2026-12-28 found no report of these three defects. Related but different:
[#288](https://github.com/philchalmers/mirt/pull/288) (underflow to NaN), [#293](https://github.com/philchalmers/mirt/pull/293) (probability
derivatives), [#302](https://github.com/philchalmers/mirt/pull/302) (rotation of nominal slopes) and
[#8](https://github.com/philchalmers/mirt/issues/8) (original WLE request).

## Reproduction

```
python reference.py REFERENCE.csv                         # mpmath
R_LIBS=<library> Rscript check.R . > R_<version>.csv      # once per mirt build
Rscript compare.R . 1.49 dev fix                          # base R
git -C <mirt checkout at 53e56d8> apply proposed.patch    # then R CMD INSTALL
```

`proposed.patch` contains context lines of mirt (GPL >= 3, Phil Chalmers and contributors). A submission needs the owner's approval, and any
disclosure rule that applies to contributions at that time must be followed.
