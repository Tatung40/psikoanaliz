# Cross-audit of linking, equating and generalizability theory

Independent recalculation of the combined state of PR 340, 342 and 341. The scripts use base R, R equate 2.0.9, lme4 2.1-0 and dense linear algebra. They do not call the audited formulas for their reference values.

## Corrected defects

| Defect | Counterexample | Before | After |
|---|---|---|---|
| Haebara / Stocking–Lord used one starting point and could stop in a degenerate local minimum, reported as converged | GPCM, three anchors, exact solution A = 0.6, B = 3 | A = 0.00096, B = 0.0048, criterion 2.62 | A = 0.6, B = 3, criterion < 1e-15 |
| Kernel equating inverted a probability that had underflowed to 0 and returned the edge of the search interval | 51-point scale, scores observed between 38 and 48 | −1000 for X = 0 | −1.6467396440 (500-digit reference −1.6467396440) |
| Uniform kernel has bounded support, so scores outside it have no unique equivalent | same data | −1000 | refused with an explanation |
| Uniform kernel: G is constant across scores that were not observed, so the inverse at that level is not unique (found after the merge of PR 343) | identical forms, observed scores 0 and 10 only | 5 for every score from 1 to 9; with four observed scores on a 0–20 scale, 3.62 for 1–4 | refused with an explanation |
| NEAT mean equating used slope 1 while EG and CB here, and R equate for EG and NEAT, use the ratio of score ranges | X 0–40, Y 0–25, target group P | up to 8.05 points from R equate | 1.8e-12 |
| Eight refusals of the ML linking page lost their English text; one home-page card kept the former Turkish term | | Turkish text on the English page | corrected |
| Upload refusals of the linking and equating pages were English in both languages and often named only a column | 3PL table without c | “3PL: c” | full sentence in the selected language; the acceptance rules are unchanged |

Frequency of the first defect: 55 of 264 GPCM Haebara cases with 3 to 6 anchors and B of 3 or more. After the correction 0 of 150. The registered start is kept. Another start is used only when a moment solution already has a smaller criterion, which proves that the first minimum is not the smallest. The 24 archived links stay bit-identical. A global optimum is not claimed.

`core/equating_ctt.py` is pinned by interval evidence and was not edited. The NEAT rule is applied in `ui.equating_view.neat_mean`, which is recorded for replay.

## Archived package comparisons that did not pass

`disputes.R` recomputes each one. The recorded results are unchanged.

| Comparison | Finding | Class |
|---|---|---|
| 1PL and PCM true- and observed-score equating, Stocking–Lord (four values, 0.10 to 0.15) | plink reports A = 1.0536 and 0.9742 but keeps the slopes at 1. A table with slope 1 and b* = Ab + B equals the package table to 5e-7; the consistent slope 1/A differs by 0.15 and 0.11. The module fixes A = 1 for these models | Reference inconsistency and different estimand |
| EG equipercentile, log-linear degree 3 (2.5e-9) | `glm` stops at epsilon 1e-8. The archived row with 1e-12 agrees to 5e-14, and fitted frequencies with 1e-14 agree to 1e-13 | Numerical limitation of the reference |
| Four 1PL simultaneous results (0.0017 to 0.0041) | nlminb reports non-convergence. A separate base R optimisation of the same objective returns the module's constants to 1e-8 with a smaller objective | Reference did not converge |
| Six circle-arc rows | covered by the separate archived reference | Matched elsewhere |
| Three likelihood rows | need the item covariance matrix, which the fixtures do not have | Missing evidence |
| CB equipercentile, NRM default weights | not offered or a different weight definition | Descriptive only |

## Further differences from R equate on new data

`classical.py` and `classical.R`: 183 results, unequal group sizes and score ranges. All 154 results without one of these three causes agree to 1.8e-12.

* Frequency estimation and Braun–Holland: the package applies the synthetic weight to counts. With unequal groups its effective weight is w N1 / (w N1 + (1 − w) N2). At that weight both agree to 1.2e-14. The module follows the published definition.
* Highest score with zero frequency on a longer X form: the package returns the X score, which lies outside the Y scale. The module returns the upper limit of Y.
* Counterbalanced mean equating with unequal score ranges: the package reads the range of Y from the X margin of the second table, so its slope is 1. The module uses the range ratio, as for EG, and now says so. Equal ranges agree, and linear equating agrees to 1.8e-15.
* Chained equipercentile, 7e-9: the package rounds percentile ranks to 10 decimals.

## True-score inverse

Random forms, 60-digit bisection, slopes from 0.05: relative error of θ at most 2.6e-15, of the equivalent score at most 6.4e-15, for 3PL, 4PL, GRM, GPCM, RSM and mixed forms. The set of attainable scores is exact. Identical forms return the same score to 1.3e-14. The two 4PL roots are 75.8987636827 and −75.8987636830.

## Observed scores and standard errors

* Observed-score equating of five forms (3PL, 4PL, GRM, GPCM, mixed), written from the definition: score distributions agree to 1.4e-16, equivalents to 1.6e-9. The difference comes from percentile ranks rounded to 10 decimals, as in R equate.
* `link_se.py`: delta-method standard errors of A and B for the 2PL, 3PL, GRM and GPCM example packets, Haebara and Stocking–Lord. All eight pairs agree to 1.7e-4 relative.
* Kernel equating depends slightly on the processor. The bandwidth is the minimum of a flat penalty, and rounding moves it by about 3e-8. In the 51-point example above, dy/dh reaches 67 far outside the observed scores, so the score for X = 0 is −1.64673964 with the SkylakeX kernels of OpenBLAS and −1.64673801 with the Haswell kernels. Within the observed scores, rounding noise in the penalty moved the results by at most 2e-8. The first version of the regression test compared the full calculation with a reference for one processor at 1e-6 and failed in CI (job 162561907506). The solver is now tested at fixed bandwidths at 1e-9, and the full calculation at 1e-4.

## Uniform kernel at interior gaps

* Let F and G be constant on gaps at the same level u. Every point of the gap of G solves G(y) = u. For observed scores 0 and 10 this is the interval from 0.508 to 9.492.
* An inverse that depends only on u sends the whole gap of F to one point. Identical forms would then not map to themselves. This also holds for the midpoint rule of Kolen and Brennan (2014), so no rule is adopted and the analysis is refused, as for scores outside the observed range.
* The packages do not agree on a value. kequate 1.6.4 returns 4.69 with `eqinv` and 5 with `eqinvCE`, because the two search intervals differ. R equate 2.0.9, which has no shrinkage, returns 9.5.
* Scores at the level of a gap in X only, or of a gap in Y at another level, have one equivalent and are computed as before.
* `uniform_plateau.py` and `uniform_plateau.R`: 1500 random pairs of forms with gaps. Base R from the definition, with levels compared as integers, refuses the same 869 and agrees on the other 631 to 7e-14.
* Gaussian and logistic results are unchanged. They have an open numerical limit in the same situation: G is strictly increasing, but over a wide gap its change is lost in rounding. For identical forms the largest error of the Gaussian kernel is 4e-4 with 7 unobserved scores in the middle, 0.5 with 8 and 1.0 with 9. For the logistic kernel it is 1e-4 with 14, 0.016 with 19 and 2.5 with 24.

## Generalizability theory

* `projections.py`: 185 cases over all 21 designs, balanced and unbalanced, fixed, replicated, relabelled and shifted. Components, sums of squares, degrees of freedom, universe-score and error variances, Eρ² and Φ agree to 1.7e-14.
* `profile.R`: the 90, 95 and 99 percent limits of a p × i study agree between dense base R, direct lme4 and the application to 1e-4 relative. The centres are the ML estimates, not the REML estimates.
* The G-theory CI job of PR 342 (job 162509894060) installs VCA 1.5.2 and gtheoryr 0.2.0 and reports 603 component and 67 standard-error comparisons with VCA, none failed.
* Costs: 258 of 258 equal a full listing of the planned study. Fractional, zero, negative and missing counts are refused.
* `case152.R`: occasion variance 9.728984359, scores of r and i:o −2.658 and −1.068 at zero, smallest free curvature 0.00506. The original lme4 value 9.726232714 has a score of −1.4e-5 and a log-likelihood loss of 1.9e-8. The difference is a stopping limitation on a flat likelihood. The original failed comparison stays recorded. This is a local constrained maximum; a global maximum is not claimed.

No coverage claim, tolerance, archived result or certification status changes.
