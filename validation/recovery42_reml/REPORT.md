# Restricted likelihood for crossed random effects

Base ca41df9c52996041b43a52d345e09cf8131868ac. Isolated numerical candidate for h699:25bc2f18d4bcd90ac4d1. No original promotion. Run `node validation/recovery42_reml/check.cjs` from a checkout with base history. The audit function ran in V8 using GitHub files pinned to this base. The Node file-loading wrapper was syntax checked only. No participant data are emitted.

## Exact reduction

Assume aligned dimensions, one vector intercept, independent Gaussian person, facet and residual vectors with covariance U, F, E. On the complete n by j rectangle the residual contrasts decompose into three orthogonal event subspaces. Their dimension-space covariances are E+jU, E+nF and E with multiplicities n−1, j−1 and (n−1)(j−1). This requires no simultaneous diagonalization of U and F. For each stratum with cross-product T and multiplicity h the restricted objective is h log det A + tr(A⁻¹T). In precision coordinates this is strictly convex and has unique optimum A=T/h when T is positive definite. Invert the linear map only if all recovered components are positive definite. Otherwise refuse. This proves the interior REML optimum on this fixture without substituting moment estimates in general.

For missing scalar coordinates M, let P be full-grid residual precision, with the intercept subspace removed. Put zero placeholders at M in y. Integrating over the unknown coordinates completes the square and adds log det P_MM − (Py)_Mᵀ P_MM⁻¹ (Py)_M to the full negative twice restricted log likelihood, also subtracting |M| log(2π). This is exact marginalization with fixed-effect rank preserved. The placeholders cancel. Use only the three small Cholesky factors and one missing-coordinate factor. With missing data the independent stratum optimum is invalid. The candidate evaluates the corrected objective, with no claim of an unbalanced optimizer.

## Executed evidence

Archived run 42323674735, validation/gtheory_advanced/evidence.json. Unchanged two-dimensional balanced input, 8 persons by 4 items. All three components pass Cholesky. Universe matrix [[38.97,21],[21,29.97]]. Maximum absolute discrepancy across all entries against R polarization of scalar ANOVAs was 9.77e−15. This checks sufficient statistics independently. R did not run a multivariate REML optimizer. Direct dense restricted likelihood agrees within 4.41e−13.

On the original incomplete standardized scalar mapping5 fixture the complete solution refused. At the independently archived lme4 variance point the three-coordinate correction agrees with the R restricted log likelihood within 7.11e−15. Dense observed likelihood agrees too. No joint unbalanced multivariate reference, boundary solver or general-design validation exists here.

Five alternating batches of 100 complete likelihood evaluations in V8 after setup gave median 558 ms dense versus 2 ms reduced. Millisecond resolution limits precision. Dense uses this script's unoptimized JS Cholesky. This measures a kernel only. No application speedup inferred. Historical CPU unmetered. No new R, fits by iterative optimization or simulation.

## Original scope triage

All 42 current keys and statuses matched RECOVERY42_BOUNDED_PASS.json across 699 unique IDs. Only the REML candidate had an executable independent cross-check and a defined objective within this pass. No positive certified yield was established for any group.

- Two MNRM3D cells retain the N350 active bound and N1050 failed score 0.000624523 versus 0.00001. Faster integration cannot remove the interior requirement. No global impossibility claim.
- Four partial 4PL ML cells lack matched independent calibration and full 48-coordinate information. MAP curvature cannot supply these. The closed route was preserved.
- Two nominal score cells still lack the identified label-invariant null and R statistic. No G2 substitution.
- Two other general G-Theory targets lack the requisite general PRMSE and VAR definitions. Prior conditional PRMSE remains restricted.
- The 31 dependent Wald outputs remain blocked by their original parents and were excluded from new inference work.

The original inventory, thresholds and production code are untouched.
