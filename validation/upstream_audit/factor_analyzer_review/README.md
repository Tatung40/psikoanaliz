# factor_analyzer • independent verification

[Seven reproductions and proofs](../factor_analyzer/README.md) · [Prior CI](https://github.com/Tatung40/psikoanaliz/actions/runs/49054763103) · [Targeted local transcript](results.txt) · [R control](reference.R) · [Python](review.py) · [Constraint probes](more.py)

Scope supersedes any wider patch claims in the earlier evidence. The green run covers 48f47b9 only. This supplement compares that commit’s ordered diffs 01–09 with the [independent diff](https://github.com/Tatung40/psikoanaliz/blob/4dda1b3d0961cc9e83d8c9c098d6b6ad827e17b1/audits/factor_analyzer/corrections.diff) applied separately to [de933d2](https://github.com/EducationalTestingService/factor_analyzer/tree/de933d26808039d965c117874c67260ec5149690). All expected files remained unchanged. Use the [pinned environment](../../../.github/workflows/factor-analyzer-evidence.yml), fetch both commits in a full clone and run `bash validation/upstream_audit/factor_analyzer_review/run.sh`. The line tracer reads the first projected trial without modifying it. Printed errors are maxima of absolute differences. AIC-inferred counts include profiled means.

## Reportable behavior

|Source on main|Minimal observed failure|Narrow correction supported by evidence|
|---|---|---|
|CFA 622|Positive log L clipped to zero|Remove the floor. Verified for the regular bounded rescaling example.|
|CFA 614–615,769|Indefinite fitted covariance with positive determinant|Reject nonfinite objective or covariance and require Cholesky before publishing estimates. No optimizer recovery claim.|
|CFA 775–779|35 parameters vs 25 for test11|Count free pattern, residual variances, correlations and means on identified regular models. Subtract fixed loadings and residuals.|
|FA 703–710|Stale Φ after sorting|Permute both axes. Structure and scores already agree with R in the test.|
|CFA 1105–1113|Fixed loading receives SE and changes other SEs|Remove exact loading/residual equalities before inversion. Validate against fixed-loading lavaan.|
|CFA 696|Refit keeps prior inferred N|Recompute after deletion, retain explicit N. The separate fitted n_obs_ attribute changes inferred-N readback.|
|CFA 1108–1113|Finite SEs in two-indicator underidentified model|Reject deficient free derivative rank. This is a guard for detected deficiencies only.|
|CFA 740–749|tol=1e−12 absent from minimize call|Forward tol unchanged. This controls SciPy stopping criteria, without guaranteeing stationarity.|

## Restrictions established by counterexamples

1. With the first loading fixed at .8, k is 11 in lavaan and 48f47b9, 12 in 4dda1b3 and 13 upstream. Fixing latent variances at 1 and covariance at .2 makes k=24 in lavaan. Both candidate patches still use 25. Do not generalize either correction to all latent constraints.
2. Vary the first uniqueness across .0049, .005 and .0051 with lower bound .005. The independent patch reports SE 0, .07844 and .07844. A true boundary has a nondegenerate one-sided limit in regular single-constraint settings. For normal Z with SD σ, Var(max(0,Z))=σ²(1/2−1/(2π)). A conditional fixed-face SE cannot stand in for that uncertainty.
3. On the three-indicator correlation matrix with off-diagonals .3,.3,.001 the first Fisher direction has gᵀd=−1.41875. Clipping gives +.02538. Backtracking shortens this trial. No accepted uphill step is asserted. Separately, with all correlations .4 and all loadings ≤0, zero loadings give KKT residual 0 and log L −1277.045. Loadings −√.4 and residuals .6 reproduce S exactly and give −1211.965. These are stationary-point and optimality distinctions.
4. Raw variance bounds 4,4 and covariance .8 imply correlation .2. The independent solver warns and returns .8, reducing log L by about 102.37.
5. That solver changes max_iter 200→1000, interprets tol as a decrement threshold, and ignores a later explicit N=711 after an inferred fit. Its raw DataFrame fit reorders by names but transform remains positional.
6. The test11 discrepancy concerns one score near zero. Patched −.000148782, lavaan Bartlett −.000149206, fixture −.000167390. GPArotation confirms the gamma fixture is unrotated and the equamax fixture uses κ=0. Changing the documented κ default breaks compatibility. These are three distinct findings.
7. All fixed covariance-structure coordinates can trigger an empty rank reduction. On a ridge with correlations 0,0,.3, loadings (0,r,.3/r) and uniquenesses 1−λ² reproduce the same covariance for .3<r<1. Both patches return large finite SEs near this ridge. General identification and optimizer recovery remain open.

## Existing reports

Hold [#46](https://github.com/EducationalTestingService/factor_analyzer/issues/46), [#90](https://github.com/EducationalTestingService/factor_analyzer/issues/90), [#146](https://github.com/EducationalTestingService/factor_analyzer/issues/146), [#150](https://github.com/EducationalTestingService/factor_analyzer/pull/150) and [#151](https://github.com/EducationalTestingService/factor_analyzer/issues/151). Using the independent exact-moment input, changing only communalities to the row dot product of pattern and structure restores ML χ² from 22.84746 and 24.22927 to 4.31313. No separate sufficiency report. The earlier [structure fix](https://github.com/EducationalTestingService/factor_analyzer/pull/51) does not reorder Φ. [#88](https://github.com/EducationalTestingService/factor_analyzer/issues/88) concerns NaN output, distinct from the finite count error.
