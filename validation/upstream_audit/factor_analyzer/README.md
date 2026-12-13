# factor_analyzer • evidence only

Base Tatung40/psikoanaliz ca41df9c52996041b43a52d345e09cf8131868ac. Both historical 699 inventories are byte-guarded. No status promotion. SEND means a candidate for human review. No upstream action taken.

Run `bash validation/upstream_audit/factor_analyzer/run.sh` in the workflow environment. The script downloads the [0.5.1 sdist](https://pypi.org/project/factor-analyzer/0.5.1/) with SHA-256 verification, checks its module tree against tag 6a1db9f9d6cb28f2725bf902c9e447c94eb6bfba and tests [main de933d2](https://github.com/EducationalTestingService/factor_analyzer/tree/de933d26808039d965c117874c67260ec5149690). It applies numbered diffs in order in a temporary copy. 05 extends 03, 07 follows 05–06. 08 is an upstream control. 09 forwards the existing tolerance. No fixture edits.

[Python reproductions](check.py) · [Independent R](ref.R) · [R transcript](results/R.txt) · [Release](results/release.txt) · [Main](results/main.txt) · [Patched](results/patched.txt) · [Suite](results/suites.txt)

## Seven new-report candidates

C means [confirmatory_factor_analyzer.py](https://github.com/EducationalTestingService/factor_analyzer/blob/de933d26808039d965c117874c67260ec5149690/factor_analyzer/confirmatory_factor_analyzer.py). F means [factor_analyzer.py](https://github.com/EducationalTestingService/factor_analyzer/blob/de933d26808039d965c117874c67260ec5149690/factor_analyzer/factor_analyzer.py). All line numbers are pre-patch. X is tests/data/test11.csv, Z its first four columns with one unit-variance factor. Y is test03.csv. Identical observations on both versions.

|Patch and source|Executed counterexample and consequence|Correction and retest|Decision|
|---|---|---|---|
|01 C622|Z/10, residuals ≥.005. log L 0 vs +3084.557820. Max implied covariance error 1.03013.|Remove NLL floor. Covariance error 5.31e−7.|Critical SEND|
|02 C614–615,769|Z with V4=V3+.1 V4. Sample min eigenvalue .005422. Fitted eigenvalues −3.249, −1.401, 4.315, 15.534. Finite log L and no convergence warning. Exact duplication also fails.|Require finite result and Cholesky before accepting. Both rejected.|Critical SEND|
|03 C775–779|X, two disjoint groups of four. k=35 vs 25. AIC +20 and BIC +69.078.|Count independent dimensions. Both errors below .000024.|High SEND|
|04 F703–710|Y MINRES 3 oblimin. Φ12=.05697 vs .46994. Structure and scores already correct.|Permute both axes. Max error 2.23e−16.|High SEND|
|05 C973,1105–1113|Z with λ1 fixed at .8 by equal bounds. SE .06503 vs 0. Residual 1 SE .10072 vs .07826.|Drop fixed loading/residual columns before inversion and count. Max SE error 8.09e−7.|High SEND|
|06 C696|Fit Z, then drop final 500 rows via NaN in V1 and refit same estimator. Inferred N remains 1000. SE1 .06775 vs .09581.|Recompute fitted N after deletion. Matches fresh fit. Max SE error 5.34e−7.|High SEND|
|07 C1105–1113|Only V1,V2. SEs 7.30M and 3.63M on recorded build. lavaan df −1 and NA SEs.|Reject deficient derivative rank before inversion and remove absolute-value masking.|High SEND|

### Proofs and limits

1. Normal NLL is N/2 times [p log(2π) + log det Σ + tr(SΣ⁻¹)]. Rescaling by c shifts it by Np log|c|. A zero floor destroys the optimum whenever the loss is negative.
2. Two negative eigenvalues preserve determinant sign. A Gaussian covariance requires positive definiteness. The small guard rejects the returned invalid solution. It does not constrain every trial or guarantee recovery, residual admissibility or latent definiteness.
3. Unit latent variances leave q(q−1)/2 correlations. Raw-data means contribute p, diagonal residuals p and the free pattern m. Thus k=m+2p+q(q−1)/2. Here 8+16+1=25. Each excess dimension adds 2 or log N. This derivation assumes local identification and an interior regular model.
4. For signed permutation Q, (ΛQ)(QᵀΦQ)=ΛΦQ. Sorting only Λ and the structure breaks the public Φ labels. Scores solve Rw=structure, so the tested score error remains 5.11e−15.
5. If A embeds independent coordinates, restricted information is AᵀIA. The reported covariance is A(AᵀIA)⁻¹Aᵀ/N. Zeroing an SE after inversion leaves other SEs wrong. The patch covers equal loading and residual bounds only. Active inequalities and transformed latent constraints need separate inference.
6. Holding per-case information fixed, SE scales as N⁻¹ᐟ². Stale N halves the variance. Patch 06 keeps the constructor parameter unchanged for cloning. Read inferred size through n_obs_ after fit. Existing code reading inferred n_obs needs migration.
7. With two indicators, four covariance parameters map into three moments. The derivative has a null direction, hence so does expected information. Numerical inversion can return finite artifacts or fail across builds. A local rank test cannot establish global identification.

## Solver decision

**Prefer the small correction on the tested domain.** The supplied independent summary corroborates 01–04. The original Fisher-scoring implementation was unavailable. Attribution, exact equivalence and API certification of that implementation remain HOLD.

[Independent diagnostic](fisher.py) whitens covariance derivatives with C Cᵀ=Σ. With columns vec(C⁻¹ΣⱼC⁻ᵀ) in A and b=vec(C⁻¹SC⁻ᵀ−I), the score is Aᵀb/2 and expected information AᵀA/2 per case. Bounded least squares gives the Fisher step. Backtracking enforces descent. The script checks projected score below 1e−7, rank, Cholesky, fixed loading and iteration exhaustion. [Results](results/fisher.txt) show 10, 6 and 8 steps for scaled, fixed and constrained near-duplicate fits. Absolute lavaan log-likelihood errors below 3.3e−11. One factor only. The fixed case has an inactive positivity guard, with all residuals above .89.

The unconstrained near-duplicate lavaan solution has residual −.119985 and is inadmissible. Both engines with .005 residual floors instead reach log L −3918.112502. The existing SciPy path ignored tol at C741–748 and missed the original .0002 parameter threshold by returning max error .000545. [Original failure](history/bound-failure.txt) retained. Forwarding tol=1e−12 reduces error to .00000421. No optimizer replacement required on this case. Raw/covariance input, clone, transform shape, equal bounds and max_iter=1 warning exercised. Convergence warning behavior persists. No universal convergence claim.

## Existing upstream work • HOLD

- [#46](https://github.com/EducationalTestingService/factor_analyzer/issues/46) addressed the gamma exception. Nonzero gamma still replaces X by a constant. On identical unrotated L, γ=.5 and −1 yield aligned pattern errors .67627 and .45321. Correcting X to X−γ mean_rows(X) agrees with GPArotation. [Historical test failure](results/gamma.txt) remains 15.22% vs >95%. The runner isolates this conflict and checks that it still fails. The earlier exploratory replacement of the fixture is excluded from all acceptance evidence.
- [#90](https://github.com/EducationalTestingService/factor_analyzer/issues/90) documented κ convention. GPArotation cfT agrees at κ=0 and 3/24 within 2.2e−15.
- [#146](https://github.com/EducationalTestingService/factor_analyzer/issues/146) positional DataFrames confirmed. Swapping V1/V5 changes fitted input covariance by .58704 and transformed scores by 3.59835. Reorder at both calls.
- [PR #150](https://github.com/EducationalTestingService/factor_analyzer/pull/150) and [#151](https://github.com/EducationalTestingService/factor_analyzer/issues/151) cover oblique communalities. F1011–1017 evaluates ML sufficiency at ψ=1−h². Each h² is the row dot product of pattern and structure. Replacing only get_communalities on the fitted object restores both statistics below. This isolates mediation independently of patch 04. No separate report.
- [PR #51](https://github.com/EducationalTestingService/factor_analyzer/pull/51) reordered structure, leaving Φ unresolved. [#88](https://github.com/EducationalTestingService/factor_analyzer/issues/88) concerns NaNs, distinct from finite excess penalties.

|Y, three-factor ML, df 33|Original χ²|Original p|Corrected χ² and p|
|---|---:|---:|---|
|None / varimax|34.72410|.385731|34.72410, .385731|
|Oblimin|44.20547|.092028|34.72410, .385731|
|Promax|42.28442|.129065|34.72410, .385731|

### Reading the evidence

Normal ML uses S with divisor N, profiled means, unit latent variances and expected information. No observed Hessian equivalence assumed. CFA transcript columns are label, N, signed differences [log L,AIC,BIC], maximum covariance and SE errors, and first loading SE in Python and R. Raw R arrays contain log L/AIC/BIC, column-major fitted covariance, loading SEs and residual SEs. Bounded output contains log L, loadings and residuals. The rotation input L is shared to isolate rotation from extraction. Signed permutation alignment precedes comparison. psych Thurstone scores use N rather than N−1 standardization after rescaling. R factanal supplies the ML sufficiency control. No simulated inputs.

The [shadowed import failure](history/import-shadow.txt) came from unpacking the release tag in the working directory used by an inline Python probe. The final runner isolates the tag and checks module origins. [Final gamma comparisons](results/gamma-R.txt) are separate from the frozen test failure.

### Independent reconciliation and falsification

- The independent summary corroborates clipping, indefinite covariance, parameter count and Φ ordering. The fixed-bound, stale-N and rank demonstrations stand separately. The reported 4.3131, 22.85 and 24.23 lack the original data and extraction settings. The within-fit intervention above verifies the cause on Y without claiming those numbers.
- [Equamax control](history/equamax-control.diff) changes the default only for a disposable experiment. At κ=0 the test07 expected loading matrix equals quartimax within 6.67e−16. At q/(2p)=1/23 only 47.83% pass the .1 tolerance. This independently produces [100/101](history/equamax-suite.txt), with just the equamax failure. It does not identify another implementation's full changes. Keep the documented default.
- [Infinity experiment](scale_check.py) injects a Cholesky-to-infinity barrier into the one-factor objective after removing the clamp. At Z/10, L-BFGS-B reports success despite invalid finite-difference subtraction. Log L 856.865 is dominated by a feasible 3084.558. This failure is conditional. At Z the same experiment succeeds without that warning.
- [Scale references](scales.R) refit normal ML at c=.01,.1,1,10,100 with residual floors .005c². [Independent scoring](fisher.py) converges with positive residuals and projected score below 1e−7 at all five scales. Largest absolute log-likelihood error 5.70e−7 and largest covariance error after dividing by c² 2.69e−5. The comparison uses fresh lavaan fits for every scale. No claim about unsupported multi-factor Fisher bounds or the original implementation.
- Forwarding tolerance alone leaves log-likelihood error 7.135 at c=100. A uniform rescaling experiment [broke four tests](history/global-rescale.txt). Its [diff](history/unrestricted-rescale.diff) stays excluded. The [restricted alternative](coordinates.diff) is a separate candidate after 01–09. It uses the existing optimizer only in common RMS coordinates when one factor and strictly positive residual and latent variance lower bounds guarantee admissibility. Else scale=1. For s²=tr(S)/p use S/s², divide loadings and residual bounds by s and s², restore units and add Np log s to NLL. Since Ψ is positive definite, λλᵀ+Ψ is positive definite for every trial. This is an explicitly bounded solution. It leaves the unrestricted optimizer's domain problem open. Do not impose new default bounds.

[Original coordinates](results/patched-scales.txt) · [Restricted coordinates](results/units-scales.txt) · [R transcript](results/scales-R.txt). The restricted run preserved 101/101 with maximum absolute log-likelihood error 1.46e−10 and normalized covariance error 5.39e−7. Scale rows list exponent k for c=10^k. Fisher rows also give iterations and projected score before the two errors. The experiment leaves the constructor and bounds layout intact. The inferred-N migration described above still applies.
