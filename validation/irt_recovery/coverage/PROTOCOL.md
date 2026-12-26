# Masked GRM interval coverage: prospective protocol 2

Written and hashed before any draw with the seeds below.

**Question.** Do Wald 95% intervals from the joint-Newton GRM solution cover the true item slopes and thresholds in one masked design?

**Prior knowledge.** The archived study of this design (seed root 20261225, 320) failed its gates: 148 of 5,000 sets were refused and counted as uncovered. Its outcomes, including coverage among its solved sets, are known. The solver was developed on its refusals. No archived draw or outcome enters this study, and its result stays as recorded.

**Design, unchanged.** GRM, N = 500, J = 8, C = 4, theta ~ N(0,1). Item parameters: `validation/poly_recovery/manifest.json`, truth/GRM. Fixed missing mask: `default_rng(2026120502).random((500, 8)) < .05`. Categories drawn by inverse CDF, as in `native.data(2, ...)`.

**Fresh seeds.** `default_rng(SeedSequence([20261226, 324, 2941, 2, stage, rep, 0]))`. Stage 1: 20 pilot sets for cost and errors only, hits not inspected and not counted. Stage 2: rep 0 to 4999.

**Estimator, frozen.** `core.irt_masked_univariate.fit_partial(model="GRM", n_categories=4, max_iter=500, tol=1e-4, n_quadpts=61)`, solver `observed-polytomous-newton-louis-v1`, original limits (slopes .1 to 5, thresholds -6 to 6) and all original audit gates. SEs from the full observed information. No other route, no retry, no start change.

**Event.** |estimate - truth| <= 1.96 SE for each of 32 parameters. A refusal, error or missing result makes all 32 uncovered. No set is replaced.

**Blocks.** 8 slopes and 24 thresholds. One cluster per attempted set. MCSE = sd of the per-set hit share / sqrt(5000).

**Gates, unchanged, each block must pass all.** Refusals <= .01 (50 sets). MCSE <= .004. |coverage - .95| <= .02. Coverage -/+ 2.690 MCSE within [.925, .975].

**Reported without a gate.** Itemwise coverage, coverage among solved sets, misses by side, bias, mean SE against empirical SD.

**Independent R.** `validation/irt_recovery/verify.R` on rep 0, 1250, 2500 and 3750: code 0, its own interior, score and information checks, parameters and objective within .001, SE within 1e-5 + .001 of the reference, full covariance scaled by the reference SEs within .001. A failure blocks any qualifying claim.

**Execution.** Three processes, rep mod 3. No look at hits before all 5,000 are terminal. CPU cap 1,150 s for stage 2. Admission: 1.1 x pilot mean x 5000 <= 1,150 s. An interrupted campaign is incomplete and yields no claim.

**Scope.** A pass supports this design, this solver and these limits only. It changes no status by itself.
