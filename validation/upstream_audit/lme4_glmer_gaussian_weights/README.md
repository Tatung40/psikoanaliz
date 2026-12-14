# lme4 glmer, Gaussian family with prior weights — A and B VERIFIED

Affects CRAN 2.1-0 (cran/lme4 4370052) and HEAD d6ebca5 (2.1-1). Tested with R 4.3.3, Matrix 1.6.5, RcppEigen 0.3.4.0.0, Rcpp 1.1.2 and reformulas 0.4.4. All fits use **default `glmerControl()`** unless marked "converged". Evidence only; nothing submitted. Run `bash run.sh`; expected exit statuses are CRAN 3, HEAD 3, patched 0 (A=1, B=2). See [results/run.txt](results/run.txt).

The model is `Reaction ~ Days + (1|Subject)`, `sleepstudy`, `gaussian(link = "log")`. Identity-link Gaussian glmer is redirected to lmer, so a log link is needed to reach this code. lme4's GLMM parameterization is b = Λ(θ)u with u ~ N(0, I); prior weights act as inverse-variance weights, Var(y_i | u) = φ/w_i.

## Exact identities, approximations and what is checked
**Exact Gaussian likelihood.** Using only cases with w_i > 0 and r_i = y_i − μ_i:

−2ℓ = Σ_{w>0} [log(2πφ/w_i) + w_i r_i²/φ]

With the plug-in φ = dev/n₊ (dev = Σ w_i r_i²) this becomes n₊(log(2π·dev/n₊) + 1) − Σ_{w>0} log w_i; R's `aic()` convention adds 2. A case with w_i = 0 has infinite variance and contributes nothing, so a zero weight is exactly equivalent to deleting the case. This holds whatever approximation is applied afterwards, because the objective function itself is the same.

**Common rescaling w → c·w** describes the same model with φ' = cφ: φ'/(c·w_i) = φ/w_i. Since u ~ N(0, I) does not involve φ, the exact consequences are θ' = θ, β' = β, σ' = √c·σ, an unchanged logLik, and deviance (Σ w r²) multiplied by c.

For comparison, lmer's relative parameterization would give θ' = θ/√c. That does not apply to glmer.

**Approximations.** The Laplace approximation is not exact for a log link, and φ is lme4's moment estimator dev/(n − qEff), not the MLE. Neither affects the two identities above: both are properties of the objective, not of how it is approximated.

## A. `GaussianDist::aic` (src/glmFamily.cpp l.285–289): zero weights give −Inf
The code uses nn = `mu.size()` and `wt.log().sum()`, so one zero weight makes `aic()` = +Inf. This value enters the optimized glmer objective, not only the reported AIC.

The test sets weight 0 for the Days = 9 cases:

| | (Intercept) | Days | θ | σ | logLik |
|---|---|---|---|---|---|
| zero weights, 2.1-0 / HEAD | 5.523664 | 0.035700 | **1.000000** (start value) | 28.13380 | **−Inf** |
| cases deleted | 5.525200 | 0.035616 | 0.123674 | 28.27598 | −794.3445 |
| zero weights, patched | 5.525200 | 0.035616 | 0.123674 | 28.27598 | −794.3445 |

The patched result equals the deleted-cases fit to 1e-6 relative, using default controls. The patched `resp$aic()` equals the exact-likelihood reference 1524.371482609 to 1e-9 relative. Base R's `gaussian()$aic` has the same form, but in `glm()` it only affects the reported AIC; in glmer it drives the estimates.

## B. `profilePhi()` (src/external.cpp l.462): moment denominator Σw instead of n₊
With φ = resDev/(Σw − qEff), rescaling w → c·w leaves φ unchanged instead of multiplying it by c, so the fit is no longer invariant. With w = 1 + Days mod 3 and c = 10:

| default controls | θ | σ | logLik |
|---|---|---|---|
| w, HEAD | 0.1299991 | 27.0793 | −895.6719 |
| 10w, HEAD | **0.1341848** | **26.3647** (expected 85.632) | **−917.0278** |
| w, patched | 0.1298048 | 38.4554 | −889.5120 |
| 10w, patched | 0.1298053 | 121.6026 (expected 121.6067) | −889.5125 |

- HEAD's φ is 733.29; the reference resDev/(n₊ − qEff) with n₊ = 180, qEff = 19 is 1471.40.
- **Converged** (`maxPhiIter = 5000`): the patched φ equals the reference to 1e-8, and invariance holds to 1e-7. HEAD stays wrong even when converged (φ 733.42 vs 1471.40).
- **Under default controls**, the patched invariance holds only to about 3e-5 for σ and 3e-6 for θ. The cause is separate: φ is updated with a 0.1 step in log φ starting from φ = 1, so maxPhiIter = 100 stops before convergence when |log φ| is large. This truncation depends on the scale of the response even with unit weights. It is an observation, not one of the two reported defects.

Patch [B](B-profilePhi-denominator.diff) uses n₊ for the Gaussian family only. Gamma and inverse Gaussian keep Σw, matching their `aic()` conventions, which follow R's own `Gamma()$aic` and `inverse.gaussian()$aic`. One related point is not changed: qEff is the rank of [X, Z] over all rows, including zero-weight rows.

## Unchanged outputs and tests
[lme4_unchanged.R](lme4_unchanged.R) compares HEAD with the patched version: `fixef`, `theta`, `sigma`, `logLik`, `deviance`, `vcov` and `ranef` are `identical()` for:
- Gaussian (log link) with unit weights;
- Gamma with unit and non-unit weights;
- inverse Gaussian with non-unit weights;
- binomial (cbpp);
- weighted lmer and lmer fitted by ML.

Upstream `test-weights.R` (36), `test-glmer.R` (35) and `test-gamma_glmm_bias.R` (7) pass on both.

## Duplicates
- #880 and PR #1024 fixed zero weights in **lmer**. #1024 states that GLMMs "already treat a zero weight as a dropped row", but checked that only for binomial; A shows it does not hold for the free-dispersion Gaussian glmer.
- #578 concerns nlmer weights.

No duplicate found for A or B.
