# flexpyirt 0.3.0 scientific audit

**Four SEND findings.** No reports filed. This directory contains evidence only. Patches are proposals against [main and v0.3.0](https://github.com/takuizum/flexpyirt/tree/ede8d8df756cc527ae3d6aab14f8021b34acd1db). Their Python package trees match the PyPI wheel (SHA256 ef249b49386cccf50e990c23e53f2b49c8852284a24f613d2c468d83ac0857b7). The three affected modules also match develop at 8c7c33b7679c39dea171965649a8599367ce5da8.

Read [before and after](results/cases.txt), [independent R results](results/reference.txt), [existing regressions](results/upstream.txt) and [information checks](results/information.txt). Locations below are relative to src/flexpyirt in the pinned original. SEND means eligible for maintainer review.

## 1. High · DIF can test a nonnested null

[_dif.py lines 106–119 and 264–269](https://github.com/takuizum/flexpyirt/blob/ede8d8df756cc527ae3d6aab14f8021b34acd1db/src/flexpyirt/_dif.py#L106) · [group.py](group.py) · [01](patches/01-dif.diff)

Two Rasch items i,j with fixed standard normal latent distributions in groups A,B,C. Pattern counts in 00,01,10,11 order are (4,4,1,1) for A and B and (1,1,1,7) for C. Fix j in A and B at intercept zero. Tie j_C to i_C. The baseline has three free intercepts. Adding equality of i across groups implies i_A = i_B = i_C = j_C by transitivity. The null has one free intercept.

The code relabels just the tested rows, freeing j_C from i_C. The resulting two-parameter model permits values excluded by the baseline. The reported LR 10.43617 on 1 df (p=.001236) lacks its nesting justification. Merging complete free_id classes gives log likelihoods −33.71966636 and −40.93430897, LR 14.429285 on 2 df (p=.00073573). Both R calculations and an explicit nested Python fit agree. All fits converged. The nominal decision changes at .001. This checks model construction, with no claim about small-sample chi-square calibration. Scope is add, free intercepts with compatible bounds and no priors.

## 2. High · Posterior interval loses its penalty

[inference.py lines 247–256 and 353–390](https://github.com/takuizum/flexpyirt/blob/ede8d8df756cc527ae3d6aab14f8021b34acd1db/src/flexpyirt/inference.py#L384), _core.py lines 1202–1210, result.py line 1846 · [profile.py](profile.py) · [02](patches/02-prior.diff)

Two fixed unit slopes, free intercepts, three copies of each response pattern. The symmetric optimum is zero. Put a normal prior with SD 1/√(2π) on the first intercept. Its log density is exactly −πv², including the constant. Temporarily fixing that intercept removes its prior from the compiled free vector. The unrestricted objective includes it. Thus the restricted deviance is short by 2πv².

The returned 95% endpoints ±1.384804 match the no-prior control. Their posterior deviance is 15.890606 against 3.841459. Restoring the original coordinate's log prior once per trial, including the reanchoring comparison, gives ±0.679053. The reported SE .346160 already agrees with the inverse negative posterior Hessian in R. This checks the documented posterior profile, without assuming frequentist coverage or a Bayesian credible interval.

## 3. High · Finite 3PL ability reported as minus infinity

[_scoring.py lines 596–637](https://github.com/takuizum/flexpyirt/blob/ede8d8df756cc527ae3d6aab14f8021b34acd1db/src/flexpyirt/_scoring.py#L596) · [score.py](score.py) · [03](patches/03-ml.diff)

Use the upstream fixed-item helper with slopes (3,1), intercepts (−6,−2), guessing .2, upper 1 and response (1,0). For x = exp(θ−2), L = .8(.2+x³)/[(1+x³)(1+x)]. L(1)=.24 beats both limiting values .16 and 0. The derivative has the sign of −.2+2.4x²+1.2x³−x⁶. Its signs at 0,1,∞ and two sign changes in its coefficients prove exactly two positive roots. The larger is the unique global maximum.

A single EAP-start Newton search plus endpoint checks returns −∞ and NaN SE. Independent mirt trace maximization gives θ=2.346365, L=.262127, observed-curvature SE=.837843. Adding a second Newton start from the best of 81 grid points reproduces these values and retains the genuine plateau, extreme and missing-response controls. **HOLD general optimizer endorsement.** This costs extra evaluations and cannot certify arbitrary narrow modes. The documented high-SE convention does not explain this case.

## 4. Moderate · Unconverged nuisance fits silently define endpoints

inference.py lines 354–358 and 386–389 · [profile.py](profile.py) · [04 after 02](patches/04-refit.diff)

Repeat case 2 with slopes 3, no prior, zero starts, tolerance 1e−10 and max_iter=1. The base fit converges by symmetry. Restricted EM stops early. At fixed v, any suboptimal nuisance value underestimates the supremum, inflating the computed deviance for an exact top. The silent ±2.275757 endpoints have actual deviance 3.601219. Increasing the budget to 2000 gives ±2.350978, matching both R traces. The guard rejects unconverged or nonfinite refit objectives. The restricted failure is exercised. The unrestricted failure branch is precautionary. Raising RuntimeError changes failure handling and provides no optimizer recovery.

## Reference design and scope

[ref.R](ref.R) uses [pinned native kernels](native.sh) from CRAN mirt 1.48 and TAM 4.3-25. These are fresh R integrations and scalar optimizations using extracted source functions, **not full package fits**. run.sh pins all three repositories. The scale is logistic D=1 with linear predictor aθ+d, TAM category logits (0,aθ+d), mirt asymptotes in logits. For marginal fits use the identical 41 points from −6 through 6 with normalized standard normal density weights. Integrate products within patterns before summing frequency-weighted logs. Profile nuisance intercepts directly and solve for the 1 df 95% cutoff. The conditional ML score uses only mirt with no latent integration or prior. numDeriv supplies numerical Hessians. Existing mirt fixtures are separate controls.

Screened 270 GitHub issues and PRs through #283 plus 128 issue comments, README, accuracy documentation, API and tests. Related #20 concerns mirt, #25/#26 introduce sharing and DIF, #182/#195 introduce profiling, #217/#230/#231 extend refits and #256/#257 concern M-step rounding. No duplicate located. The existing bimodal ML test checks the opposite ordering where the plateau wins. No additional defect inferred from the selected Hessian, information, quadrature or missing-data controls. No exhaustive certification or conclusions about untested estimators.

## Reproduction

Linux, Python 3.12.14, R 4.5.0 with development headers, Rcpp 1.0.14, numDeriv, g++ and git. From this directory in a fresh Python environment run

```sh
python -m pip install flexpyirt==0.3.0 flexpyctt==0.1.0 jax==0.8.1 jaxlib==0.8.1 numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 pytest==9.2.0 hypothesis==6.173.2
bash run.sh
```

Original assertions preserve observed failures. Patched assertions use the independent targets. All diffs apply only in a temporary copy. Upstream tests and reference files remain unchanged. The original and patched cases, R and pytest stages were executed separately. The checkout, patch replay and R build were also checked with local repository mirrors. An initial information test collection lacked Hypothesis. The dependency is included above.
