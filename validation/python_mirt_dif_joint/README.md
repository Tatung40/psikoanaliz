# Joint multigroup LR DIF (G ≥ 3): numerical validation, not certified

`core.python_mirt_dif.analyze_joint` reuses the public Python mirt multigroup estimator, `check_fit` and `gate` from the two-group route.

## Model and identification

- The reference group is N(0,1). Every other group's latent mean and variance are free.
- Anchors are fully equal across all groups.
- For 3PL/4PL, guessing and upper asymptotes are equal in all groups and are never tested.

## Families

| Family | H1 | H0 for the studied item | df |
|---|---|---|---|
| Omnibus | slopes and intercepts free on all nonanchors | the item equal in all groups | (G−1)·(number of item slope + intercept parameters) |
| Uniform | intercepts free on nonanchors, all slopes equal | the item's intercepts equal | (G−1)·(number of intercept parameters) |
| Nonuniform | slopes and intercepts free | the item's slope equal; its intercepts stay free | (G−1)·(number of slope parameters) |

## Applicability by model

- 2PL/3PL/4PL/GRM/GPCM: all three families.
- 1PL/Rasch/PCM: Uniform only (a = 1).
- NRM: Omnibus only, because a uniform/nonuniform split has no meaning for nominal categories.
- RSM: withheld, because the public multigroup factory has no RSM.

## Contrasts and Holm

- **Omnibus:** one joint G-group LR per studied item.
- **Pairwise:** a two-group subset fit with the same anchors and specification. The pair's first group in reference order is N(0,1); the LR does not depend on this choice.
- **Holm:** applied within each model × contrast × family. For omnibus tests the family is the studied items; for pairwise tests it is studied items × pairs.

## What is withheld

p and Holm values are numerical outputs only. Decisions stay WITHHELD because there is no size, power or anchor-robustness calibration and no validated multigroup Hessian.

## Independent reference

`PROTOCOL.json` fixes the fixtures, solver settings and absolute limits before any R execution. CI runs `design.py` (Python), then `reference.R` (R 4.6.1, mirt 1.48 `multipleGroup`, constraints rebuilt independently from the archived free-parameter lists), then `check.py`.

Limits are never relaxed after execution; discrepancies are diagnosed and reported.

## Results: independent R gate

CI run 50303407000 compared the same estimands under unchanged limits (R 4.6.1). Correction: `any::mirt@1.48` is a minimum-version request in pak, so that run actually installed **mirt 1.49**. Its results stand as archived 1.49 evidence; protocol v2 pins `cran::mirt@1.48` exactly and asserts it.

| Model | Result |
|---|---|
| 2PL, GRM, GPCM, PCM | **PASS**: every converged/df/parameter/loglik/LR/latent/p/Holm check (max \|Δloglik\| ≤ 6.1e-4) |
| 1PL | **FAIL** (LR only): max \|Δloglik\| 9.0e-4, within limit, but LR exceeds the 1e-3 limit. Cause: integration scheme (Gauss–Hermite with reweighting vs equispaced nodes) |
| 3PL | **FAIL**: Python reached a higher likelihood than R in 18 fits (up to 3.2e-3). R's EM stopped up to 944 cycles earlier near the guessing boundary |
| 4PL | **FAIL**: different optima. R higher in 6 fits, Python higher in 20 fits, up to 0.061 |
| NRM | **FAIL**: R reached a higher likelihood in 2 fits (up to 0.079), so the Python NRM optimum is not reliable |

- **Rasch/PCM correction made before this run.** The R reference first estimated the Rasch reference variance. Python fixes it at 1, so the R reference was changed to fix it at 1 too, giving an identical estimand. The thresholds were not changed.
- **Holm algorithm:** matches R `p.adjust` to 5.0e-16.
- **Failing models (1PL/Rasch, 3PL, 4PL, NRM):** p and Holm values are withheld (`JOINT_R_EQUIVALENCE`). Fits and descriptive LR are kept.
- **No model is inferentially certified.**

## Protocol v2: exact mirt 1.48 (CI run 50332391353)

The limits are unchanged from v1.

- **Mapping check:** the independent evaluator reproduced every reported log-likelihood of both engines under each engine's own quadrature (to display precision).

**v1 checks on each engine's reported values:**
- 1PL, 2PL, GRM, PCM and GPCM pass every check.
- On 1.49 the 1PL failure was an LR difference only. On the exact 1.48 pin, 1PL passes: max |Δloglik| 2.9e-4.

**v2 checks under exact common likelihood** (GH-201 in each group's metric):

| Model | Result |
|---|---|
| 1PL, 2PL, GRM, PCM, GPCM | **PASS**: \|Δℓ\| ≤ 1e-6, \|ΔLR\| ≤ 2e-6 |
| 3PL | **FAIL**. Python's exact likelihood is higher in 17 fits (up to 4.2e-3; LR 6.4e-3). R's EM stops below the optimum, so this is not equivalence; R is not warm-started, by protocol |
| 4PL | **FAIL**. Different optima in both directions: R higher in 6 fits, Python higher in 15 (up to 0.062; LR 0.119). The likelihood is weakly identified with c/u near their bounds |
| NRM | **FAIL**. R's exact likelihood is higher in 2 fits (0.079). Python's exact score there is 0.23, against 7.8e-3 for R, so the Python NRM EM stops at a non-stationary point. The public API has no start-value control, so a fix would change the estimator |

**Released:** 1PL/Rasch, 2PL, GRM, PCM and GPCM.

**Withheld:** p and Holm values for 3PL, 4PL and NRM. Fits and descriptive LR are kept.
