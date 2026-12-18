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
