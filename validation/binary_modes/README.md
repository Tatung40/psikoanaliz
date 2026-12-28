# Exact person scores for 1PL, 2PL, 3PL and 4PL

Item parameters are treated as known. Nothing here is a confidence interval or evidence of coverage. Priors, objectives, the domain [-6, 6] and
all registered limits are unchanged. Item calibration is not touched. Derivations are in `core/irt_binary_modes.py`.

`reference.R` is base R only and shares no code with Python. 30 item sets, 2,352 response patterns, all 64 complete patterns per set plus
missing-response patterns: far, steep, mild, weak and floor sets, c near 0, d near 1 and the narrow range 0.45 to 0.55.

## Defects in the scores shown before

| Model | Method | Rows | Shown before | Wrong by > 0.001 | Largest error | Shown now | Wrong now | Largest difference from R |
|---|---|---|---|---|---|---|---|---|
| 1PL | MLE / MAP / WLE | 264 each | 243 / 264 / 258 | 0 / 0 / 5 | 0 / 0 / 7.8 | 243 / 264 / 252 | 0 | 1.5e-7 |
| 2PL | MLE / MAP / WLE | 440 each | 340 / 434 / 342 | 45 / 59 / 10 | 8.7 / 7.6 / 9.1 | 372 / 440 / 408 | 0 | 5.6e-7 |
| 3PL | MLE / MAP / WLE | 760 each | 515 / 756 / 676 | 14 / 0 / 36 | 6.7 / 0 / 9.0 | 504 / 760 / 709 | 0 | 3.1e-7 |
| 4PL | MLE / MAP / WLE | 888 each | 588 / 880 / 746 | 66 / 23 / 125 | 9.5 / 9.6 / 12 | 540 / 888 / 842 | 0 | 4.4e-7 |

These sets are adversarial. The counts are not a rate in ordinary data.

- **Probability floor (1e-10 in the library log-likelihood):** 99 of the 383 wrong scores, all 2PL MLE or MAP.
- **Flat likelihood:** 5 2PL MLE scores passed the stationarity limit away from the maximum. 2PL MLE and MAP cannot have a second maximum.
- **Library value correct but a higher maximum elsewhere:** the other 279, all 1PL or 2PL WLE, 3PL and 4PL.
- In 44 of the 383 the highest value is at the end of the domain, so no score is shown now.
- **MAP uncertainty:** the library curvature was off by up to 24% for steep items. It is replaced when it differs by more than 0.01%.
- **EAPsum and Rasch EAP (GH61):** no defect found on the complete patterns. A correct library score is kept bit for bit.

Refused now although R finds an interior maximum: 7 WLE rows with two equal maxima and 28 3PL/4PL MLE rows whose objective is too flat to prove one maximum.

## EAP

GH241 and GH481 disagree for 6 of the 30 sets, and the whole table was refused. Those tables are now computed by a trapezoidal rule with a proved
error bound, under the same 1e-6 limit and with the rule named in the method column. All 30 sets agree with Gauss-Legendre quadrature in R within 5e-12.

## The 54 archived WLE differences from R mirt

`validation/irt_recovery` records 54 differences, at most 1.98664, in optional 3PL cases 4 and 9. R mirt 1.48 uses the same objective, log L + log(I)/2:
on two 3PL and two 4PL sets
its score at the R values is below 1e-5, while the score of Warm's J/(2I) reaches 0.18 to 0.27. A different estimand is therefore ruled out. In cases 4, 8 and 9 there are
77 differences above 0.001, including the archived maximum. At every one the R value is a stationary point with a lower objective, by 0.0028 to 1.3.
The cause is the R optimizer stopping at a lower local maximum. The archived record is unchanged.

## The eight archived 3PL calibration refusals (not changed)

A separate trapezoidal marginal likelihood was maximised for the eight refused data sets. This is a diagnosis, not a new estimate.

| Cases | Finding |
|---|---|
| 1000x10_5, 500x15_4, 5, 7, 8 (quadrature check failed) | A finite maximum was found with steepest slope 5.0 to 9.3 and 2 to 7 guessing values at 0. GH61 misses the log-likelihood there by 5e-4 to 1e-2. The refusal is an integration error, not non-identification. |
| 1000x10_3, 500x15_0, 1 (no solution) | The likelihood still rises beyond slope 8, by 0.07 to 0.13. Slopes reach 16 to 25 (25 was the limit used). GH61 is wrong by up to 7e-2. Whether a finite maximum exists is not settled. |

GH61 stays the registered rule and all eight refusals stand.

Reproduce: `Rscript reference.R FIXTURE.csv ITEMS.csv MODES.csv`, then `pytest tests/test_binary_modes.py`.
