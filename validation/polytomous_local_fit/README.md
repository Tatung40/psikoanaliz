# Local dependence and item fit for polytomous models: numerical validation

Code: `core/local_fit_statistics.py` (statistics), `core/local_fit_models.py` (calibration), `core/local_fit_polytomous.py` (tables and refusals), `ui/local_fit_view.py` (page).

This record covers numerical equivalence only. It says nothing about Type I error, power or the validity of an inference. No certification status changes.

## Applicability

| Model | Q3, adjusted Q3 | LD-X², LD-G², V | S-X² |
|---|---|---|---|
| GRM, PCM, GPCM, RSM | yes | yes, V with a sign | yes, complete responses |
| NRM | no: the residual needs category scores | yes, V without a sign | no: the total score depends on the category codes |
| 1PL to 4PL | existing binary engine, unchanged | new on this page | existing binary engine, unchanged |

The refusal of S-X² for the NRM is not a missing feature. When two category codes are exchanged, the fit of the model and LD-X² stay the same (difference ≤ 6.2e-15), but `itemfit(S_X2)` of R mirt changes, for example from 32.6 to 24.6 for the second item of `NRM_skewed`.

## Definitions

- **LD-X², LD-G²** (Chen & Thissen, 1997): observed against model-implied two-way table over the persons who answered both items, df = (K1 − 1)(K2 − 1). Their chi-square distribution is an approximation, because the parameters come from all items.
- **V** = sqrt(X² / (N min(K1 − 1, K2 − 1))). For ordered categories it has the sign of the difference between the observed and the expected Goodman–Kruskal gamma.
- **S-X²** (Orlando & Thissen, 2000; Kang & Chen, 2008, 2011): df = cells − score groups − parameters of the item response function. That number is K for all four ordered models: slope and K − 1 intercepts (GRM, GPCM), or K − 1 steps and the latent standard deviation (PCM, RSM). Cells are pooled in the order of R mirt, minimum expected frequency 1.
- **LD p-value**: given only when no expected frequency is below 1 and at most 20 % are below 5 (Cochran, 1954).
- **PCM, RSM**: slope 1 and free latent variance (R mirt `Rasch` and `rsm`). The PCM page of the application fixes the variance and is a different parameterization.
- **Missing responses**: they are left out of the likelihood (missing at random). Q3 and LD use the persons who answered both items. S-X² needs complete responses; the user can ask for the persons without missing responses, which assumes that responses are missing completely at random.

## Data

`fixtures.py` makes 32 data sets from fixed seeds: each model with 2 to 5 categories per item (the RSM needs equal numbers), a test of four items, strongly skewed categories, 15 % missing responses, a dependent pair, and slopes of 2.5 to 4; GRM and GPCM also with 30 items and 2000 persons.

## Largest differences

*Same parameters*: R mirt evaluates the statistics at the parameters of the application. *Calibrated*: R mirt estimates the parameters itself (EM, tolerance 1e-9). X² and G² are relative differences where the value is above 1. The table gives the larger value of R mirt 1.48 and 1.49 (R 4.3.3); all values are in `EVIDENCE_mirt_1_48.json` and `EVIDENCE_mirt_1_49.json`.

| Model | Same parameters: LD-X² | LD-G² | Q3 | S-X² | df | p | Calibrated: LD-X² | Q3 | S-X² |
|---|---|---|---|---|---|---|---|---|---|
| GRM | 1.0e-14 | 4.7e-13 | 2.8e-16 | 2.2e-15 | 0 | 4.2e-15 | 4.9e-07 | 4.9e-08 | 6.0e-08 |
| PCM | 2.7e-15 | 2.1e-13 | 1.7e-16 | 3.4e-15 | 0 | 1.9e-15 | 1.2e-04 | 3.1e-06 | 1.8e-05 |
| GPCM | 1.0e-14 | 6.8e-13 | 3.3e-16 | 1.2e-15 | 0 | 5.6e-15 | 3.0e-07 | 2.6e-08 | 9.7e-08 |
| RSM | 2.3e-15 | 2.1e-14 | 2.5e-16 | 9.6e-16 | 0 | 2.4e-15 | 2.8e-05 | 2.2e-06 | 1.0e-05 |
| NRM | 4.0e-15 | 1.4e-13 | — | — | 0 | 1.2e-15 | 7.1e-13 (base R, below) | — | — |

The values below are in `EVIDENCE_other_references.json`, except those of base R at the same parameters, which are in the two files above.

Base R without any package: LD-X², LD-G², df, p, V, EAP, Q3 and the expected S-X² frequencies agree within 2.5e-12 (G² relative, others absolute or relative as above); the WLE agrees within 2.3e-07, limited by the numerical derivatives in the R code.

`multiprecision.py` enumerates every response pattern of a four-item test with extreme parameters in 50-digit arithmetic. Largest relative error of the category probabilities, pair tables and conditional S-X² proportions: 1.2e-12 (GRM), 1.1e-14 or less (other models).

`binary.R` checks the LD statistics of the 1PL, 2PL, 3PL and 4PL: difference ≤ 2.0e-13.

## Discrepancies and their causes

1. **NRM, calibrated by R mirt.** Its log-likelihood is lower than that of the application by up to 39.9, and the EM often stops without convergence. R mirt writes the category slopes as `a1 * ak` with `ak = 0` for the first and `K − 1` for the last category; this has no finite solution when these two slopes are nearly equal. R mirt itself finds the higher log-likelihood at the parameters of the application. `nominal.R` calibrates the model in base R with the unrestricted form: log-likelihood within 1.8e-12, LD statistics within 7.1e-13 for all six data sets. The application is not changed.
2. **RSM, df.** For the items after the first, R mirt counts K − 1 shared steps, the item location and the latent variance, K + 1 in all. The steps and the location enter the response function only through K − 1 sums, so one is counted twice, and the result depends on which item has the fixed location. The application subtracts K for every item; its df is one higher there. S-X² itself is equal.
3. **RSM_skewed, calibrated.** One item is pooled differently because one expected frequency is 0.99999985 in the application and 1.000002 in R mirt; the limit is 1. At equal parameters the cells are identical.
4. **R mirt 1.49, log-likelihood of PCM and RSM.** At equal parameters 1.49 reports a log-likelihood that differs by up to 6.8e-4 from 1.48. An integral with 2001 nodes agrees with the application and 1.48 within 4.8e-7. The statistics of both versions are equal.
5. **Found in the application during this work.** When two score groups with one person each followed each other, the first person was lost in the pooling. The comparison of `GRM_skewed` showed it; it is corrected, and a permanent test counts the persons.
6. **Pooling order of R mirt.** `collapseCells` marks the rows that need pooling before it removes the rows with one person and does not shift the marks. The application follows this order, so that results can be compared. It changes which neighbours are joined; every cell remains a union of cells of the same item.

## Limits

- The chi-square distributions of LD-X², LD-G² and S-X² are approximations. The page gives no verdict and no cut-off.
- The analysis is refused, with the reason, when a category between the lowest and the highest was never chosen, when an item has no variation, when the RSM gets unequal numbers of categories, or when the maximum likelihood solution does not exist or is not unique.

## Run

```
python validation/polytomous_local_fit/fixtures.py OUT/cases
Rscript validation/polytomous_local_fit/reference.R LIBRARY OUT/cases/NAME.json OUT/r/NAME.json
python validation/polytomous_local_fit/compare.py OUT/cases OUT/r REPORT.json
Rscript validation/polytomous_local_fit/nominal.R OUT/cases OUT/nominal.json
python validation/polytomous_local_fit/multiprecision.py
```

Run from the repository root with `PYTHONPATH=.`. LIBRARY is the R library with the version of mirt to test. `reference_values.json` holds the R values that `tests/test_local_fit_polytomous.py` reads.
