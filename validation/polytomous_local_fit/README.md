# Local dependence and item fit for polytomous models: numerical validation

Code: `core/local_fit_statistics.py` (statistics), `core/local_fit_models.py` (calibration), `core/local_fit_polytomous.py` (tables and refusals), `ui/local_fit_view.py` (page).

This record covers numerical equivalence only. It says nothing about Type I error, power or the validity of an inference. The exceptions are item 2 under *Discrepancies* and the section *S-X² of the PCM and the RSM*; they cover only the designs named there. No certification status changes.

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
- **S-X²** (Orlando & Thissen, 2000; Kang & Chen, 2008, 2011): GRM and GPCM: df = cells − score groups − K, the slope and the K − 1 intercepts of the item. PCM and RSM: no df and no RMSEA; p comes from a conditional test and the table also gives the mean of S-X² under the model (section *S-X² of the PCM and the RSM*). Cells are pooled in the order of R mirt, minimum expected frequency 1.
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

1. **NRM, calibrated by R mirt.** Its log-likelihood is lower than that of the application by up to 39.9, and the EM often stops without convergence. R mirt writes the category slopes as `a1 * ak` with `ak = 0` for the first and `K − 1` for the last category; this has no finite solution when these two slopes are equal and is badly scaled when they are close. R mirt itself finds the higher log-likelihood at the parameters of the application. `nominal.R` calibrates the model in base R with the unrestricted form: log-likelihood within 1.8e-12, LD statistics within 7.1e-13 for all six data sets. The application is not changed.

   *Minimal example* (`nrm_calibration.R`, `EVIDENCE_nrm_calibration.txt`): four items with three categories, data without random numbers. Three equivalent, identified forms in base R (first category as reference, last category as reference, sum to zero) and ten random starting points reach the same maximum, −4178.698578137; the gradient is below 1e-13 and the curvature is positive in every direction. R mirt 1.48 and 1.49 stop at −4179.284844719 with a gradient of 7.7 and report convergence; with tolerance 1e-9 and 20000 cycles they stop at −4179.280995281 without convergence. At the base R estimates R mirt gives −4178.698578137. When the last slopes are well above the first, all programs agree. In the form `a1 * ak` the maximum of the first data set needs ak = 48.8 and −96.9 for the middle category of two items.
2. **RSM, df of S-X².** S-X² itself is equal. For the items after the first, R mirt counts K − 1 shared steps, the item location and the latent variance, K + 1 in all; the application subtracts K. `rsm_df.R` and `EVIDENCE_rsm_df.txt` (five items with four categories) show:
   - *K + 1 is one too many.* The steps and the location enter the response function only through the K − 1 sums δ + τ. The derivative of the response function in the K + 1 parameters has rank K; raising the location and lowering all steps by the same amount changes nothing. In R mirt the df of an item changes from 24 to 23 when another item becomes the reference, and it is lower than for the PCM with identical response functions, although the RSM is the more restricted model.
   - *K is itself an upper limit when parameters are shared.* With maximum likelihood estimates, the large-sample mean of S-X² is cells − score groups − used, where `used` can be calculated exactly from the information matrices. It is 3.9 to 4.1 for the GPCM, 3.1 to 3.2 for the PCM and 1.4 to 1.5 for the RSM; the count is 4 in all three. The steps of the RSM and the latent variance are estimated from all items, and one item pays only a part of them. A simulation with very large samples gives 1.50 (standard error 0.07) for the RSM.
   - *Consequence.* The p-values of S-X² are close to nominal for the GPCM but too small for the RSM and slightly too small for the PCM: in this example p < .05 occurs for a true model with probability .048 to .050 (GPCM), .059 to .061 (PCM) and .088 to .089 (RSM). With the count of R mirt it is .109 to .110 for the RSM. The size depends on the test: with three categories `used` for the RSM falls from 1.34 (four items) to 1.17 (seven items), and for the PCM from 2.22 to 2.08.
   - *Literature.* Kang and Chen (2008, p. 396) use df = K_i Z_i − m − C_i: score groups × highest item score − number of item parameters estimated − merged categories. Their example, a GPCM item with five categories, has m = 5, the K of the application. They fix the slope of the PCM and the RSM at 1 and the latent distribution at N(0, 1), so their PCM has at most K − 1 parameters per item. They describe the RSM as nested in the PCM and the PCM as nested in the GPCM, and their number of item parameters never rises in this direction. They do not state m for the RSM. The count of R mirt for the RSM, K + 1 = 6, would be larger than their m for the GPCM. The documentation of the R package irtQ 1.4.0 counts K for GRM and GPCM and K − 1 for the PCM.
   - *Comparison with their error rates* (`kang_chen_design.py`, `EVIDENCE_kang_chen_design.txt`): five items with five categories, calibrated by the application, 600 samples of 1000 and of 5000 persons. Their Table 2 gives, averaged over four sample sizes, .052 (RSM), .053 (PCM) and .049 (GPCM). The application reaches these values with m = 2 for the RSM (.053 and .055), m = 4 for the PCM (.050 and .051) and m = 5 for the GPCM (.057 and .050). With its own count, m = 5, the RSM gives .098 and .095 and the PCM .059 and .061; with the count of R mirt the RSM gives .118 and .116. The published rate for the RSM therefore does not support m = K for the RSM.
   - *Not explained.* Kang and Chen report that leaving out m changes the error rates by only .004 to .006. Here the change is about .04 for the GPCM (m = 5 against m = 0).
   - *Result.* No whole number is right for the PCM and the RSM, neither K nor K + 1, K − 1 or 1. The application therefore no longer gives a df for these two models; see the next section. `local_fit_statistics.sx2` still computes the published rule with K, so that the comparison with R mirt stays possible.
3. **RSM_skewed, calibrated.** One item is pooled differently because one expected frequency is 0.99999985 in the application and 1.000002 in R mirt; the limit is 1. At equal parameters the cells are identical.
4. **R mirt 1.49, log-likelihood of PCM and RSM.** At equal parameters 1.49 reports a log-likelihood that differs by up to 6.8e-4 from 1.48. An integral with 2001 nodes agrees with the application and 1.48 within 4.8e-7. The statistics of both versions are equal.
5. **Found in the application during this work.** When two score groups with one person each followed each other, the first person was lost in the pooling. The comparison of `GRM_skewed` showed it; it is corrected, and a permanent test counts the persons.
6. **Pooling order of R mirt.** `collapseCells` marks the rows that need pooling before it removes the rows with one person and does not shift the marks. The application follows this order, so that results can be compared. It changes which neighbours are joined; every cell remains a union of cells of the same item.

## S-X² of the PCM and the RSM

`SX2_NULL_DISTRIBUTION.md` holds the derivation of the large-sample distribution, its protocol and its failed criterion; `SX2_CONDITIONAL_TEST.md` holds the test that the application uses, with its four registrations and their results.

- With jointly estimated parameters the limit of S-X² is a weighted sum of chi-square variables. The covariance of the residuals keeps its full rank and the weights that estimation changes lie strictly between 0 and 1, so no whole-number df is exact. The latent variance has no effect on the expected table.
- Over random parameters the exact error rate of the nominal 5 % test is .025 to .170 with m = K and .007 to .065 with m = 1.
- Base R, without code of the application, gives the same weights within 1e-8.
- In the confirmation runs the mean error rate of the weighted sum was .049 to .052 in every stage (51 designs) and .050 in a simulation in base R, but one registered criterion failed: in 4 of the 18 designs to which it applies, the upper limit for a single item was above .07. This p-value was therefore never shown.
- **The p-value of the application** compares S-X² with its values in random response tables that have the same sufficient statistics (total scores and category frequencies). Given these, the estimates and the cells are constants and all tables are equally probable, so the error rate is bounded for every sample size and every latent distribution. The random numbers come from a new seed for every analysis, which is shown and repeats it. p is given for 3 to 60 items, 2 to 7 categories and 100 to 20 000 persons with complete responses, and withheld outside. If responses are missing, they must be missing completely at random.
- In the confirmation runs the error rate was .046 to .053 in 69 designs, and no upper limit of an item was above .07 in the 30 designs with that criterion. The first registration failed a criterion on the numerical precision of p; the second one, with a longer chain and unchanged limits, passed.
- An audit then found that the seeds of the second registration were not new, that the random numbers depended on the responses, that the moves did not connect all tables and that the FDR column was not justified. All points are corrected; a third registration with disjoint seeds and unchanged limits passed (sections 12 to 14). A second audit found that NumPy's geometric numbers end at 53, so that the proof of connection did not hold for more than 54 persons, that some probabilities were rounded, and that the simultaneous error of the limits for single items was .087 instead of .05. The kernel now uses whole numbers only; its transition probabilities are checked exactly, also in base R (section 15). A fourth registration with new random numbers and unchanged limits passed: mean error rate .0503 and .0517, largest standard deviation of p over the seeds .0091 (section 17).
- **p (model) tests the model for the whole table.** One deviating item lowers the values of the others: in one design another item had p ≤ .05 in .83 of the samples. The common p tests all items at once. On request the application gives p (item), which is valid for each item by itself when at most one other item deviates; in the same design .034. It is not corrected for the number of items. No power is guaranteed, and a large p (item) is no evidence that the item fits.

## Limits

- The chi-square distributions of LD-X², LD-G² and S-X² are approximations. For S-X² of the PCM and the RSM p comes from a conditional test and is not an approximation, but it is a Monte Carlo value: another seed changes it by up to about .01 (standard deviation) for p near .5 and by less for small p. The page gives no verdict and no cut-off.
- The analysis is refused, with the reason, when a category between the lowest and the highest was never chosen, when an item has no variation, when the RSM gets unequal numbers of categories, or when the maximum likelihood solution does not exist or is not unique.

## Run

```
python validation/polytomous_local_fit/fixtures.py OUT/cases
Rscript validation/polytomous_local_fit/reference.R LIBRARY OUT/cases/NAME.json OUT/r/NAME.json
python validation/polytomous_local_fit/compare.py OUT/cases OUT/r REPORT.json
Rscript validation/polytomous_local_fit/nominal.R OUT/cases OUT/nominal.json
Rscript validation/polytomous_local_fit/nrm_calibration.R LIBRARY
Rscript validation/polytomous_local_fit/rsm_df.R LIBRARY 3000
python validation/polytomous_local_fit/multiprecision.py
python validation/polytomous_local_fit/kang_chen_design.py 600
python validation/polytomous_local_fit/sx2_integer_rules.py 60
python validation/polytomous_local_fit/sx2_simulation.py STAGE OUT/STAGE.json
PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_item_excess.py
PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_limit_cases.py OUT/limit
Rscript validation/polytomous_local_fit/sx2_limit.R OUT/limit compare
Rscript validation/polytomous_local_fit/sx2_limit.R - simulate SEED SAMPLES
Rscript validation/polytomous_local_fit/sx2_conditional_exact.R
Rscript validation/polytomous_local_fit/sx2_conditional_fitted.R
python validation/polytomous_local_fit/sx2_conditional_fitted_compare.py
python validation/polytomous_local_fit/sx2_conditional_connection.py
python validation/polytomous_local_fit/sx2_conditional_kernel.py KERNEL.csv
Rscript validation/polytomous_local_fit/sx2_conditional_kernel.R KERNEL.csv
Rscript validation/polytomous_local_fit/sx2_conditional_counts.R validation/polytomous_local_fit/sx2_conditional_confirmation
Rscript validation/polytomous_local_fit/sx2_conditional.R OUT/limit compare 20000
Rscript validation/polytomous_local_fit/sx2_conditional.R - simulate SEED SAMPLES
```

The scripts `sx2_conditional_*.py` need `PYTHONPATH=.:validation/polytomous_local_fit`; their usage is in the first lines of each file. `python validation/polytomous_local_fit/sx2_conditional_simulation.py check validation/polytomous_local_fit/sx2_conditional_confirmation` applies the registered criteria to the archived results.

Run from the repository root with `PYTHONPATH=.`. LIBRARY is the R library with the version of mirt to test. `nrm_calibration.R` and `rsm_df.R` also run without LIBRARY (or with `-`) in base R alone. `reference_values.json` holds the R values that `tests/test_local_fit_polytomous.py` reads.

## Post-registration validation automation
After #347, the two omitted automated checks are provided by `sx2_conditional_validation.py`; the frozen scripts, recorded hashes, thresholds and archived results are unmodified. This supplementary checker is not part of the fourth pre-run freeze, which remains partially documented as described in section 17.

```
PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_conditional_validation.py check validation/polytomous_local_fit/sx2_conditional_confirmation
PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_conditional_validation.py practical NEW_OUTPUT.csv.gz
```

The first command runs the original archive checker and additionally enforces the registered per-design MCSE limit (.004) for F3 and F4. The second reuses the frozen fourth-registration cases, chains and seeds for reproducibility checks, returns a nonzero status if any of the six time measurements exceeds 30 s or any of the 49 standard deviations exceeds .012, and rejects non-finite results. The checks use unrounded values. Save its console output with the new CSV archive; existing output paths are refused. Replays are not independent confirmations or a new prospective registration. No new empirical run is claimed by this automation change.
