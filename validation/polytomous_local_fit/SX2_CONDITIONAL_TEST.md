# S-X² for the PCM and the RSM: conditional test

Code: `core/local_fit_sx2_conditional.py`. S-X², its cells and its expected frequencies are unchanged. `SX2_NULL_DISTRIBUTION.md` (derivation of the weighted chi-square limit, protocol, failed criterion) stays valid as it is; nothing here certifies that p-value.

## 1. Why the weighted chi-square limit failed the item criterion

`sx2_conditional_diagnosis.py`, `EVIDENCE_sx2_conditional_diagnosis.txt`. The critical value of the limit depends only on the sufficient statistics (section 2). The error rate of a design can therefore be averaged over the conditional distribution, which gives standard errors of .001 per item.

| Source | Size in the four failed designs |
|---|---|
| Monte Carlo error of 3000 samples | standard error .004 per item. The criterion needed an observed rate of .058 to .059 at most. **A test with an error rate of exactly .05 for each of the 108 items would have failed stage A with probability .84.** |
| Cells with small expected frequencies | +.002 to +.005: also with known parameters the rate is .052 to .055, because these cells raise the variance of S-X² by 1/E each |
| Estimation, plug-in weights, choice of cells | not detectable: rates with estimated and with known parameters differ by .002 or less; the mean of S-X² agrees with the limit within .3 % |
| Largest true rate of an item | .055 in all four designs; the runs had recorded .059 to .068 |

The failure was real as an application of the registered rule, but it came mostly from the precision of the simulation. A small systematic error remains.

## 2. Sufficiency

PCM and RSM: P(x) = exp(Σ_j d_{j,x_j}) h(s), where s is the total score and h(s) = ∫ e^{sθ} Π_j D_j(θ)⁻¹ dF(θ) for any latent distribution F. For N persons the likelihood depends on the data only through T = (total scores; for the PCM the category frequencies of every item; for the RSM, where d_jk = k c_j + t_k, the item totals and the category frequencies of the whole table). Two consequences:

**(a)** Given T, all response tables with this T are equally probable, for every parameter value and every F.

**(b)** The marginal maximum likelihood estimates, the refusal of a calibration, the expected frequencies N_s π_sk and the cells (pooling uses only N_s and expected frequencies) are functions of T.

Given T, S-X² is thus a fixed function of the table, and its distribution contains no unknown quantity.

## 3. Test

The chain moves between tables with the same T:

- *Exchange.* A random set A of items is chosen. Persons with equal sums over A permute their responses to A at random.
- *Turn* (RSM only). Items are paired at random. Within a pair, persons with equal |x_i − x_j| permute the signs of the difference; some persons swap their two responses.

Both draw uniformly from the orbit of a permutation group, so they are symmetric and keep the uniform distribution. The RSM needs the second one: with the first alone the category frequencies of single items stay fixed, and a violation of the shared steps would remain invisible. The analysis is refused when an item lacks a category. For the PCM this event is a function of T; for the RSM a turn that would lose a category is not made, which restricts the uniform distribution to the tables that are analysed.

The observed table gets a uniformly random place in a chain of M = 2000 tables (section 9 changes the length), four moves apart, and the chain is run from it in both directions. If the model holds, the sequence is a stationary chain in which the observed table has a random place. Hence for p = #{tables with S-X² ≥ observed} / M

**P(p ≤ α | T) ≤ α for every N, every number of cells and every speed of mixing** (Besag & Clifford, 1989). Slow mixing would cost power only.

Conditional Monte Carlo tests of this kind are known for the binary Rasch model (Ponocny, 2001; Verhelst, 2008). Used here: the moves for ordered categories and for the RSM, and property (b), which makes a new calibration of the random tables unnecessary.

## 4. Relation to the weighted chi-square limit

Let θ̃ be the conditional maximum likelihood estimate and I_c the information of the responses given the total scores. Then O − N_s π(θ̂) = [O − E(O | T)] + [E(O | T) − N_s π(θ̂)]. Given T the second part is fixed; in large samples it is Λ(θ̃ − θ̂). The covariances are V − Λ I_c⁻ Λ′ and Λ (I_c⁻ − I⁻¹) Λ′, and their sum is V − Λ I⁻¹ Λ′ (Λ is 0 in the directions in which I_c is singular). So the limit of `SX2_NULL_DISTRIBUTION.md` is the average of the conditional distributions over T.

The average needs a normal latent distribution. If it is not normal, θ̂ − θ̃ does not vanish and the weighted limit rejects because of the persons, not of the item. The conditional test treats this part as a constant.

## 5. Alternatives

- *Matching the variance* (excess Σ 1/E − Σ (k² + 2k − 2)/N_g): moves the rate in the four designs to .049 to .051. It remains an approximation without a bound and needs the normal latent distribution.
- *Parametric bootstrap*: needs a new calibration for every table, has an error of order 1/N and the same assumption on the latent distribution. The conditional test is its parameter-free form.

The conditional test was chosen because its error rate is proven, not because of a simulated rate.

## 6. Checks before the confirmation (development seeds, no confirmation)

- Base R, complete enumeration (`sx2_conditional_exact.R`): 12 persons, 3 items, 272 480 (PCM) and 949 614 (RSM) response tables with the same T. Their probability ratio under two parameter sets and two latent distributions is constant within 1.4e-14; with an unequal slope it is not. The chain of the application reproduces the six exact p-values within 1.8 standard errors (standard error .002 or less).
- After 30 moves that change half of the responses a new calibration gives the same estimates within 1.2e-15 and identical cells.
- The correlation of S-X² between neighbouring tables of the chain is about .1.

## 7. Protocol, fixed before the confirmation runs

`sx2_conditional_simulation.py`; complete procedure for every sample; a rejection is p ≤ .05. Stages A to H and L use chains of 100 tables, because the bound of section 3 holds for every length; stage F and the power runs use the 2000 tables of the application.

- **A, B, C, D**: all 51 original designs with new seeds; 6000, 1000, 1500 and 400 samples.
- **H** (held out, 6000 samples, 12 designs): 3 to 15 items, 3 to 7 categories, N = 100 to 2000, item parameters drawn anew for every sample, skewed latent distribution, two latent groups.
- **L** (held out, 400 samples, 4 designs): 60 items; N = 20 000.
- **F** (1500 samples, 2 designs): full chain.
- **Power** (300 samples, 7 designs): the two original designs with slope 2; slope 0.5, 30 % random responses and, for the RSM, a reversed step pattern of one item.

Criteria. Unchanged: simultaneous one-sided upper limit of every item ≤ .07 (now for A and H); lower limit of the pooled 95 % interval ≥ .03; standard error of the pooled rate ≤ .004; at most 1 % of the items of a calibrated sample without a result; pooled interval of every design not outside [.04, .06]; interval of the stage mean inside [.04, .06]; misfit: lower 97.5 % limit of the rejection rate of the changed item > .10. Added: stage mean of A and of H within [.048, .052]; refused samples count as not rejected in the power runs and are reported in all stages.

With 6000 samples a test with an error rate of exactly .05 passes the item criterion for all 189 items with probability .995; an item with a true rate of .07 passes with probability .015 or less.

Base R (`sx2_conditional.R`: own estimation, own chain with other moves): p-values of the 13 items of three data sets within 3.5 standard errors at 20 000 tables; error rate for N = 150 without any pooling (seeds 20280111 to 20280114, 500 samples each) within 3 standard errors of .05.

Practical criteria: standard deviation of p over chains with different seeds ≤ .012; at most 30 s for 40 items with five categories and 5000 persons.

**Decision.** If all criteria hold, p-values are shown for the PCM and the RSM within the range of the designs: 3 to 60 items, 2 to 7 categories, 100 to 20 000 persons with complete responses. Outside it p is withheld. If any criterion fails, p stays withheld for both models. No df and no RMSEA in either case: the reference distribution has no df.

## 8. Results of the first registration

Frozen commit 90011901; practical criteria fixed in a3f8681d before their first run. Raw results: `sx2_conditional_confirmation/`, `EVIDENCE_sx2_conditional_check.txt`, `EVIDENCE_sx2_conditional_R.txt`, `EVIDENCE_sx2_conditional_practical.txt`.

| Stage | Designs | Mean rate (95 % interval) | Rates of the designs | Largest upper limit of an item | Refused samples |
|---|---|---|---|---|---|
| A, original, 6000 samples | 18 | .0495 (.0490 to .0501) | .0473 to .0515 | **.0666** (limit .07) | 1 of 108 000 |
| H, held out, 6000 samples | 12 | .0501 (.0494 to .0508) | .0487 to .0518 | **.0648** (limit .07) | 866 of 72 000 |
| B, original, 1000 samples | 16 | .0490 (.0482 to .0499) | .0463 to .0519 | .0911 (no criterion) | 11 of 16 000 |
| C, original, 1500 samples | 15 | .0497 (.0487 to .0507) | .0460 to .0521 | .0792 (no criterion) | 628 of 22 500 |
| D, original, 400 samples | 2 | .0481 (.0457 to .0505) | .0475, .0488 | .1201 (no criterion) | 0 of 800 |
| L, large tables, 400 samples | 4 | .0506 (.0470 to .0542) | .0474 to .0530 | .1306 (no criterion) | 16 of 1600 |
| F, 2000 tables, 1500 samples | 2 | .0496 (.0465 to .0528) | .0477, .0516 | .0748 (no criterion) | 1 of 3000 |

- Every criterion on the error rate holds. The item criterion was registered for A and H only; with 400 to 1500 samples the upper limit exceeds .07 even for a test with an error rate of exactly .05. A sample is refused when a category of an item is never observed or the calibration fails; 734 of the 866 in H belong to the RSM with seven categories.
- **Power**: the changed item is rejected in .94 to 1.00 of the samples in all seven designs (lower limits .907 or more), .013 or less below the weighted limit.
- **The weighted limit in the same samples of H**: mean rate up to .065 in a design and .111 for a single item, where the latent distribution is not normal.
- **Base R**: rejected at .05 in .0493 (standard error .0025) and at .10 in .1010 (.0035) of 2000 samples without any pooling. The 13 p-values agree within 3.4 standard errors (limit 3.5). The value 3.4 was examined (`sx2_conditional_chains.py`, `EVIDENCE_sx2_conditional_chains.txt`): 50 chains of the application and 24 chains with the moves of the R script give .0523 and .0536 for this p-value; the single chain used in the comparison (.0457) lies 3.0 standard deviations below the mean of the 50. The autocorrelation is below .01 from the fifth table on. No systematic difference was found.
- **Practical criterion on the seeds: failed.** Largest standard deviation of p over 1000 seeds **.01214, limit .012** (RSM, 4 items; .01206 in the PCM with 5 items). The running time holds: 5.4 s (PCM) and 20.8 s (RSM) for 40 items, limit 30 s.

**Decision of the first registration: p stays withheld for both models.** The criterion was not changed.

*Cause.* The failure concerns the numerical precision of p, not the error rate, which is bounded for every length of the chain. An exchange leaves the value of an item unchanged when the item is not in the random set. In short tests neighbouring tables are therefore still correlated (lags 1, 2, 3: .16, .05, .02 in the data set examined above), and 2000 tables carry less information than 2000 independent ones. For p = .5 the standard deviation is .012 to .015 (`sx2_conditional_spacing.py`, `EVIDENCE_sx2_conditional_spacing.txt`, eight development data sets).

## 9. Second registration

Fixed before its first run. Moves, statistic, cells, range and all limits stay as they are. Only the recording of the chain changes, by a rule that uses nothing but the number of items:

**two moves between tables instead of four; 4000 tables, and 8000 for tests with fewer than 10 items.**

The rule was chosen from the precision on the development data, without looking at error rates. At an equal number of moves, recording after two moves is more precise than after four (.0104 to .0130 against .0123 to .0150 for tests with fewer than 10 items; 8000 tables divide this by √2). Expected standard deviation: at most .0092 below 10 items and about .010 to .011 above. A longer chain for all tests would exceed the time limit.

- Stages A, B, C, D, H and L and the runs in base R use chains of 100 tables or their own code and do not depend on the rule. The code of the moves is unchanged. They stay valid as recorded and are not repeated.
- Repeated with new seeds, because they use the chain of the application: F2 (seed 20280307, 1500 samples, 2 designs) and power2 (seed 20280308, 300 samples, 7 designs), with the criteria of F and power.
- Practical criteria with the same limits, .012 and 30 s: the three data sets of section 8 and four new ones (RSM 3 items, 5 categories, N = 400; PCM 6 items, 4 categories, N = 1000; RSM 8 items, 3 categories, N = 3000; PCM 12 items, 4 categories, N = 1500), 300 new seeds, largest standard deviation of the 42 items; running time for 40 items, five categories and 5000 persons.

**Decision.** If all criteria hold, p is shown within the range of section 7. If one fails, p stays withheld and no third registration follows in this work.

## 10. Results of the second registration

Frozen commit 5b018e07. Raw results: `sx2_conditional_confirmation/F2.json` and `power2.json`, `EVIDENCE_sx2_conditional_check.txt` (all stages of both registrations), `EVIDENCE_sx2_conditional_practical_second.txt`.

| Criterion | Result | Limit |
|---|---|---|
| Largest standard deviation of p over 300 seeds, 42 items | .0108 (PCM, 12 items); .0093 below 10 items | .012 |
| Running time, 40 items, 5 categories, 5000 persons | PCM 4.6 s, RSM 17.0 s | 30 s |
| F2, chain of the application, mean rate (95 % interval) | .0496 (.0465 to .0528); RSM .0494, PCM .0499 | .04 to .06 |
| power2, changed item, seven designs | rejected in .940 to 1.000 of 300 samples, smallest lower limit .907 | > .10 |

**Decision: all criteria hold. p is shown for the PCM and the RSM within the range of section 7** and withheld outside, and for the RSM also when an item lacks a category among the persons with complete responses. No df and no RMSEA.

## 11. Limits

- The hypothesis is the model for the whole table, not for one item. When one item does not fit, the others are rejected more often as well: on average .040 to .100 with one changed slope or random responses, and .237 (up to .333) when one item of an RSM has other steps, because the steps are shared.
- Persons with missing responses enter the calibration but not S-X². The bound of section 3 then needs responses that are missing completely at random; it was checked with 5 % missing responses (stage C).
- p is a Monte Carlo value. The seed is fixed, so the same data give the same p; another seed changes it by about .01 for p near .5 and by about .004 for p near .05 (standard deviations).
- Running time grows with items and persons; it was measured for 40 items and 5000 persons.
- The range is the range of the designs, not of the proof. The bound of section 3 itself needs neither a minimum sample nor a normal latent distribution.

## Sources

Andersen, E. B. (1973), *Psychometrika, 38*, 123–140. Besag, J., & Clifford, P. (1989), *Biometrika, 76*, 633–642. Diaconis, P., & Sturmfels, B. (1998), *Annals of Statistics, 26*, 363–397. Ponocny, I. (2001), *Psychometrika, 66*, 437–459. Verhelst, N. D. (2008), *Psychometrika, 73*, 705–728.
