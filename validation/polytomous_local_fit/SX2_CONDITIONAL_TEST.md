# S-X² for the PCM and the RSM: conditional test

Code: `core/local_fit_sx2_conditional.py`. S-X², its cells and its expected frequencies are unchanged. `SX2_NULL_DISTRIBUTION.md` (derivation of the weighted chi-square limit, protocol, failed criterion) stays valid as it is; nothing here certifies that p-value.

Sections 1 to 11 are the record of the first two registrations and stay as written. An audit found defects in them; **sections 12 to 14 replace what they say about the random numbers, the moves, the calibration of the RSM, the FDR correction and single items.** A second audit found defects in sections 12 to 14, which also stay as written; **section 15 corrects them, sections 16 and 17 hold the fourth registration.**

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

## 12. Defects found after the second registration, and their correction

**12.1 Random numbers.** The generator was seeded with a fixed number and a checksum of the responses. The place of the observed table was then a function of the table, and the proof of section 3 needs a place that is independent of it. The recorded error rates do not contradict the bound, but they do not prove it. Now every analysis draws a seed from the random source of the operating system. The seed is shown, exported and written into the script, and it repeats the analysis exactly. A seed that is chosen after a look at p makes the test invalid.

*Proof for a chain of finite length.* Let π be uniform on the set Ω(T) of tables with the sufficient statistics T, K a kernel with π(x)K(x, y) = π(y)K(y, x), r uniform on 1..M and independent of the table X. Given r, Y_r = X and the chain runs from there in both directions. If the model holds, X ~ π given T, and

P(r, y_1, …, y_M) = (1/M) π(y_r) Π_{t>r} K(y_{t−1}, y_t) Π_{t<r} K(y_{t+1}, y_t) = (1/M) π(y_1) Π_{t>1} K(y_{t−1}, y_t),

because each factor to the left of r can be turned round. The right side does not depend on r. So r is uniform given the path. Let f be any statistic that treats the M tables alike, and p = #{t: f(y_t) ≥ f(y_r)}/M. At most ⌊αM⌋ places of a path have p ≤ α. Hence P(p ≤ α | T) ≤ ⌊αM⌋/M ≤ α. Nothing is assumed about N, M, the mixing or the connection of Ω(T). ∎ A mixture of symmetric moves, chosen with fixed probabilities, and its powers are such a kernel.

**12.2 Seeds of the second registration.** The practical criterion was to be repeated with new seeds. Its seeds 20280401 to 20280700 lie inside the range of the first registration (20280201 to 20281200): 300 of 300 had been used. It was no independent confirmation. The result .0108 stays recorded as a result of that chain. The criterion is repeated in section 13.

**12.3 Calibration.** Property (b) of section 2 holds for the likelihood, not for every algorithm. The start values of the RSM used the category frequencies of single items, which are not part of T, and both models summed over response patterns. The start of the RSM differed by .04 between tables with the same T; the estimates agreed within 1e-15 but not bit for bit. Now the start and the likelihood are computed from T alone: log P(x) = Σ d + g(score), so every matrix H with Σ_k H = 1 per item, Σ_jk k H = score and the observed mean of Σ d gives the same likelihood and the same posterior distributions as the patterns (`core.local_fit_models.score_rows`). Two tables with the same T give bit-identical estimates, expected frequencies and cells. If the likelihood should have several maxima, the choice is a function of T too. Persons with missing responses enter as they are; the test is conditional on them.

**12.4 Shared random numbers in the simulations.** The key of a design used the length of its names. In stage C two pairs of designs (RSM and PCM, 8 items, N = 1000: spread and skewed) therefore shared their random numbers. Their results are valid one by one but not independent of each other, so the standard error of the stage mean was too small. The study of the weighted limit has the same two pairs; its p-value is not used. Every design, sample and purpose now has its own stream, and the four designs are repeated.

**12.5 Unconnected sets of tables.** The rows A = 000, 001, 012, 122, 202 and B = 000, 001, 102, 212, 022, each 20 times, have the same T. No `exchange` or `turn` changes A: the chain stood still and p was 1 for every item. p was valid and the test had no power. Complete enumeration of small tables (`sx2_conditional_connection.py`, `EVIDENCE_sx2_conditional_connection.txt`): with three or four categories the old moves leave 1 to 9 % of the sets of the PCM unconnected, and 429 of the 4057 sets of the RSM; with two categories none.

*What is missing.* Let C(a, b) be the number of persons with responses a and b to two items. A change of C that keeps both margins and the distribution of a + b is a polynomial in x, y that vanishes for x = 1, for y = 1 and for x = y. So it is a multiple of

(x − 1)(y − 1)(x − y) = x²y + y² + x − xy² − x² − y,

a hexagon of three gaining and three losing cells. `exchange` never changes C when no third item helps. New moves:

- *Link.* Two random items, one random hexagon (all sizes). Its number of steps t is drawn from the exact conditional distribution, which is proportional to Π 1/(cell frequency)!, and the persons with the same a + b share the new pairs at random. This is a Gibbs step, so it is symmetric. It connects A and B.
- *Redraw.* Random persons are put into blocks of m; every block draws new responses to a random set of items, uniformly among all responses with the same sums, and keeps them if its own sufficient statistics stay. The proposal depends on the sums only, so it is symmetric.

**Connection.** `redraw` takes m = N and all items with positive probability. It then proposes every table with the same total scores with positive probability and accepts it exactly if it belongs to Ω(T). *So every table of Ω(T) can follow every other one in a single move, for every number of persons, items and categories, for both models and with the condition that every item shows every category: the chain is irreducible and aperiodic.* Hexagons alone are not enough: with four categories there are sets that need three items at once (rows 001, 112, 230).

*Limits of this result.* Validity needs no connection (12.1). Connection is no statement about speed: in large tables the step with m = N is only of theoretical use. What counts there is how fast S-X² moves; section 13 measures it by the spread of p over the seeds, and the power runs show the rest. A slow direction can cost power, not validity.

**12.6 What p says.** Every p of sections 3 to 11 tests the model for the whole table. When one item deviates, the hypothesis of every other item is false in this sense as well, and its p gets small more often (.237 on average, up to .333, for a changed step pattern in the RSM). Statements about the error rate of a single item hold only if the model holds for the whole table, and the Benjamini–Hochberg column was not justified: its error rate refers to true hypotheses of single items, and no positive dependence of the kind it needs was shown. The column is removed. In its place there is one *common p* for all items: the largest S-X² on a common scale, compared with the largest one in every table of the same chain. It needs no correction for the number of items.

**12.7 Single items.** *Limits.* If any other items may deviate in any way, "item i fits" has no testable meaning: a slope or a step pattern deviates only in relation to other items. One more assumption is needed: at most one item deviates.

*Test.* Every subset of the items of a PCM (RSM) follows a PCM (RSM) with the same persons. So when only item m deviates, the model holds for the test without m, whatever m does. Let p_i be the value of item i in the whole test and p_i(−k) its value in the test without item k, with its own calibration, cells and chain. Then

**p*_i = max(p_i, max_{k≠i} p_i(−k))**

is a valid p-value for "item i follows the model and at most one other item does not": if no item deviates, p_i is valid; if item m ≠ i deviates, p_i(−m) is valid; p*_i is at least as large. The other direction is not lost: if item i deviates, it does so in each of these tests, so p*_i stays small. In the same way the largest common p of the whole test and of all shortened tests tests "at most one item deviates". The application gives no p*_i when this p is .05 or smaller. p*_i costs one calibration and one chain of 1000 tables per item; it is offered on request for 4 to 20 items and at most 5000 persons.

**12.8 Exact check with fitted frequencies in base R.** The enumeration of section 6 used arbitrary constants as expected frequencies. `sx2_conditional_fitted.R` repeats it for two data sets with 13 persons with its own maximum likelihood estimation from the response patterns (four starts), own expected frequencies from the sums over all patterns, own pooling and the common p. Results in section 14.

## 13. Third registration

Requested by the owner after the audit; section 9 had excluded a third registration within that work, and its decision is suspended until the results of this one. Fixed before the first run. **No limit is changed.** The kinds of moves and their shares (.85 exchange or turn, .10 link, .05 redraw, two moves between tables) and the length (4000 tables, 10 000 below 10 items) were chosen on development data by precision and time only, never by error rates.

- **Practical criteria** (`sx2_conditional_practical.py`): the seven data sets of section 9, 300 streams each. Their entropy [20290601, data set, number] has a form that no earlier run used. Largest standard deviation of the 49 p-values (42 items, 7 common p) ≤ **.012**. At most 30 s for 40 items, five categories and 5000 persons.
- **C3** (seed 20290501): the four designs of 12.4, 1500 samples, chains of 100 tables; criteria of stage C.
- **F3** (seed 20290502): chain of the application at full length, 750 samples in each of the two designs of stage F; criteria of stage F, including a standard error of at most .004.
- **items** (seed 20290503): 500 samples, all chains with 200 tables: the seven designs of the power stage, two designs without a deviating item and two with two deviating items (slope 0.5). Criteria: after the correction no item that follows the model is rejected significantly above .05 while at most one item deviates; the same for "at most one item deviates" and, without a deviating item, for the common p (exact lower limits, error .05 for the stage); the changed item is still found after the correction (lower 97.5 % limit > .10). The designs with two deviating items are described, without a criterion.
- **Base R**: the exact p-values of 12.8 agree with the chain of the application (12 chains of 20 000 tables) within 3.5 standard errors; S-X² agrees within 1e-4 and the cells are the same.
- Stages A, B, D, H, L, the other eleven designs of C and the runs in base R stay recorded as results of the first chain. They are not repeated: the bound of 12.1 holds for every symmetric chain, and C3, F3 and the exact values test the new code.

**Decision.** If all criteria hold, the model p-values are shown within the range of section 7 and p* within its own range. If a criterion for p* fails, p* is withheld. If any other one fails, all p-values of the PCM and the RSM are withheld.

## 14. Results of the third registration

Files and protocol were frozen before the first run (`sx2_conditional_confirmation/FREEZE_third.txt`). Archived: `items.json`, `C3.json`, `F3.json`, `EVIDENCE_sx2_conditional_practical_third.txt`, `EVIDENCE_sx2_conditional_fitted.txt`, `EVIDENCE_sx2_conditional_fitted_compare.txt`, `EVIDENCE_sx2_conditional_check_third.txt`. **All criteria hold.**

| Criterion | Limit | Result |
|---|---|---|
| Standard deviation of p over 300 new, disjoint streams, 49 p-values | .012 | largest .0090 |
| Time, 40 items, 5 categories, 5000 persons | 30 s | PCM 8.3 s, RSM 18.3 s |
| C3, mean error rate of the four designs | 95 % interval within .04 to .06 | .0496 (.0477 to .0516) |
| F3, chain of the application, mean error rate | 95 % interval within .04 to .06 | .0491 (.0446 to .0537) |
| F3, standard error per design | .004 | .0033 and .0032 |
| Base R, 16 exact p-values with fitted frequencies | 3.5 standard errors | at most 2.84 |
| Base R, S-X² and cells | 1e-4, equal | 5e-6, equal |
| Items that follow the model, corrected, one changed item | not above .05 | at most .008 per item |
| "At most one item deviates", one changed item | not above .05 | .024 to .056, no lower limit above .05 |
| Common p, no changed item | not above .05 | .050 and .062, no lower limit above .05 |
| Changed item after the correction | lower limit > .10 | found in .71 to .97 |

*Effect of the correction, 500 samples per design.* "Any other" is the share of samples in which at least one item that follows the model gets p ≤ .05.

| Changed item | Any other, p (model) | Any other, p (item) | Changed item, p (model) | Changed item, p (item) |
|---|---|---|---|---|
| RSM, 10 items, slope 2 | .574 | .002 | 1.000 | .944 |
| PCM, 10 items, slope 2 | .538 | .002 | .934 | .706 |
| RSM, slope 0.5 | .288 | .000 | 1.000 | .968 |
| RSM, noise | .234 | .000 | .994 | .930 |
| PCM, slope 0.5 | .250 | .000 | .978 | .880 |
| PCM, noise | .302 | .000 | .998 | .944 |
| RSM, steps | .830 | .034 | 1.000 | .960 |
| none, RSM | .322 | .000 | – | – |
| none, PCM | .342 | .002 | – | – |

*Two changed items* (slope 0.5, described only). "At most one item deviates" is rejected in .996 (RSM) and .712 (PCM) of the samples; then no p* is given. No other item is rejected. In the PCM the changed items are found in only .09 and .14 of the samples, because each of them hides the other one: **a large p* is no evidence that an item fits.**

*Remarks.*
- p* is conservative. It is built for the statement about one item and pays with power, most for a slope of 2 in the PCM (.934 to .706).
- The archived check script stopped in the stage of the items because a comparison returned a numpy value that cannot be multiplied with a list. The type was corrected after the runs; criteria and results are unchanged. `sx2_conditional_fitted_compare.py`, `sx2_conditional_connection.py` and the page were written after the freeze; the comparison uses the seed 20290604, which no other run used.
- p* takes 44 s for the PCM and 61 s for the RSM with 20 items, 5 categories and 5000 persons. It is calculated on request only, and the registration has no limit for it.

**Decision.** By the rule of section 13 the model p-values of the PCM and the RSM are shown within the range of section 7, and p* for 4 to 20 items and at most 5000 persons.

*Open.* How fast the chain moves in directions other than S-X² is measured only by the spread of p and by power, not proved. Items with several deviating neighbours cannot be judged one by one. The large-sample p-values of other models are not covered.

## 15. Defects found after the third registration, and their correction

**15.1 The full block of `redraw` was never proposed in tables with more than 54 persons.** Section 12.5 needs a block of all N persons with positive probability. The block size was 1 + a geometric number from NumPy. For probability ½ NumPy adds ½ + ¼ + … until the sum reaches a double precision number below 1; the sum reaches the largest one, 1 − 2⁻⁵³, after 53 terms. So no block had more than 54 persons, and *the proof of connection did not hold for the program when N > 54*, that is, in the whole range of the application. Now one of 64 `redraw` moves, chosen by a whole number, takes all persons as one block and all items; the other ones count coin tosses without a limit.

**15.2 Rounded probabilities.** `link` drew from weights in floating point: far steps with a positive weight had weight 0, the others a relative error up to 7e-12. `redraw` counted patterns in floating point, which is exact only below 2⁵³. Persons were put into random order inside a group by sorting the group number plus a random fraction; 100 plus the largest fraction is rounded to 101, so with a probability of about 1e-14 per draw a person could enter the neighbouring group and change a total score. None of this is visible in results, but the symmetry of the moves was not exact, and the proof of section 12.1 assumes that it is. Now:

- *Random decisions* (`Draws`) are whole numbers from rejection; permutations are exchanges with such numbers.
- *Groups*: a random permutation of all persons, then a stable sort by the group number. The order inside every group is uniform and nobody can change the group.
- *link*: the weights 1/Π(cell frequency)! are multiplied by a common factor that makes them whole numbers of any size, and a whole number below their sum decides. When more than 128 steps are possible, the choice is made in a window of 128 steps.
- *redraw*: the numbers of patterns are whole numbers of any size. A response is chosen by comparing the first 62 random bits with the exact shares; when they do not decide, more bits are drawn until they do.

**15.3 Every transition.** Let Ω(T) be the admissible set: persons with their total scores, for the PCM the category frequencies of every item, for the RSM the item totals, the category frequencies of the table and every item with every category.

| Move | Choice, independent of the responses or a function of what the move keeps | Given the choice | Boundary and refusal |
|---|---|---|---|
| exchange | set of items | uniform on all tables with the same responses inside every group of equal sums: a uniform distribution on a class | one item: nothing changes. Category frequencies stay, so no refusal |
| turn | pairs of items | uniform on the signs of the differences inside every group of equal absolute difference | a pair in which an item would lose a category stays: the uniform kernel is restricted to the admissible set, which keeps symmetry. Difference 0: no change |
| link | two items, one hexagon | uniform on all tables on the line of the hexagon: Π1/(cell frequency)! times uniform sharing | one possible step: stays. Fewer than three categories: no hexagon, stays |
| link, window | place of the window, uniform | P(s → t) = Σ (1/128) w(t)/w(window) over the windows that hold s and t; so w(s)P(s → t) = w(t)P(t → s) | the length of the line is the same for all its tables, so all of them use a window or none does |
| redraw | block size, items, order of the persons | every block proposes y with probability Π 1/(number of patterns with the person's sum), which is the same from x and from y | a block with other sufficient statistics stays; when an item would lose a category, the whole move stays |

A mixture with fixed probabilities (1/20 redraw, 2/20 link, 17/20 exchange or turn) and its powers are symmetric. So detailed balance holds exactly on Ω(T).

*Connection.* Let x, y be in Ω(T). They have the same total scores. The full block with all items proposes y with probability Π_p 1/W(s_p) > 0, where W(s) is the number of patterns with the sum s, and accepts it, because y has the same sufficient statistics and no item lacks a category. Hence P(x → y) ≥ (1/20)(1/64) Π_p 1/W(s_p) > 0 **for all x, y in Ω(T), every N, both models.** The chain is irreducible and aperiodic, also with two moves between tables. ∎ For large tables this probability is astronomically small. It proves connection and says nothing about speed.

*Exact check.* `sx2_conditional_kernel.py` runs the code of the application once for every possible sequence of random decisions and adds the probabilities as fractions, without simulation: six sets with 4 to 15 tables, PCM and RSM, equal and unequal numbers of categories, a set that hexagons do not connect, a set whose neighbours lack a category, and a line longer than the window. Every matrix is exactly symmetric, all rows sum to 1, and every entry of `redraw` is positive. `sx2_conditional_kernel.R` computes the 19 matrices in base R from the closed formulas of the table above; the largest difference is 1.1e-16.

**15.4 Random bits and the generator.** P(p ≤ α | T) ≤ α and the connection are theorems about independent fair bits. The program uses PCG64, a generator with a finite state, started from one of 10¹⁵ seeds. It can only follow 10¹⁵ paths, so in a large table it cannot reach every other table, and the bound is no theorem about the program. It holds for the program as far as the output of PCG64 cannot be told apart from random bits. The same is true for every Monte Carlo test on a computer.

**15.5 Error of the registered limits.** Section 13 says that the exact lower limits of the stage "items" have the error .05 together. That is wrong. The script used .05/11 per design, divided by the number of items for the items, and the same .05/11 again for "at most one item deviates" and for the common p. These are 69 + 9 + 2 = 80 comparisons with a total error of .087. The registration and its result stay as recorded. *Analysis after the registration:* with .05/80 for each comparison the total error is at most .05, whatever the dependence. No archived rate is above .05; the largest lower limit is .0327 (31 of 500). `sx2_conditional_counts.R` finds the same in base R.

**15.6 Values that are not finite.** A comparison with a value that is not a number is false, so a statistic without a finite value got p = 0. Expected frequencies are at least 1 after pooling, and no such case occurred in the archived runs. Now a chain with such a value gives no p, and the application states the reason.

**15.7 Power.** Section 12.7 says that nothing is lost in the other direction and that p*_i stays small when item i deviates. **This is withdrawn.** No power is guaranteed. Two deviating items can hide each other (section 14), a deviation can be absorbed by the estimates, and a chain that moves slowly can hide a difference. The recorded rates describe seven designs and nothing else.

**15.8 Hypothesis of p*_i, exactly.** H_i: *there is a set of items that contains item i and all other items except at most one, and the model holds for these items together.*

- *Valid value.* If the model holds for all items, P(p_i ≤ α) ≤ α. If it holds only without item k ≠ i, P(p_i(−k) ≤ α) ≤ α. p*_i is at least as large as both, so P(p*_i ≤ α) ≤ α under H_i, for every α and every kind of deviation of item k.
- *Assumption.* When two or more other items deviate, H_i is false although item i may follow the model. A small p*_i then says nothing about item i. The gate, "at most one item deviates" with p ≤ .05, finds such cases only with the power it has (.71 in the PCM design with two changed items). It is a test, not a proof of the assumption, and the bound holds before the gate is applied, not given its result.
- *Several items.* The bound holds for each item by itself. The probability that at least one of several items gets p*_i ≤ α is not bounded by α. For a statement about J items together multiply p*_i by J (Bonferroni) or use the method of Holm; both are valid for every dependence. The application shows the values without correction and says so.
- *No evidence of fit.* A large p*_i does not show that the item fits.

## 16. Fourth registration

Requested by the owner after the second audit. Fixed before the first run. **No limit of the earlier registrations is changed.** The kernel is the one of section 15; shares of the moves, moves between tables and chain lengths are those of section 13. The constants 64, 128 and 62 were chosen by time only. All criteria that depend on the kernel are repeated with new random numbers for data and chains; the numbers 20301001 to 20301006 were never used before.

- **Practical** (`sx2_conditional_practical.py`): seven data sets, 300 streams [20301004, data set, number], largest standard deviation of the 49 p-values ≤ .012; 40 items, five categories, 5000 persons, longest of three measurements ≤ 30 s.
- **C4** (20301001): designs, samples, chains and criteria of C3.
- **F4** (20301002): designs, samples, chains and criteria of F3.
- **items4** (20301003): designs, samples and chains of the stage "items". A rate counts as above .05 when its exact lower limit with the error .05/80 is; the 80 comparisons together have at most the error .05. The changed item is found after the correction with a lower 97.5 % limit above .10 in each of the seven designs. This describes these designs and is no guarantee of power.
- **Base R**: the 16 exact p-values of section 12.8 within 3.5 standard errors (12 chains of 20 000 tables, 20301006), S-X² within 1e-4, equal cells; the counts of items4 are repeated in base R from the p-values of every sample.
- Archived: p of every sample and every stream, Monte Carlo standard errors, all time measurements.

**Decision.** As in section 13: when a criterion for p* fails, p* is withheld; when any other one fails, all p-values of the PCM and the RSM are withheld. There is no second run of a failed stage.

## 17. Results of the fourth registration

All files, results and random numbers are archived in `sx2_conditional_confirmation/`: `C4`, `F4` and `items4` (`.json`, and `.csv.gz` with p of every sample), `practical4.csv.gz` (p of every stream), `kernel.csv`. Outputs: `EVIDENCE_sx2_conditional_practical_fourth.txt`, `…_check_fourth.txt`, `…_fitted_compare_fourth.txt`, `…_kernel.txt`, `…_kernel_R.txt`, `…_counts.txt`. **All criteria hold.**

| Criterion | Limit | Result | Monte Carlo standard error |
|---|---|---|---|
| Standard deviation of p over 300 new streams, 49 p-values | .012 | largest .0091 | .0004 |
| Time, 40 items, 5 categories, 5000 persons, longest of three | 30 s | PCM 8.7 s (8.4, 8.7, 8.0), RSM 19.7 s (19.7, 18.0, 18.6) | – |
| C4, mean error rate of the four designs | 95 % interval within .04 to .06 | .0503 (.0483 to .0523) | .0010 |
| F4, chain of the application, mean error rate | 95 % interval within .04 to .06 | .0517 (.0471 to .0562) | .0023 |
| F4, standard error per design | .004 | .0032 (RSM), .0034 (PCM) | – |
| Base R, 16 exact p-values with fitted frequencies | 3.5 standard errors | at most 1.81 | – |
| Base R, S-X² and cells | 1e-4, equal | 5e-6, equal | – |
| 80 comparisons with .05, error .05 for all together | no exact lower limit above .05 | largest .0298 (29 of 500) | .010 |
| Changed item after the correction, seven designs | lower 97.5 % limit > .10 | found in .706 to .952 | at most .020 |

Single designs of C4: .0513, .0493 (RSM), .0476, .0529 (PCM), standard error .002 each; F4: .0496 (RSM), .0538 (PCM). The calibration refused 21 of 6000 samples in C4, none in F4 and items4. Base R recounts all 80 rates of items4 from the archived p-values; they are equal. The exact check of the kernel, repeated after the runs, gives the same file.

*Effect of the correction, 500 samples per design* (standard error at most .022).

| Changed item | Any other, p (model) | Any other, p (item) | Changed item, p (model) | Changed item, p (item) | "At most one" rejected |
|---|---|---|---|---|---|
| RSM, 10 items, slope 2 | .604 | .006 | 1.000 | .942 | .058 |
| PCM, 10 items, slope 2 | .446 | .002 | .930 | .706 | .010 |
| RSM, slope 0.5 | .360 | .000 | 1.000 | .952 | .048 |
| RSM, noise | .242 | .000 | .992 | .922 | .054 |
| PCM, slope 0.5 | .246 | .002 | .972 | .846 | .034 |
| PCM, noise | .268 | .000 | 1.000 | .950 | .036 |
| RSM, steps | .780 | .028 | 1.000 | .952 | .048 |
| none, RSM | .304 | .002 | – | – | .000 |
| none, PCM | .306 | .000 | – | – | .000 |

*Two changed items* (slope 0.5, described only). "At most one item deviates" is rejected in 1.000 (RSM) and .714 (PCM) of the samples; then the application gives no p*. In the PCM p* finds the changed items in .11 and .16 of the samples, in the RSM never. No other item is rejected.

*Remarks.*
- **The freeze record was incomplete.** The command that wrote `FREEZE_fourth.txt` was cut off after 7 of the 13 files, which was noticed only after the runs. The other hashes and the one of the protocol were added afterwards, marked as such, from the frozen copy from which all runs were started. By the change times of the file system no file of that copy was changed after the first run began. This is weaker evidence than a complete record written before the runs.
- p* takes 50 s for the PCM and 61 s for the RSM with 20 items, 5 categories and 5000 persons (one measurement each, both at the same time). No limit was registered for it.

**Decision.** By the rule of section 16 the model p-values of the PCM and the RSM stay available within the range of section 7, and p* for 4 to 20 items and at most 5000 persons.

*Limits that remain.*
- The bound P(p ≤ α) ≤ α is a theorem for independent random bits. The application uses PCG64 with a seed of the operating system; for it the bound is supported by the simulations, not proved.
- Every table can be reached, but how fast the chain mixes is not proved. Slow mixing costs power, not validity. No power is guaranteed.
- p* refers to one item, needs that at most one other item deviates, and is not corrected for the number of items. When it is given only after "at most one item deviates" was not rejected, that is a check of the assumption and no proof of it.
- With missing responses the bound needs responses that are missing completely at random.

## Sources

Andersen, E. B. (1973), *Psychometrika, 38*, 123–140. Besag, J., & Clifford, P. (1989), *Biometrika, 76*, 633–642. Diaconis, P., & Sturmfels, B. (1998), *Annals of Statistics, 26*, 363–397. Ponocny, I. (2001), *Psychometrika, 66*, 437–459. Verhelst, N. D. (2008), *Psychometrika, 73*, 705–728.
