# S-X² for the PCM and the RSM: null distribution with jointly estimated parameters

Code: `core/local_fit_sx2_reference.py`. The statistic and its cells are unchanged; only its reference distribution is treated here. The p-value of the application comes from another test, which was registered later: `SX2_CONDITIONAL_TEST.md`. The record below is unchanged.

## 1. Setting

N persons answer J items; X is a response pattern, S the total score, P_s = P(S = s), π_sk = P(X_i = k | S = s) for the item i under study, O_sk the observed frequencies, N_s = Σ_k O_sk. All free parameters θ (step parameters of the PCM; locations and shared steps of the RSM; latent standard deviation σ) are estimated together by marginal maximum likelihood. Assumptions: the model holds, θ is identified and in the interior, the category counts are fixed while N grows.

Before pooling, S-X² = Σ_sk (O_sk − N_s π̂_sk)² / (N_s π̂_sk).

## 2. Influence of the estimated parameters

Let u(X) be the score of one person and I its covariance, the information. Then √N(θ̂ − θ) = I⁻¹ N^(−1/2) Σ u(X) + o_p(1), and with Λ = (P_s ∂π_sk/∂θ)

N^(−1/2) (O_sk − N_s π̂_sk) = N^(−1/2) Σ ε_sk(X) − Λ √N(θ̂ − θ) + o_p(1),  ε_sk(X) = 1[S = s] (1[X_i = k] − π_sk).

The score splits into three uncorrelated parts, u = u_S + u_(i|S) + u_(rest|S, X_i), and only the second one is correlated with ε: E[ε u′] = Λ. The limiting covariance of the residuals is therefore

**Γ = V − Λ I⁻¹ Λ′**, V = Cov ε (multinomial within the scores).

This is the result of Chernoff and Lehmann (1954) for a Pearson statistic whose parameters are estimated from more information than the table holds.

## 3. Limit of S-X²

With A for the pooling and D for the expected pooled proportions, S-X² → Σ_c λ_c χ²₁ (independent terms), where λ_c are the eigenvalues of D^(−1/2) A Γ A′ D^(−1/2).

Without pooling, D^(−1/2) V D^(−1/2) is a projection of rank f = cells − score groups. With G = D^(−1/2) Λ, G′G = I_i is the information in X_i given S, and the weights are

- 1, f − rank(G) times;
- 1 − μ_j, where μ_j are the nonzero eigenvalues of I⁻¹ I_i.

Because I = I_S + I_i + I_rest, every μ_j lies in (0, 1]. So S-X² lies stochastically between χ² with f − rank(G) and with f degrees of freedom, and its mean is f − tr(I⁻¹ I_i). The trace is the number of parameters that one item "uses up". Pooling of score groups only moves weights further below 1.

## 4. Is a whole number of degrees of freedom justified?

The moment generating function Π(1 − 2 λ_c t)^(−1/2) equals that of a chi-square distribution of scale 1 only if every λ_c is 0 or 1. That needs μ_j = 1 for every j: a parameter direction a with a′I_S a = 0 and a′I_rest a = 0.

- a′I_rest a = 0 means that the other items (two or more), given their own total score, do not react to a. For the PCM only changes of item i, a common shift of all other items, and σ do this; for the RSM only the location of item i, the common shift and σ.
- For μ_j = 1 such a direction would also have to leave the distribution of the total score unchanged. A change of one item, a shift or a change of σ moves that distribution, unless the derivatives of P_s in these few directions are linearly dependent.

Apart from that degenerate case all weights are positive: **the covariance keeps its full rank f, estimation removes no dimension, and no whole-number correction is exact.** Weights near 0 are frequent, because the total score says little about one item. In a long test μ goes to 1 for the parameters of the item itself and to 0 for shared parameters, so tr(I⁻¹ I_i) approaches 1 (RSM) and K − 1 (PCM). This is a tendency, not a rule for finite tests: `sx2_integer_rules.py` finds values from 0.3 to 7.0, and error rates from .025 to .170 for m = K and from .007 to .065 for m = 1 (`EVIDENCE_sx2_integer_rules.txt`).

σ never counts. In the Rasch family S is sufficient for the latent variable (Andersen, 1973), π_sk does not depend on σ and its column in Λ is 0. The estimate of σ still matters through I⁻¹.

## 5. Computation

With w_jm the logarithm of the weight of category m of item j, sufficiency gives

∂π_sk/∂w_jm = P(X_i = k, X_j = m | S = s) − π_sk P(X_j = m | S = s),

from total score distributions without one and without two items, at any single value of the latent variable. The information needs no enumeration of patterns:

I_total = Σ_s N_s Cov(category indicators | s) + N Σ_s (∂P_s)(∂P_s)′ / P_s.

The first term contains Σ_s N_s Cov(1[X_i = ·] | s), so the estimated Γ cannot have a negative eigenvalue. Persons with missing responses add their observed information. The weights are taken at the estimates, which is consistent. P(Σ λ_c χ²₁ > S-X²) comes from numerical inversion of the moment generating function; its relative error against the chi-square distribution is below 1e-12 for probabilities down to 1e-200.

## 6. RMSEA

RMSEA = √(max(S-X² − df, 0) / (df (N − 1))) uses df twice, as the mean under the model and as the number of restrictions. The mean is known (Σ λ_c), but the number of restrictions could be f or f minus some count, and nothing in the derivation decides it. RMSEA is therefore withheld for the PCM and the RSM. The table gives the mean of S-X² under the model instead.

## 7. GRM and GPCM

Section 2 to 4 also hold for them: their whole-number df, the published rule, is an approximation. It was close in the cases examined (`rsm_df.R`, `kang_chen_design.py`: error rates .045 to .057). Their results are not changed, and nothing here certifies them.

## 8. Protocol, fixed before the confirmation runs

Development used seed 20261230 (8 designs, 300 samples or fewer) and the exact calculation of `sx2_integer_rules.py`. Neither counts as confirmation.

`sx2_simulation.py`, new seeds, complete procedure with calibration and pooling for every sample, nominal level .05:

- **A** (3000 samples): RSM and PCM; J, K = (4, 3), (4, 5), (10, 3); N = 300, 1000, 5000.
- **B** (1000 samples): J, K = (10, 5), (20, 3) with N = 300, 1000, 5000 and (20, 5) with N = 500, 2000.
- **C** (1500 samples): J = 8, K = 4, N = 1000 with locations spread over [−2.5, 2.5], all items 1.5 too hard, σ = 0.5, σ = 2, and 5 % missing responses; all items 1.5 too hard with N = 300; PCM with 2 to 5 categories and N = 300, 1000, 5000.
- **D** (400 samples): J = 40, K = 3, N = 1000.
- **Misfit** (300 samples): J = 10, K = 4, N = 1000, slope of one item 2 instead of 1.

Criteria. From `validation/p3_sx2_analytic/PROTOCOL.json`, unchanged, for A: simultaneous one-sided upper limit (Clopper–Pearson, .05 / items of the design) of every item ≤ .07; lower limit of the pooled 95 % interval ≥ .03; standard error of the pooled rate ≤ .004; at most 1 % without a result; misfit: lower limit of the rate for the changed item > .10. In addition, for every design: the pooled 95 % interval must not lie outside [.04, .06]; the rate over all designs of a stage must have its 95 % interval inside [.04, .06].

Independent check in base R (`sx2_limit.R`): own derivatives, information by enumeration of all patterns, Imhof (1961) integral; weights and p-values within 1e-6; own simulation (RSM, 4 items, 3 categories, N = 5000, seeds 20270107 to 20270110 with 750 samples each) with a 95 % interval that overlaps [.045, .055].

Decision. If all criteria hold, p-values from the limit replace the df-based ones for the PCM and the RSM. If a design fails, the p-value is withheld in the region that the design represents, and this region is confirmed with new seeds. If the derivation fails, all p-values of the PCM and the RSM are withheld and S-X² stays. No criterion is changed after the runs. `sx2_simulation.py check` applies the criteria.

## 9. Results

Records: `sx2_confirmation/` (one file per stage), `EVIDENCE_sx2_limit.txt`, `EVIDENCE_sx2_integer_rules.txt`. Sections 1 to 8 are as registered, except for one corrected number in section 4 (smallest error rate for m = 1: .007, not .005).

**Independent check.** Weights, S-X² and p-values of base R and the application agree within 1e-8, 2e-7 and 6e-9 (13 items in three tests, both models, unequal numbers of categories).

**Stage A: the criterion for single items is not met.** Mean rate .0513 (95 % interval .0504 to .0521), but the simultaneous upper limit of the worst item is above .07 in 4 of 18 designs:

| Design | Pooled rate | Largest item rate | Upper limit |
|---|---|---|---|
| RSM, 4 items, 5 categories, N = 1000 | .055 | .062 | .073 |
| RSM, 10 items, 3 categories, N = 1000 | .055 | .059 | .071 |
| PCM, 4 items, 5 categories, N = 1000 | .050 | .061 | .071 |
| PCM, 10 items, 3 categories, N = 5000 | .054 | .068 | .080 |

The first three are compatible with chance among 108 items. The last is not (Bonferroni p = .006 over the stage).

**Other stages: all criteria met.** B (longer tests, 16 designs) .0498 (.0489 to .0507); C (15 designs) .0519 (.0508 to .0529); D (40 items, 2 designs) .0487 (.0463 to .0510). Misfit: the changed item is rejected in 300 of 300 (RSM) and 283 of 300 samples (PCM).

**Simulation in base R** (RSM, 4 items, 3 categories, N = 5000, 3000 samples, no pooling): .0500 (.0459 to .0541). With m = 1, 2, 3 and 4 the rates are .042, .063, .095 and .144.

**Mean under the model:** the average S-X² differs from it by at most .35 in the 51 designs.

**Whole-number rules in the same samples** (stages A to D, range of the pooled rate): m = 1 .035 to .054 (RSM) and .015 to .045 (PCM); m = K .061 to .118 (RSM) and .053 to .076 (PCM); m = K + 1 .071 to .172 (RSM) and .062 to .128 (PCM).

**Diagnosis of the four designs** (`sx2_item_excess.py`, `EVIDENCE_sx2_item_excess.txt`; made after the runs, no part of the decision). With a new seed the rates of the worst items fall from .062, .059, .061 and .068 to .050, .053 to .057, .053 and .056. A small systematic part remains: cells with small expected frequencies raise the variance of S-X² above that of its limit, by 1 to 6 % for known parameters, and the samples show an increase of the same size. A limit distribution cannot contain this term.

**Decision.** The failed designs cover both models, 4 and 10 items, 3 and 5 categories, N = 1000 and 5000, so no region is left that they do not represent. The p-value is withheld for the PCM and the RSM, as are df and RMSEA. S-X², its cells and its mean under the model stay. The criteria are unchanged, and the failure is not explained away: a pooled rate near .05 does not replace the criterion for single items.

## Sources

Andersen, E. B. (1973), *Psychometrika, 38*, 123–140. Chernoff, H., & Lehmann, E. L. (1954), *Annals of Mathematical Statistics, 25*, 579–586. Daniels, H. E. (1954), *Annals of Mathematical Statistics, 25*, 631–650. Imhof, J. P. (1961), *Biometrika, 48*, 419–426. Kang, T., & Chen, T. T. (2008), *Journal of Educational Measurement, 45*, 391–406. Moore, D. S. (1978), in R. V. Hogg (Ed.), *Studies in Statistics*. Orlando, M., & Thissen, D. (2000), *Applied Psychological Measurement, 24*, 50–64.
