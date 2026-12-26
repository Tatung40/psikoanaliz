# Observed-form EAPsum for GRM, PCM and GPCM

Point scores for known items and theta ~ N(0,1). No imputation, no response-pattern EAP, no interval, no coverage claim.
The 699 historical statuses are unchanged.

## Identity
Let M be the nonempty set of observed items, X_j independent given theta, P_jk(theta) = P(X_j = k | theta), S = sum of X_j over M.

1. Conditional independence gives E[z^S | theta] = prod_{j in M} sum_k P_jk(theta) z^k. The coefficient of z^s is
   d_s(theta) = sum over {x : sum x_j = s} of prod_j P_{j,x_j}(theta) = P(S = s | theta).
2. Bayes: p(theta | S = s) = phi(theta) d_s(theta) / integral of phi d_s. EAPsum and its SD are the mean and SD of this law.
3. Multiplying by one item is d'_s = sum_k P_jk d_{s-k}, so the coefficients follow in O(|M| C S_max) steps per node.

**Relation to pattern EAP.** By the tower property E[theta | S = s] is the average of E[theta | X = x] over patterns with total s,
weighted by their probability, and Var(theta | s) = E[Var(theta | X) | s] + Var(E[theta | X] | s).
They coincide pattern by pattern when S is sufficient (PCM). For GRM and GPCM they differ.

## Exact mask condition
Let R be the random mask and c(theta, x) = P(R = M | theta, X_M = x). Then p(theta | S = s, R = M) is proportional to
phi(theta) times the sum of c(theta, x) prod_j P_{j,x_j}(theta) over {x : sum x_j = s}.
If c depends on x only through s, it cancels and step 2 holds. Fixed forms and MCAR satisfy this.
**MAR is not enough:** a mask that depends on individual observed responses reweights patterns with the same total. It is ignorable for
pattern EAP but not for EAPsum. The tests include such a counterexample, and a mask depending on S only, which is harmless.
Data cannot confirm the condition, so `noninformative_mask_declared=True` is required. The default still refuses incomplete rows.

## Numerical stability
- The recursion adds and multiplies nonnegative numbers only, so there is no cancellation: relative error is O(|M| C) unit roundoffs.
- GRM categories use s(u) - s(v) = s(u) s(-v) (1 - exp(v-u)), in logs, instead of a difference.
- Posterior weights are normalised in logs. The variance is centred.
- phi(theta) d_s(theta) is analytic in a strip of half-width delta, so the trapezoid error is O(exp(-2 pi delta / h)).
  Gauss-Hermite with 481 nodes was tried first and missed the reference by 7.4e-7 on the stress GPCM items; it is not used here.
- Spacings 0.04 and 0.02 on [-20, 20] must agree within the existing 1e-6 gate, else the score is withheld.

## Evidence
`reference.R` (base R 4.3.3) enumerates every response pattern, without convolution, and integrates with composite Gauss-Legendre panels.
`FIXTURE.csv` has the first five archived R items per model and five stress items (slopes 0.2 to 4, reversed steps, thresholds 0.001 apart).

| Check, largest absolute difference | theta | SD |
|---|---|---|
| R enumeration, 6 fixtures, all 31 masks, 1,626 totals | 1.5e-14 | 8.2e-15 |
| Complete data against the existing EAPsum | 1.4e-14 | 1.7e-14 |

Reproduce: `Rscript reference.R FIXTURE.csv REFERENCE.csv`, then `pytest tests/test_masked_eapsum.py`.

## Limits
Conditional on item parameters: calibration uncertainty is not included. The SD is a posterior SD, not a sampling SE.
