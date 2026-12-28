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
Let R be the random mask and c(theta, x) = P(R = M | theta, X_M = x). Put C_s(theta) = P(R = M | theta, S = s), the average of c over
patterns with total s given theta. Then p(theta | S = s, R = M) is proportional to phi(theta) d_s(theta) C_s(theta).

**Theorem.** Where C_s > 0 on a set of positive measure, step 2 holds for (M, s) if and only if C_s(theta) does not depend on theta.
*Proof.* The two densities are normalised versions of phi d_s and phi d_s C_s, with phi d_s > 0. They agree if and only if C_s is constant
almost everywhere.

**Corollary (sufficient).** c(theta, x) = g_M(sum of x) > 0, free of theta, gives C_s = g_M(s).

| Mask | c(theta, x) | EAPsum |
|---|---|---|
| Fixed form | 1 | valid |
| MCAR | constant for each M | valid |
| Depends on the observed total only | g_M(s) | valid |
| MAR through individual observed answers | c(x), free of theta | valid for PCM; generally invalid for GRM and GPCM |
| Depends on theta or unobserved answers | varies with theta | generally invalid |

The MAR row: for PCM the total is sufficient, so P(X_M = x | S = s, theta) is free of theta, and so is C_s. For GRM and GPCM that conditional
law varies with theta. Pattern EAP is valid under MAR in all three models. An earlier version of this note said MAR fails for every model;
that was wrong for PCM. The observed total here is always the total on the fixed form M, which is defined even when another form was answered;
it is not the total of whatever was reported (`validation/irt_audit_recovery`, finding 7). Data cannot confirm the condition, so `noninformative_mask_declared=True` stays required.

## Error certificate
Write m_s for the computed mass, c for the computed mean, and phi, Q for the standard normal density and upper tail.

**Truncation.** Since 0 <= d_s <= 1, the neglected moments over |theta| > L are at most t0 = 2Q(L), t1 = 2 phi(L), t2 = 2(L phi(L) + Q(L)).
They matter relative to m_s, not absolutely: the mean error is at most (t1 + |c| t0)/m_s. A fixed range is therefore not safe for rare totals.
L is widened from 20 to 40 to 80 until the bound holds.

**Discretisation.** For |v| < pi, |1 + r exp(iv)| >= (1 + r) cos(v/2). Hence for D_j = a_j (C_j - 1) (PCM, GPCM) or a_j (GRM) and q = 1 or 2,
|p_jk(t + iv)| <= p_jk(t) sec(D_j v/2)^q. So |phi d_s| at t + iv is at most K phi(t) d_s(t), with K = exp(delta^2/2) prod_j sec(D_j delta/2)^q
for |v| <= delta < pi/max D_j. The trapezoid theorem for analytic functions then gives a **relative** error of at most
rho = 2K / (exp(2 pi delta/h) - 1), whatever the size of m_s. The first and centred second moments use |t + iv - c|^2 = (t - c)^2 + v^2.
`error_bounds` combines both parts into bounds on the mean and the SD. A score is withheld if either exceeds 1e-8.
The existing 1e-6 comparison of two spacings is kept as a second check.

**Underflow and rounding.** The linear recursion loses less than 1e-315 per node, which is negligible for m_s > 1e-290. Rarer totals use the same
recursion in the log domain. Rounding is not part of the certificate: the recursion only adds and multiplies nonnegative numbers, so its relative
error is O(|M| C) unit roundoffs, plus rounding in the category logits. GRM categories use s(u) s(-v) (1 - exp(v-u)), not a difference.
Gauss-Hermite with 481 nodes missed the reference by 7.4e-7 on the stress GPCM items; it is not used here.

## Evidence
`reference.R` (base R 4.3.3) enumerates every response pattern, without convolution, and integrates with composite Gauss-Legendre panels.
`FIXTURE.csv` has the first five archived R items per model and five stress items (slopes 0.2 to 4, reversed steps, thresholds 0.001 apart).

| Check, largest absolute difference | theta | SD |
|---|---|---|
| R enumeration, 6 fixtures, all 31 masks, 1,626 totals | 1.5e-14 | 8.2e-15 |
| Totals with log-mass -1950 against the exact normal limit | 1e-11 relative | 1e-11 relative |
| Complete data against the existing EAPsum | 1.4e-14 | 1.7e-14 |

Reproduce: `Rscript reference.R FIXTURE.csv REFERENCE.csv`, then `pytest tests/test_masked_eapsum.py`.

## Limits
Conditional on item parameters: calibration uncertainty is not included. The SD is a posterior SD, not a sampling SE.
