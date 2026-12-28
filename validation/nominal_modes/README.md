# Nominal response model: MLE existence and WLE mode check

Items are known. log p_jk = a_jk theta + b_jk - log sum_l exp(a_jl theta + b_jl). Diagnostic functions only: production scores, bounds and
refusals are unchanged, no interval is produced, and the 699 historical statuses are unchanged.

## MLE
Let T be the sum of the chosen slopes over observed items, and E, Var the category moments at theta.

- Score: l'(theta) = T - sum_j E[a_j]. Curvature: l''(theta) = -sum_j Var(a_j) = -I(theta).
- If some observed item has unequal slopes, I > 0 everywhere, so l' is strictly decreasing. Its limits are T - sum min a_j at -infinity and
  T - sum max a_j at +infinity, because the softmax concentrates on the categories with the extreme slope, tied or not.

**Theorem.** With at least one nonconstant observed item, a finite MLE exists if and only if sum min a_j < T < sum max a_j, and it is unique.
If T equals an end, l is strictly monotone and its supremum is approached only at -infinity or +infinity. If every observed item has equal slopes,
l is constant and theta is not identified. With no response there is no likelihood.

T equals an end exactly when every chosen slope is an extreme slope of its item. The code tests that item by item, so it compares no rounded sums.
The statement uses slopes only, so relabelling categories or adding a constant to an item's slopes or intercepts changes nothing. Lowest or highest
category labels are not an extremity criterion. A finite MLE outside [-6, 6] is reported as `outside_bounds`, not as infinite.
The solver is Newton's method inside a bisection bracket on the decreasing score.

**Rounding.** Computed directly, T - sum E[a_j] has a rounding floor near 1e-15, and the error in theta is that floor divided by I. The first version
of the solver lost all accuracy this way for I below about 1e-15. With r the most probable category of each item, the same score is
sum (a_jx - a_jr) - sum_j sum_k p_jk (a_jk - a_jr). The first sum is exact before its single rounding. At the root both sums are equal, and since
I >= sum_j p_jr sum_k p_jk (a_jk - a_jr)^2 with p_jr >= 1/K, their size is at most K I / (smallest nonzero slope gap). The error in theta is
therefore of the order of the relative error of the probabilities, however small I is. If I < 1e-290 the result is `unresolved`.
`weak_information.R` checks this in base R with a score summed over response patterns, positive and negative parts apart, so nothing cancels:

| Information | theta error before | theta error after | SE before | SE after |
|---|---|---|---|---|
| 1.7e-5 | 1.0e-10 | 6.9e-18 | 2.2e-15 | 2.0e-15 |
| 5.3e-12 | 6.6e-4 | 1.5e-16 | 2.7e-6 | 4.4e-16 |
| 1.1e-20 | 3.1 | 9.7e-16 | wrong | 1.8e-15 |
| 2.1e-42 | 13, class `outside_bounds` | 6.1e-16, class `finite` | wrong | 6.9e-15 |

## WLE
f = l + log(I)/2 on [-6, 6]. For this model I' is the sum of third central moments, so f' is Warm's weighted score.

1. l'' >= -sum D_j^2/4 with D_j = max a_j - min a_j (Popoviciu).
2. I = sum over j and k<l of (a_jk - a_jl)^2 p_jk p_jl. Each log term has second derivative -2 Var_j >= -D_j^2/2. The second derivative of a log-sum
   is a weighted mean of these plus a variance, so (log I)'' >= -max D_j^2/2.
3. Hence f'' >= -B, B = sum D_j^2/4 + max D_j^2/4, and on a cell of width w, f is at most the larger end value plus B w^2/8.
4. |third central moment| <= D^3/(6 sqrt 3). With the mean, covariance and third-cumulant terms of the log-sum,
   |f'''| <= sum D_j^3/(6 sqrt 3) + 3.93 max D_j^3.

A candidate passes only if |f'| <= 1e-5; f'' < 0 on an interval around it, from 256 midpoints plus bound 4; f' changes sign across that interval; and
adaptive cells exclude every value within 1e-6 of f outside it. Then the finite-domain maximum is unique and lies within |f'|/min|f''| of the candidate.
Otherwise the result is `not_stationary`, `not_a_maximum`, `higher_value`, `tied_or_unresolved`, `boundary` or `no_information`.
Floating point is covered by an allowance of 1e-10 times the size of the terms, not by interval arithmetic. Nothing is claimed outside [-6, 6].

## Evidence
`reference.R` uses base R only: log-likelihood by enumeration, information by pairwise products, `uniroot`, and a 0.02 grid with every peak refined.
Fixtures: the archived eight items, the same items with permuted labels, and adversarial sets with tied, two-peaked, constant and distant items.
Reproduce: `Rscript reference.R ITEMS.csv RESPONSES.csv REFERENCE.csv`, then `pytest tests/test_nominal_modes.py`.
