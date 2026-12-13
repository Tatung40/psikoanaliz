# Phase 2: recovery paths (builds on 0f5f9f1). No status, gate, fixture, estimand or production change; 0 Monte Carlo.

Labels: EXACT = exact identity or finite law; QUAD = Gauss-Hermite quadrature (≥61/201 nodes); ASYM = asymptotic approximation.

## 1. RSM person interval with calibration uncertainty — `calibration_union_rsm.py` (9 s)
NEW interval method: a monotone corner union of exact score-inversion intervals over a Bonferroni calibration box. It does not replace the method-specific MLE/MAP/EAPsum outputs of the 7 original cells.

- **Proof (EXACT):** R is stochastically decreasing in every delta_j and tau_s (MLR). So the exact endpoints are monotone in all item parameters, and the union over a box needs only two corner solves per score.
- **Coverage over repeated calibrations:** at least (1 − a_box)(1 − a_person) = .95, because the calibration and person data are independent (Berger–Boos-type). The only ASYM part is box coverage: a Wald box from the expected MML information at N = 300, computed EXACTLY over all 4^8 patterns with QUAD 61 nodes.
- **Verified:** monotonicity holds. With the true items inside the box, coverage is ≥ .9977 on θ in [−4, 4]. Mean width is 3.86, versus 2.53 for the known-item exact interval.

Status: candidate method. Its box coverage and the absent RSM person gate still block certification.

## 2. DIF on the REGISTERED fixture (K=20, A_REF, B_REF, mu = −.5, 500/500 and 1000/200)
**Weighted-score matching — `weighted_score_mh.py` (13 s).**
- EXACT: with known 2PL slopes, any score determining W = Σ a_j x_j (here (t, s), encoded as integer weights 200 + k_j) is sufficient. Given the stratum, the item law is theta-free.
- Consequence: the exact stratified-hypergeometric test has finite-sample Type I ≤ α, and Holm over items gives exact FWER ≤ α under impact. This is prior art in spirit (OPLM, Verhelst & Glas 1995).

Asymptotic MH Type I at the registered N (QUAD + ASYM, max over the 20 null items):

| Matching score | 500/500 | 1000/200 |
|---|---|---|
| Total score | .0606 | .0575 |
| Exact sufficient (t, s) | .0500 | .0500 |
| Lattice round(10a) | .0501 | .0501 |
| Lattice round(2a) | .0525 | .0518 |
| Slopes ±.10 in error | .0502 | .0501 |
| Slopes ±.05 in error | .0501 | .0500 |

- Exactness requires known slopes. With slopes estimated from the same data, the conditioning becomes data-dependent, so only the ASYM robustness above applies.
- No finite-sample power or FWER Monte Carlo was run.

**Model-based DIF — `rasch_projection_lord.py` (1 s).**
- EXACT identity: Rasch MML depends only on item totals and the score law, so the population KL projection is computed exactly (QUAD; max |gradient| 3e-7).
- 1PL free-sigma Lord under the registered heterogeneous slopes: linked DIF-free differences reach .194 logit. Asymptotic Type I tends to 1; the approximation gives max .29, with 12/20 items above .075 at 500/500.
- 2PL Lord/Wald, GRM LR and Raju on 2PL are correctly specified, so the projection is the truth and the null is asymptotically exact (theorem). Their finite-sample FWER still needs the registered Monte Carlo gates.

## 3. Not attempted (no executable result)
- **MFRM interaction LR:** the TAM normalized-likelihood prerequisite is unchanged.
- **NRM G2:** a deterministic weighted-χ² (Rao–Scott-type) asymptotic null is a candidate, not implemented.
- **Missing-data SE/CI:** the downstream estimand is undefined by policy.

## Recovery
**0 original cells certified.** Candidate methods: the RSM union interval, and exact weighted-score MH/Holm, which is EXACT given known slopes. Both are new outputs, not replacements for the original ones.

Falsified on the registered fixture: 1PL free-sigma Lord, and total-score MH beyond the asymptote. Total-score MH at the registered N is inside the .025–.075 band by the ASYM computation, so its C rationale is N-dependent.
