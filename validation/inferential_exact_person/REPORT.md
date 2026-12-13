# Deterministic inferential audit of the 101 original cells (baseline ca41df9)

No inventory status, gate, fixture, estimand or production change. 0 Monte Carlo. Runtime: RSM 22 s, DIF 3 s (1 CPU).

## Result: 0 original cells recoverable without inventing gates or changing estimands
Two deterministic results remove the scientific basis for future campaigns on 9 cells. Both are classification evidence; neither is a certification.

### 1. RSM person intervals (7 cells; `exact_rsm_person.py`, `EXACT_RSM_PERSON.json`)
At the registered frozen point (J8/C4, sigma=.978), the RSM is a one-parameter exponential family in theta with sufficient statistic R. Every MLE/MAP/EAPsum interval is therefore a function of R, and its known-item coverage is computed exactly for every theta.

| Interval | min conditional coverage, theta in [-4,4] | marginal N(0,sigma^2) | 2-sigma tails |
|---|---|---|---|
| MLE +/- 1.96 SE (nonextreme R) | .772 | .962 | .950 / .957 |
| MAP +/- 1.96 curvature SD | 0 | .946 | .789 / .691 |
| EAPsum +/- 1.96 SD | 0 | .953 | .804 / .816 |
| Exact equal-tailed inversion (MLR) | .9508 (all theta, theorem) | .971 | .987 |

Exact inversion also holds on the four registered partial patterns (min .9515–.9543), and for the extreme condition conditional on R in {0, 24} (.975).

- **Method-specific intervals fail.** They fail conditional and tail claims even with true items. Repeated-calibration coverage converges to these values as the calibration sample grows, so a campaign for conditional/tail claims of these intervals is predicted to fail.
- **The B rationale is contradicted for the tails.** The "conventional Wald defensible" basis for RSM MLE fails at |theta| ~ 4.
- **Only the exact interval is valid.** It is a different estimand: prior art Klauer (1991), already noted in `mega_scientific_closure_iii/INFERENCE_PLANNING.json`. Its known-item validity does not satisfy the registered repeated-calibration mechanism, and no RSM coverage gate is registered. Not recovered.

### 2. Observed-score DIF under impact + heterogeneous discrimination (`../inferential_dif_sufficiency/`)
The exact population law of (group, score, studied item) was computed for a DIF-free studied item: Lord–Wingersky recursion plus Gauss–Hermite integration with 201 nodes.

- **Rasch:** the MH population log-odds is exactly 0, as sufficiency predicts.
- **2PL with discriminations .5–2 and impact muF = -.5 / -1:** the MH log-odds is .066–.222 in magnitude.
- **Consequence:** the logistic-regression noncentrality grows linearly in N. Type I at N = 2000 is .089–.343 and tends to 1.

This proves that the confirmatory FWER estimand is unattainable as N grows for the observed-score matching methods: MH and LR, computed here. Mantel, ordinal LR and SIBTEST share the same non-sufficient matching, but this is not computed here, so it remains a hypothesis. The principle is prior art (Zwick 1990; Meredith & Millsap 1992). This adds an exact deterministic demonstration on a declared design.

Recommendation, which is the maintainers' decision: classify the MH and LR cells as provably uncontrollable, not as requiring simulation.

## Not changed / limitations
- **Model-based DIF cells (2PL Lord/Wald, GRM LR, Raju) are not covered by this argument.** 1PL free-sigma Lord is misspecified under heterogeneous discrimination, but that is not computed here.
- **Remaining cells were not attempted:**
  - MIRT and IRT item Wald, equating and link regions: finite-sample coverage of an asymptotic method has no parent-scope-wide deterministic proof.
  - Missing-data cells: estimand undefined.
  - NRM fit p-values: the statistic is undefined, or a refit-based null would be needed.
  - MFRM LR: prerequisites unresolved.
- **DIF design is illustrative:** J=20, b equally spaced, discriminations .5/1/1.5/2. It is not the registered DIF fixture.
