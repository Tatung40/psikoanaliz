# DIF method × output certification matrix — Policy D (hybrid), final 2026-11-27

Levels: **NUMERICALLY CERTIFIED** (pre-registered agreement with an external R package) · **INFERENTIALLY CERTIFIED — SCOPED** (pre-registered size/FWER/power gates passed in a stated domain) · **VALIDATED WITH LIMITATIONS** (numerical agreement + documented inferential limitation; screening use) · **EXPERIMENTAL** · **WITHHELD** (not displayed/closed).
No DIF output is INFERENTIALLY CERTIFIED today.

| Method | Output | Level | Evidence |
|---|---|---|---|
| Binary MH | χ²_MH (cc .5), α_MH, ETS Δ, p, BH p, purified χ² | NUMERICALLY CERTIFIED | difR 6.1.0, 2 complete fixtures, ≤2.8e−13 (A) |
| Binary MH | lnOR 95% CI | VALIDATED WITH LIMITATIONS | own R formula only (C) |
| Binary MH | p for DIF decisions | VALIDATED WITH LIMITATIONS — screening only | archived MC R=100 (B) |
| Binary logistic | LR omnibus, LR uniform, p, Nagelkerke ΔR² | NUMERICALLY CERTIFIED | difR difLogistic ≤9.0e−13 (A) |
| Binary logistic | LR non-uniform | NUMERICALLY CERTIFIED (statistic) | difR 6.1.0 difLogistic(type="nudif") ≤4.55e-13 (gap closure) |
| Binary logistic | Jodoin–Gierl class | VALIDATED WITH LIMITATIONS | not an R estimand; own classification rule (C) |
| Binary logistic | p for DIF decisions | VALIDATED WITH LIMITATIONS — screening only | Type I .073 under impact (B); .062–.067 2PL+impact (E) |
| Ordinal Mantel | χ² | NUMERICALLY CERTIFIED (χ² only) | coin 1.4.6 independence_test ≤3.85e-13 (gap closure); SMD remains own R (C); purification not claimed |
| Ordinal Mantel | SMD | VALIDATED WITH LIMITATIONS | own R code (C) |
| Ordinal logistic | LR (omnibus) | NUMERICALLY CERTIFIED (statistic) | difNLR 1.5.2.2 difORD(cumulative, type=both, purify=FALSE) ≤2.37e-9 (gap closure); ΔR² and adjacent models not compared |
| Ordinal Mantel / LR | p for DIF decisions | VALIDATED WITH LIMITATIONS — screening only | null Type I .062–.074 under impact (B) |
| SIBTEST (original) | β, χ², p | NUMERICALLY CERTIFIED as Python mirt = R mirt 1.48 | same algorithm, two implementations — not an independent algorithm (A) |
| SIBTEST crossing | β_cross | EXPERIMENTAL | analytic checks only; difR::difSIBTEST(type="nudif") / R mirt 1.48 on one fixture — M7 differs (max |Δβ|≈0.0089); same-algorithm implementation, not independent; not certified |
| Raju signed/unsigned areas | signed, unsigned | NUMERICALLY CERTIFIED (areas only) | difR 6.1.0 RajuZ, fixed identical [a,b], c=0; aligned max |Δ|=3.3e-15 (sign convention: production = −difR signed); p/Z WITHHELD |
| Binary logistic | LR non-uniform | NUMERICALLY CERTIFIED (statistic) | difR 6.1.0 difLogistic(type="nudif", purify=FALSE) ≤4.55e-13; Jodoin–Gierl class not an R estimand — remains VALIDATED WITH LIMITATIONS |
| Ordinal logistic | LR (omnibus) | NUMERICALLY CERTIFIED (statistic) | difNLR 1.5.2.2 difORD(model="cumulative", type="both", match="score", purify=FALSE) ≤2.37e-9; adjacent/default and IRT matching not used |
| Ordinal Mantel | χ² | NUMERICALLY CERTIFIED (χ² only) | coin 1.4.6 independence_test(y ~ group | match, teststat="quadratic") ≤3.85e-13; mh_test NOT COMPARABLE (design); SMD/purification not claimed |
| IRT-LR 2PL, Lord χ²/Wald 2PL | statistics, contrasts, covariance | NUMERICALLY CERTIFIED vs mirt (prior PRs) | DIF_CENTER.md, DIF_WALD_LORD_REFERENCE.json |
| IRT-LR / Lord / Wald | p for DIF decisions | VALIDATED WITH LIMITATIONS — screening only | MC R=40, no cluster MCSE (B) |
| Lord 1PL fixed-SD | p / inference | WITHHELD (descriptive only) | DIF_CENTER.md |
| Rasch free-SD Lord | statistics | VALIDATED WITH LIMITATIONS (gated) | DIF_CENTER.md |
| 3PL/4PL bootstrap LR | bootstrap p | EXPERIMENTAL | one design; null 3PL .045 [.027,.071] (B) |
| GRM / polytomous DIF | contrasts, curves | VALIDATED WITH LIMITATIONS (30 paired seeds) | DIF_CENTER.md; FWER not certified |

## Evidence classes and corrections
- **(A) Archived CI evidence** `evidence/dif_difr/COMPARISON_v2.json`: **23 substantive comparisons passed + 3 empty SIBTEST comparisons** (`dif2pl_none` has every item as anchor, no suspect item) — not 26 substantive passes. `dif1pl_uniform` excluded (1174 missing responses; observed-score DIF refuses missing data).
- **Gap closure (2026-12-01)** `evidence/dif_gap_closure/COMPARISON.json`: Raju areas (difR RajuZ), LR non-uniform (difLogistic nudif), ordinal LR (difNLR difORD cumulative), ordinal Mantel χ² (coin independence_test). Crossing SIBTEST FAIL on M7.
- **(B) Archived MC** `evidence/p2_dif/dif_validation_study.json`: R=40–100 datasets, item-pooled CIs, no dataset-cluster MCSE → cannot certify. The **FWER .24** figure is exactly: ordinal MH, *DIF* condition (FWER among truly null items), N 500/500, μ_F=−.5, BH (`summary` row "ordinal MH DIF −0.5"); null-condition ordinal MH FWER_BH is .09 (μ_F=−.5) and .07 (μ_F=0).
- **(C)** own R re-implementation (`validation/dif_classical_r`), independent code but not an external package.
- **(E) Exploratory only** `evidence/dif_impact_explore/EXPLORE.json` (R=100/cell, seed 20261127041, cluster MCSE .005–.008); diagnostic, not confirmatory.
- Confirmatory 36×500 campaign: **not launched** (Policy D); design draft retained, unregistered.

## Production safeguards
Texts: `core/dif_policy.py` (OBSERVED_SCORE_NOTICE, SCREENING_STATUS, SIBTEST_NOTE). **Not wired into the screens**: `core/dif_classical.py`, `core/dif_center.py`, `ui/dif_classical_view.py`, `ui/dif_center_view.py` are protected/frozen sources (NON_DIF_IRT_PROTECTED_SOURCES.json; ordinal_dif_impact_zero metadata); wiring needs a declared source amendment. Existing on-screen impact warnings and all output suppression (incl. closed 3PL/4PL bootstrap p) are unchanged.
