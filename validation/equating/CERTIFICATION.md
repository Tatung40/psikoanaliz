# Test equating & linking — certification ledger (Policy D)

Independent R references (CI runs 46173192602 and 46173780153; raw `EQREF` lines are archived here):
R 4.6.1, equate 2.0.9, plink 1.5.1, equateIRT 2.5.2. Fixtures are deterministic (`fixtures/`).

Tolerances were declared before comparison:
- 1e-9 against equate (full double precision);
- 1e-5 for plink linking constants (plink prints 6 decimals);
- 1e-4 for plink equating tables.

Evidence files are `evidence_ctt.txt` and `evidence_irt.json`, regenerated exactly in `tests/test_equating.py`.
Production labels come from `core/equating_scope.py`.

| Family | Scope | Status | Max \|Δ\| |
|---|---|---|---|
| CTT EG/SG | mean (equal ranges), linear, equipercentile | NUMERICALLY CERTIFIED / SCOPED | 5.3e-14 |
| CTT EG/SG | equipercentile + loglinear presmoothing | LIMITED EVIDENCE | 5.0e-9 (R glm epsilon 1e-8) |
| CTT NEAT | mean/linear: nominal weights, Tucker, Levine (internal anchor), chained; linear Braun–Holland; Levine true score; chained equipercentile | NUMERICALLY CERTIFIED / SCOPED | 5.2e-14 |
| CTT NEAT | frequency-estimation equipercentile | LIMITED EVIDENCE | 2.6e-9 (unexplained after 2 iterations) |
| IRT linking | MM, MS, Haebara, SL (Q1 and symmetric): 3PL, 2PL, GRM, GPCM, mixed 3PL+GPCM | NUMERICALLY CERTIFIED / SCOPED | 1.3e-6 |
| IRT linking | 1PL/Rasch, PCM: mean shift with A=1 | NUMERICALLY CERTIFIED / SCOPED | 5.6e-7 |
| IRT TSE | 3PL, 2PL, GRM, GPCM, mixed (SL); 1PL/PCM (A=1) | NUMERICALLY CERTIFIED / SCOPED | 1.1e-5 |
| IRT OSE | same models; scores 1..max | NUMERICALLY CERTIFIED / SCOPED | 1.1e-5 |

**Conventions established against R (documented, not tuned):**
- equate uses sample (N−1) moments for Tucker, Levine and nominal weights.
- plink's Haebara uses the correct-response probability for dichotomous items.
- plink's OSE uses the supplied population for both groups on the base scale.
- plink fixes the lowest OSE score to 0; this module keeps Kolen–Brennan continuization and does not clip.

**Negative evidence (kept):**
- equate mean equating with unequal score ranges uses a scale-ratio slope (refused here).
- With free A, plink rescales 1PL/PCM items by keeping a = 1 (inconsistent): free-A Rasch/PCM linking is WITHHELD.
- plink NRM linking gave degenerate or negative A: NRM linking is WITHHELD and NRM score equating is refused.

**WITHHELD or out of scope:**
- standard errors, confidence intervals and bootstrap;
- external-anchor Levine;
- circle-arc, counterbalanced and postsmoothing;
- RSM;
- multiple-group, chain and concurrent linking (R support exists, but not implemented in this release);
- multidimensional equating.
