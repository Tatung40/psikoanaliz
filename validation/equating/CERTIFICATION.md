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

## Gap closure (separately registered R reference `reference_gap.R`; run 46183580176)

The original runs and their failures stay unchanged above. Tolerances are unchanged: 1e-9 for equate; 1e-6 for equateIRT, which prints full precision; 1e-5 for plink constants.

| Gap / method | Root cause or API | Result |
|---|---|---|
| NEAT frequency estimation (was 2.6e-9) | Inversion did not follow equate `equip`: percentile ranks and the Y CDF are rounded to 10 decimals; when Y has zero cells, the upper and lower inverses are averaged. Ported exactly; the counting formula is untouched. | PASS, 5.0e-14 |
| Loglinear presmoothing (was 5.0e-9) | The inversion fix reduces the gap to 2.5e-9 against **R default**, a residual that comes entirely from glm stopping early (equip on R's own smoothed frequencies reproduces R to 5e-14; R's third-moment residual is 8.2e-7). The R-default FAIL is preserved. | **High-precision R reference** (`equate:::sf` + `glm(epsilon=1e-12)`): PASS, 5.0e-14. No default-R equivalence is claimed. |
| EG/SG linear | equate `var.freqtab` uses N−1; equal-N fixtures had hidden the convention (defect found) | Unequal-N fixture: PASS, 5.3e-14 |
| Mean equating, unequal ranges | equate general linear: slope = ratio of score ranges | PASS, 4.3e-14 |
| Circle-arc (EG, SG, NEAT ×5) | equate `circlearc`, `simple=TRUE` | PASS, ≤ 7.6e-14 |
| External-anchor Levine (mean, linear, true score) | equate `internal=FALSE` | PASS, ≤ 4.4e-14 |
| Counterbalanced (CB) mean/linear | equate `design="cb"` | PASS, ≤ 4.6e-14 |
| CB equipercentile | In equate this path equates only the X margins of the two groups, not X→Y | OUT OF SCOPE (not a valid documented method) |
| Postsmoothing | Not available in equate, plink or equateIRT | OUT OF SCOPE |
| Kernel equating (kequate), simultaneous multiple-form linking (equateMultiple) | R-supported | NOT IMPLEMENTED in this release |
| equateIRT 3PL direct (MM, MS, mean/gmean, HB, SL) | `alldirec`, 30-point GH quadrature | PASS, ≤ 4.7e-9 |
| equateIRT 1PL (A=1): MM, MS, HB, SL | itmp=1 | PASS, ≤ 2.8e-8 |
| Chain, reverse chain, unweighted bisector, chained TSE | `chainec`, `bisectorec`, `score` | PASS, ≤ 2.4e-8 |
| plink multiple-group (3PL, GRM; 3 groups) | `plink` with list of `common` | PASS, ≤ 1.2e-6 |
| NRM | plink documented `act.nrm` example (60 anchors): probabilities 5.6e-16; Haebara Q1 / symmetric | PASS, ≤ 4.6e-7 |

**NRM decisions:**
- Production label: EXPERIMENTAL. The earlier synthetic 5-anchor fixture failure (negative or degenerate A, S4 extraction error) is preserved.
- NRM MM, MS and SL are WITHHELD: they have no meaningful definition for unordered categories.
- NRM score equating is refused.

**Notes:**
- For equateIRT's `bisectorec`, explicit diagonal covariance matrices were supplied only to satisfy the API. Unweighted coefficients do not depend on them; the weighted bisector and SEs are WITHHELD.
- Chain linking with non-symmetric criteria is direction-dependent (forward∘reverse ≠ identity). The UI reports this.

## Final cycle (separately registered R reference `reference_final.R`; run 46220574239)

R 4.6.1; equateMultiple 1.2.0, kequate 1.6.4, plink 1.5.1, equateIRT 2.5.2. Archive: `r_reference_final_run_46220574239.txt`. Comparison script: `compare_final.py`, which writes `evidence_final.json`.

Tolerances were predeclared before comparison:
- multiec A/B: 1e-6;
- kernel bandwidth: 1e-6;
- kernel equated scores: 1e-5 (R `uniroot` tol 1e-6);
- plink constants: 1e-5;
- TSE/OSE tables: 1e-4.

No corrective iteration was needed. This entry supersedes the earlier "NOT IMPLEMENTED" row for kernel and simultaneous linking.

| Scope | Method | Result |
|---|---|---|
| Simultaneous multiple-form linking, 3PL/2PL (3 forms; reference form 1 and 2) | multiple mean-mean (exact `ipfRcpp` port), mean-geometric mean (Haberman OLS), IRF, TRF (≥2-form items, 30-point normal GH, joint minimization) | PASS, ≤ 7.0e-8 |
| Simultaneous, 1PL (A=1) | mean-mean / mean-gmean (B by OLS) | PASS, ≤ 1.5e-15 |
| Simultaneous, 1PL IRF/TRF | R `nlminb` convergence = 1 (did not converge); R's objective at its own solution is higher than Python's; Python is base-invariant | **LIMITED EVIDENCE** (≤ 4.1e-3; not certified, label shown in UI) |
| Common-scale invariance | base-2 constants = base-1 constants ∘ (A→B) | ≤ 2.9e-9 |
| Likelihood-based simultaneous linking (`lik`, `indlik`) | requires item-parameter covariance; R errors without it | WITHHELD |
| Polytomous simultaneous linking | equateMultiple is dichotomous-only | OUT OF SCOPE |
| Kernel equating EG, SG, CB, NEAT-PSE, NEAT-CE × Gaussian, logistic, uniform (15 cases) | `smoothed=FALSE`; PEN1 bandwidth (Brent; ulimit 4 for EG, 10 otherwise, uniform 1/(2·bunif·(1−0.61803))); N/(N−1) variance; CE through the continuized anchor | PASS: equated scores ≤ 4.4e-7, h ≤ 1.1e-8 |
| Kernel NEC (covariates) | no covariate input infrastructure | R-SUPPORTED BUT NOT IMPLEMENTED |
| Kernel SEE / SE / presmoothed kernel | — | WITHHELD |
| Polytomous chain GRM, GPCM (X, Y, Z; GPCM forms have unequal length and category counts) | plink multi-group SL; Z→Y→X composition; TSE and OSE (single population) | constants ≤ 1.9e-6; TSE ≤ 4.8e-6; OSE (scores 1..max) ≤ 4.6e-6 — PASS |
| Polytomous bisector | no R reference | OUT OF SCOPE |

All earlier certificates and negative evidence are unchanged.
