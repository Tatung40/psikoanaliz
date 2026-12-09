# Technical Validation Manual: inferential outputs (conditional closure, 2026-12-09)

Source of record: `validation/global_output_closure/INFERENTIAL_CONDITIONAL_CLOSURE.json`, which lists all 101 cells.

- Denominator: 699.
- Canonical inventory status is unchanged; every listed cell remains `REQUIRES INFERENTIAL VALIDATION`.
- Conditional availability never counts as certification.

## Categories
| Cat. | Meaning | Cells | User-facing policy |
|---|---|---|---|
| A | Numerically validated and inferentially supported within a defined qualified scope | 3 (PCM item steps; SG linear; SG equipercentile) | Shown only within the declared qualified population. The parent scope stays unconfirmed. |
| B | Numerically validated (independent R parity) plus conventional asymptotic inference with explicit assumptions; finite-sample coverage unconfirmed | 44 (GRM/GPCM/NRM complete Wald 6; MIRT item CI 23; HB/SL link regions 8; observed-score CI 5; RSM MLE person CI 2) | R-style table (estimate, SE, 95% CI as in mirt `coef(printSE=TRUE)`, equateIRT, equate/kequate, `fscores(full.scores.SE=TRUE)`) with one methodological note per table. No certification badge. |
| C | Unreliable, undefined, excluded or contradicted by archived failures | 54 (previous 48; RSM MAP/EAPsum frequentist CI 5; partial MNRM3D item CI 1) | Withheld. |

## Assumptions required for category B
| Output | Assumptions |
|---|---|
| Item Wald CI | Regular interior ML point; observed information is positive definite; asymptotic normality; model correctly specified; complete data (or the registered mask). |
| Link region | Independent forms; full within-form ML covariance; delta method. |
| Observed-score CI | Declared sampling design (EG or SG); delta-method SEE. |
| RSM MLE person CI | Items treated as known (frozen point), regular interior likelihood point. No MLE interval for extreme patterns. MAP curvature and EAPsum posterior SD do not establish frequentist sampling SE or coverage. |

## Standard warning text (TR), one line per table
"Güven aralıkları asimptotik Wald yaklaşımıdır; bu kapsamda sonlu örneklem kapsaması doğrulanmamıştır."

## Not overridden
- Historical coverage failures: #189 3PL; MAP Wald / P1 one-step mismatch; #193 4PL.
- Existing withholding rules.
- U1–U12.
- Original thresholds.

## Implementation status
Category B display changes need regression evidence for each output before release. This loop changed no production code.

## Post-Claude audit correction
Five RSM MAP/EAPsum rows and the partial MNRM3D item-CI row are category C. Their former category-B rationale conflated posterior uncertainty with sampling uncertainty, or assumed numerical prerequisites despite archived failures. No canonical inventory status or existing valid certificate changes.
