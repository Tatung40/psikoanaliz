# Real-data comparison with ShinyItemAnalysis (user acceptance, 2026-11-30)

Data: 707 persons x 25 multiple-choice items with the supplied answer key (local only; no participant data or
per-person results are committed). Response codes: A-E, blank (6117 cells) and H (10 cells, meaning unknown).

## ShinyItemAnalysis 1.6.0 settings (source: inst/ShinyItemAnalysis/server/IRT.R, server/Data.R, ui/uiSetting.R, ui/uiData.R)
- Scoring: `mirt::key2binary(nominal, key)` (codes that do not match the key, incl. H, score 0; NA stays NA), then
  "Replace missing values by 0" (checkbox default TRUE) sets NA to 0.
- Rasch: `mirt(itemtype="Rasch")` (slope fixed at 1, latent variance free). 1PL: `itemtype="2PL"` with
  `CONSTRAIN = (1-J, a1)` (one shared slope, latent N(0,1)). 2PL/3PL/4PL: `mirt(model=1, itemtype=..., SE=TRUE)`.
- Estimation: EM/MML, no priors (3PL/4PL ML), `NCYCLES = 500` (UI default), mirt defaults otherwise
  (TOL 1e-4, 61 quadrature points for one factor, IRTpars slope-difficulty parameterisation, D = 1).
- Person scores: `fscores(fit, full.scores.SE = TRUE)` = EAP with posterior SD (mirt default grid).

## EserPsychometrics defaults that differ
- 3PL/4PL: MAP with library default item priors is the default (ML available); comparison below is ML vs ML.
- 1PL/2PL person scores: EAP on a 161-point [-4, 4] grid; R fscores uses 61 points on [-6, 6]. With identical item
  parameters this alone explains the person-score differences (reproduced to 1e-6).
- 3PL/4PL person scores: EAP GH241 (reported) verified against GH121, and against GH481 when GH121 is too coarse.

## Results (R mirt 1.48; Python = app code paths; max absolute differences)
| Model | Converged Py/R | a,b | c,d | LogLik / AIC / BIC (Py-R) | θ end-to-end | θ fixed items | ICC / IIF(rel) / TIF(rel) | valid θ Py/R |
|---|---|---|---|---|---|---|---|---|
| 1PL | True/True | 0.0032 | 0 | +0.00035 / -0.0007 / -0.0007 | 0.014 | 0.012 | 0.0012 / 0.002 / 0.0014 | 707/707 |
| 2PL | True/True | 0.002 | 0 | +0.00707 / -0.0141 / -0.0141 | 0.0221 | 0.021 | 0.0012 / 0.002 / 0.0015 | 707/707 |
| 3PL | True/True | 0.017 | 0.0079 | +0.0738 / -0.148 / -0.148 | 0.0128 | 1.9e-06 | 0.0076 / 0.013 / 0.0043 | 707/707 |
| 4PL | True/True | 1.5 | 0.26 | -1.47 / +2.93 / +2.93 | 0.184 | 9.7e-07 | 0.21 / 0.035 / 0.014 | 707/707 |

Fixed-item EAP for 3PL/4PL uses the app default (MAP) item parameters in both systems.
4PL ML: the Python EM solution has a log-likelihood 1.47 lower than R's (local maximum of a weakly identified
model); item parameters, θ and ICC therefore differ beyond tolerance (optimization/convergence difference).
