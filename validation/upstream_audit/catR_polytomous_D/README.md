# catR 3.16 / 3.17: polytomous derivatives omit D (PCM, GPCM, RSM)

Evidence only; nothing submitted. The R/ sources of catR 3.16 and 3.17 are identical. Executed with R 4.3.3; scripts are in `scripts/` and outputs in `results/executed_output.txt`. AI-assisted: the analysis and scripts were produced with Claude (Anthropic) and the results were checked by execution.

## Experimentally verified
1. **Defect, D ≠ 1 (PCM and GPCM, at D = 1.7).** `Pi()` applies D in the probabilities but not in the derivatives: in `R/Pi.R`, `v` is a·k (GPCM) or k (PCM) instead of D·a·k or D·k.
   - `dPi` is exactly 1/D times the true derivative (ratio 0.588235).
   - `Ii` is 1/D² of the closed form D²a²·Var(K): 0.717221 instead of 2.072768 (GPCM); 0.634688 instead of 1.834247 (PCM).
   - The probabilities themselves are correct (closed-form error ≤ 6e-17).
   - At D = 1 everything is exact.
2. **GPCM estimation at D = 1.7** (3 items):
   - ML θ is correct to 1.3e-5 (rescaling the score does not move its root), but the ML SE is 0.690813 instead of 0.406361, a ratio of 1.700 = D.
   - BM θ is 0.165738 instead of 0.182240, and the BM SE is 0.569396 instead of 0.376973 (ratio 1.510, **not** D; the BM SE combines the misscaled information with the prior and is evaluated at a biased θ).
3. **Correct:**
   - 4PL P, dP, d²P and information;
   - GRM and NRM P, dP, I and J at D = 1.7;
   - 3PL ML, BM, WL and EAP θ and SE (differences ≤ 7e-6 come from optimizer or quadrature tolerance);
   - 2PL with NA: identical to dropping the item.
4. **Documented convention:** ML with all responses correct returns θ = 4 (the search bound) with SE 3.669.

## Analytical implications (not executed)
- **RSM:** same `v` construction, so presumably affected.
- **WL θ and SE (polytomous, D ≠ 1):** the bias-correction term J/(2I) is presumably scaled by 1/D, which would bias θ; the SE is presumably inflated. The size is not established.
- **EAP θ and posterior SD:** these use probabilities only, so they are presumably unaffected. Not verified for polytomous models; the EAP code path was not inspected.
- **MFI item selection:** information is scaled by the same 1/D² at every θ, so the item ranking is presumably unchanged.
- **Jeffreys prior:** the constant factor cancels in its derivative, so presumably unaffected.
- **Precision stopping:** SEs that depend on information (ML, BM, WL) are presumably inflated, which would lengthen tests. The size depends on the estimator, as the BM result above shows.

## Untested
MGRM, MPCM, RSM (executed), the ROB estimator, KL/KLP, MEI and MEPV criteria, Jeffreys prior (executed), and stopping rules.

## Corrections to earlier informal statements
- "BM SE is D times too large" is incorrect; only the ML SE ratio equals D.
- Statements that WL, EAP SD, item selection and stopping are affected were analytical, not experimental. For EAP and MFI, the analysis suggests they are **unaffected**.

## Documentation conflict
`?Pi` and `?thetaEst` state that D is "ignored if model is not NULL", yet D is applied to the polytomous probabilities.
