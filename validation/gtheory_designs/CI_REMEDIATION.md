# Targeted remediation of CI 49454117580 and 49454117678
Prior head: 83a298b3a2b0e290872a17fbe514ee2317971644. Previous executed result: 7/8 registered designs pass; multifacet FAIL; two legacy UI cases FAIL. No earlier evidence or threshold is changed.

## Multifacet
Artifact 16840860844 contains multifacet/PYTHON_RAW.json and R.log. The 72-row, 14-random-component fit reports converged=true, singular=false, hessian_pd=false, absent Hessian/gradient diagnostics, and withheld G/Phi. R then rejects bare NaN in case.json. The pinned lme4 2.1-0 source uses calc.derivs=NULL and the default npar<10 automatic derivative limit. Explicit calc.derivs=TRUE is requested only for structured fits with at least 10 terms. Same optimizer, data, estimand and gates. No derivative or Hessian acceptance criterion is relaxed. The R source reversal must reconstruct the identical historical source.
JSON null represents a withheld coefficient, and R retains objective evidence while marking the coefficient case FAIL. R process diagnostics are recorded before checking the exit status, never masked by a missing file.

## Legacy UI
The old ANOVA-era test demands nonempty D results for all five teaching examples; two now return empty D tables under REML. Only the two previously observed failing fixture IDs may exercise the singular-refusal branch. Require real lme4 singular diagnostics, failed boundary audit, nonnegative variance components, withheld coefficients and intervals, visible warning, and preserved export controls. Non-singular refusals or unexpected refusals in the other three examples still fail. No production estimator, fixture or scientific status is changed by this test contract amendment.

## Execution
Pending actual R and UI CI on this commit; no claim of numerical pass until execution. Preserve all original699 statuses and previous failures. No merge.
