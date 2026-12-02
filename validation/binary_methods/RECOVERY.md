# Prospective technical recoveries (no statistical gate change)

1. The original fixed-parameter R batch completed at 57a7ea3 (run46873837081).
Python reconstruction failed because the native fixed-a 1PL setter rejects
any discrimination argument. The cached-only corrected run46875239841 reused
every R result, with no R execution or item calibration. Its 11 backend tests passed.

2. Source and the cached CSVs demonstrate that R fscores expected.info=TRUE
uses full-form test information even for partially observed patterns.
Complete-data ML/WLE uncertainty already agrees; partial-pattern uncertainty does not.
Recover only these partial-pattern ML/WLE rows using the same fixed R item coefficients
restricted to the actually observed items, through public mirt/fscores calls.
Preserve the original full-form results. No imputation, item calibration or gate change.

3. The original additional item-MAP attempt failed before any R calibration:
requireNamespace("nloptr",quietly=TRUE) is not TRUE (run46874707082).
Three Python fits finished and their coefficients are retained, but the harness
did not checkpoint their convergence flags before this external failure.
Install the indispensable documented R optimizer dependency, rerun the three
Python cases once to checkpoint native convergence/objective metadata, and execute
the three R cases once. Preserve original Python coefficient files and report their
differences. Total at most six Python plus three R item calibrations for these
additional profiles; no calibration belongs to person-scoring validation.
No prior, model, seed, constraint, quadrature or acceptance gate is changed.
Stop on another unsupported constraint/parameterization rather than improvise.

The UI/report integration remains blocked on Claude's concurrent cleanup.
