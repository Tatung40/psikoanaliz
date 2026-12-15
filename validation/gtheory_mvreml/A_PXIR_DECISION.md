# A. The 24 limited p×(i:r) cells: no promotion

The cells are the 12 outputs (5 variance components and 7 G/D coefficients) for each of `original_balanced` and `original_missing_cells`: P8/R3/I4-within-R, N96 and N93.

The original VALIDATED requirement, applied to every promoted design in `validation/gtheory_advanced/evidence.json`, is `CONVERGED / NONSINGULAR` with `singular: false` and a positive-definite Hessian. The original protocol (`gtheory_advanced/PROTOCOL.json`, `inference`) suppresses G/Phi/D for any singular fit.

For both original p×(i:r) fixtures, the archived REML maximum is a certified boundary point (`MASTER_GT_BOUNDARY_EVIDENCE.json`): σ²_p:r = 0, variance-coordinate KKT residual per observation 3.6e-7 and 6.1e-8, a positive outward boundary gradient, a positive-definite free Hessian, and covariance-kernel minimum 0.29.

Because the REML estimate on the original data is singular, the original nonsingularity requirement cannot be met on these cells by any correct estimator. Validating a new interior fixture would create a different scope and could not promote original-data cells. Statuses therefore stay LIMITED; nothing was rerun or relaxed.
