# Unbalanced crossed multivariate restricted likelihood

Candidate h699:25bc2f18d4bcd90ac4d1. The only fixed effects are dimension means. Independent person and facet random vectors have covariance U and F and the event residual has covariance E. Every observed coordinate has the same definition as in the archived two-dimensional example. Inputs are two deterministic views of examples/multivariate.csv using the existing examples/reml_1.csv observed person/item pairs. One applies that mask to both dimensions, the other to B only. These are new diagnostic combinations. Neither source file changes.

## Sparse evaluation and gradient

Let H_h be the person, facet and interaction contrast projectors on n×j events. Their ranks are n−1, j−1 and (n−1)(j−1). Put A=(E+jU,E+nF,E), B_h=A_h⁻¹. The full residual precision is P=Σ H_h⊗B_h. The observed likelihood integrates only the missing scalar coordinates selected by columns of S. With zero placeholders y, K=SᵀPS and b=SᵀPy, add log det K−bᵀK⁻¹b to the full negative twice log likelihood, dropping one log(2π) per missing scalar. This preserves the fixed-effect determinant. Centering by a dimension constant leaves the likelihood unchanged.

Given observations under the restricted likelihood, missing entries have mean −K⁻¹b and covariance K⁻¹. Let Y* contain the corresponding completion of the mean. For each stratum the expected scatter M_h equals Y*ᵀH_hY* plus the contraction of K⁻¹ with H_h on missing entries. The code evaluates the correction using only restricted projector entries, cached cross-products and rows of projected data. With q omissions, the additional dense solve is q×q. This approach suits sparse omissions and can become costly for large q.

Differentiating under the integral gives the matrix derivative of negative log likelihood G_h=(rank(H_h) B_h−B_h M_h B_h)/2. Gradients for U,F,E are jG₁,nG₂,ΣG_h. A free off-diagonal symmetric coordinate gets twice the corresponding matrix entry. Python uses conditional expected scatters for an interior EM update. R independently constructs the observed error contrasts by QR and uses safeguarded Fisher scoring followed by Newton with the exact observed Hessian. No Python estimates enter R.

## Scope and boundary rules

A rank-deficient U or F is valid when all stratum matrices and K remain positive definite. Tests evaluate a rank-one U and zero F together. A singular E is outside the full-grid inversion method. Neither projecting an inadmissible moment update nor adding jitter preserves this estimator. For negative log likelihood a boundary optimum requires PSD matrix gradients and zero gradient-component products, together with identification and appropriate curvature. Evaluation at a boundary alone cannot establish a constrained optimum. The candidate refuses infeasible interior updates. No claim of general optimization on the boundary or global uniqueness.

Production core.generalizability_advanced.multivariate implements complete balanced matrix moments. Its elapsed time measures refusal only. Candidate timing includes array construction and fitting after frame selection. R process timing includes startup, file reads, fit and boundary checks. No matched production speedup can be inferred.

## Other unresolved cells

The covariance components supply inputs for a specified linear Gaussian prediction problem. Given known means and covariance parameters, target T and observed vector Z, the relative risk reduction is Cov(T,Z) Var(Z)⁻¹ Cov(Z,T)/Var(T). A target, prediction rule and treatment of estimated means/components are still required for general PRMSE. VAR also requires its own component definition and design. Neither broad output inherits the crossed REML result. The historical 699 inventory is unchanged.

## Boundary domain on these views

Both masks retain every coordinate of persons 2 and 3 on items 0 and 1. The rectangular contrast y20−y21−y30+y31 eliminates both random effects and the intercept. For a nonzero null vector v of E, the scalar projection of that contrast onto v would have zero variance, so the observed error-contrast covariance would be singular. Thus every valid nonsingular observed likelihood on these two designs requires positive definite E. This argument applies whenever a complete rectangle remains. For sparser designs lacking a fully observed cycle, a rank-deficient E may require an observed-space formulation outside this reduction.

## Historical failure

Run 49131114156 failed before multivariate comparison. The first independent R implementation used a row identity for residual incidence on long-format measurements. That annihilated the off-diagonal residual derivative. The corrected implementation matches both person and item across dimensions and requires rank nine for the contrast derivatives. The Python kernel and acceptance thresholds were unchanged.

Run 49131280031 cleared the rank check but an unconstrained Newton iterate failed Cholesky. The R solver now checks component feasibility before accepting a step, using Fisher scoring away from the root. The final observed Hessian must still be positive definite, the maximum absolute R score below 1e−9 and the Python score below 1e−8. Both historical failures remain recorded.

The diagnostic requires the analytic objective and matrix gradients to agree at rtol=atol=1e−10 and the independently solved covariance matrices at rtol=atol=1e−8. These are numerical comparisons only. No pre-existing general multivariate REML certificate is asserted. The fit uses two-dimensional initial values and requires a feasible interior update throughout. The likelihood calculation itself accepts general dimension counts on a crossed grid.

## Executed evidence

Run 49131402755, job 151135091043, source f1b1d0ab6e987d14ec607e074c89d1ecafa1001e. See unbalanced_results.json for aggregate output and artifact digest. Python and R 4.3.3 independently fitted both unbalanced views. Maximum absolute differences over all three covariance components were 8.74e−12 (six missing scores) and 1.43e−11 (three missing scores). The largest absolute objective and matrix-gradient discrepancies across both fitted points and both boundary evaluations were 1.72e−12 and 4.99e−11. The negative-component rejection also passed. Both fitted points were interior, with positive definite R observed Hessians. No boundary optimum was validated.

One timed invocation per view. Python took 2.79 and 4.69 ms. The actual production module refused after 3.92 and 1.99 ms. The R processes took 187 and 231 ms including setup and extra checks. Successful-run Python plus child CPU measured inside the driver totaled 0.441 s excluding imports, provisioning and previous failed jobs. No application speedup or original cell promotion is claimed.

Run from the repository root with PYTHONPATH=. python3 validation/recovery42_reml/unbalanced.py in the environment specified by .github/workflows/audit-unbalanced-reml.yml. The driver calls dense.R independently. Covariances are ordered U,F,E. Each objective_gradient_gaps array lists the fit then the boundary, each as absolute objective gap and maximum absolute gradient gap.
