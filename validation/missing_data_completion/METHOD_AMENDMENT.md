# Authorized method amendment — before independent reference execution
Authorized user clarification (2026-11-29): Little MCAR and deterministic regression imputation are in scope; bounded normal EM may be attempted. MICE, PMM, missForest, multilevel imputation and Rubin pooling are OUT OF SCOPE. No separate historical missing-data preregistration exists. Existing project certificates/tolerances remain unchanged.

## Established methods and estimands
- Gaussian EM: multivariate-normal observed-data ML for means/covariance; conditional-mean single imputation, not multiple imputation or SE pooling. Explicit continuous-variable declarations and normal-model assumption. Diagonal positive observed-variance initialization; no covariance ridge/pseudoinverse. All-missing rows contribute no likelihood and remain unfilled/countable. Missing-column/unidentified pair covariance, non-PD or nonconvergence refuses output.
- Little (1988) MCAR: same normal ML mean/covariance, T=sum_pattern n_pattern*(mean_observed-mu_observed)' inverse(Sigma_observed)*(difference); df=sum nonempty-pattern observed dimensions - p. Require a converged admissible model and df>0; p is explicitly asymptotic under declared normality, not numerical-reference certification of size. Rejection does not identify MAR/MNAR; nonrejection does not establish MCAR. Discrete/nominal/ordinal declared inputs are unsupported.
- Deterministic regression: public statsmodels OLS QR on explicit original predictors, continuous targets only, no iterative/chained fill, no residual draws. Train on original target/predictor complete cases, retain/report excluded training rows and all output rows; missing-target predictors must be observed. Center/scale predictors for fitting, transform coefficients back. Full design rank, residual df>0 and standardized condition number <=1e8. No p/SE/CI or pooled uncertainty. Never round/clip predictions into categories.

## Prospective numerical gates
Counts, masks, original observed values, categories, IDs and retained-row identities: exact agreement.
Existing deterministic simple/KNN reference fixtures: exact representable outputs; do not retrospectively adjust gates for tied-donor ambiguity.
Well-conditioned regression fixture, raw coefficients and imputed predictions: atol1e-10 + rtol1e-10; justified double-precision QR/linear-transform rounding on small standardized designs, not stochastic accuracy.
Gaussian EM vs independently optimized native-R observed-normal ML: mean/covariance atol1e-5 + rtol1e-6; total observed logLik absolute difference <=1e-6. Little T absolute difference <=1e-5; p absolute difference <=1e-7; df exact. These account for different numerical maximizers stopping on the same objective, not inferential validity.
EM default tolerance1e-10/max1000; R direct observed-likelihood Cholesky optimization uses prospectively fixed high-precision controls/max2000, no EM-to-EM reference substitution. Record convergence, admissibility, iterations and objective. No automatic alternative starts/retries to force PASS; mismatches remain failures for diagnosis.
Hand-written deterministic fixtures (including normal likelihood algebra fixtures) are not Monte Carlo and do not provide coverage/Type-I/power evidence. No inferential certification inferred from CI or R numerical agreement.

## References and production boundary
Little(1988), JASA83(404),1198–1202, doi:10.1080/01621459.1988.10478722.
Dempster,Laird & Rubin(1977), JRSSB39(1),1–38; Enders(2010), Applied Missing Data Analysis.
No shared UI/manual changes before Claude cleanup. New APIs remain standalone Phase A engines until Phase B. All failed evidence retained.

## Independent R derivative audit (registered before execution)
The direct observed-normal likelihood's analytic R gradient is checked against central differences at h=1e-5 and h=5e-6 at the common start, maximum absolute discrepancy <=1e-5 for each step. This is a floating-point derivative identity gate, not a Type-I/power criterion. R BFGS reltol1e-14/max2000. Deterministic Gaussian-quantile-grid fixture N96/p3, one all-blank row explicitly excluded (N_used95); no random sampling or claim of a truly Gaussian DGP. Regression fixture N12, two explicit predictors(continuous/binary), two continuous targets, original-data fits only. Fixture definitions are versioned before the independent comparison.

Normalized-correlation covariance conditioning gate: maximum condition number1e8 for EM and Little covariance blocks, invariant to measurement units. No ridge/eigenvalue replacement. A reused Little fit must also match the successful output digest(mean/covariance/logLik/settings), preventing accidental stale/tampered estimates from retaining a valid input signature. These are prospective numerical safety gates, not relaxed scientific criteria.

## Additional numerical safeguards before reference execution
Little inference recomputes the dimensionless observed-normal mean/covariance score scaled by SD/SD-products and divided by N_used: maximum <=1e-7; coarse stopping cannot certify MLE. Complex values are refused, never cast to real. Conditional-mean imputed-cell parity against R: atol1e-5+rtol1e-6, while masks/observed cells/IDs/blank rows are exact. Actual raw R input bytes are archived and hash-verified rather than regenerated CSV serialization.
