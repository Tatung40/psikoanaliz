# Feldt F ordering: independent mathematical adjudication
Actual reference: psych2.6.9::alpha.ci, source f0e9e6f5beeaf5206c2b846f45a94edabb294d76 R/alpha.R; actual54scalar checks run47639658018. Endpoint gap6.55e-15. Historical swapped-df formula differs by.17723507508; point alpha/omega calculations are unaffected.

For N independent complete k-variate normal parallel-item vectors with covariance Sigma=sigma_e² I+sigma_t²11', rotate to normalized total direction and k-1 orthogonal contrasts. Let T be sample variance along total direction and R the average contrast sample variance. Then (N-1)T/lambda_total and (N-1)(k-1)R/lambda_error are independent chi-squares. Since 1-alpha_hat=R/T and 1-alpha=lambda_error/lambda_total,
(1-alpha)/(1-alpha_hat) ~ F(N-1,(N-1)(k-1)).
Inverting its equal-tail quantiles gives:
lower=1-(1-alpha_hat)F_upper(df1,df2);
upper=1-(1-alpha_hat)F_lower(df1,df2).
Swapping df1 and df2 is a different interval and is not this inversion. This derivation matches the primary Feldt model/formula cited by psych (Feldt/Woodruff/Salih, Statistical inference for coefficient alpha, 1987); source and actual independent R agree.

Existing intersection with[0,1], positive sample-alpha requirement, minimumN and failure behavior are preserved. Suppressing cases with nonpositive sample alpha is not an unconditional all-dataset coverage certificate. Non-normal/congeneric/selected-missing data need separate evidence. SEM times a normal quantile is a margin, not an independently established person-CI coverage claim.
