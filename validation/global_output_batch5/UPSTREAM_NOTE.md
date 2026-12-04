# Version-pinned upstream derivative defect (not sent)
R mirt 1.48 `R/utils.R::DerivativePriors` and `src/dpars.cpp::d_priors` use a minus sign for the lognormal Hessian's `(log(v)-mu)` term. Differentiating stats::dlnorm(v,mu,sigma,log=TRUE) gives:
`g=-(log(v)-mu)/(v*sigma^2)-1/v`;
`h=(log(v)-mu-1)/(v^2*sigma^2)+1/v^2`.
Actual installed R function, independent numDeriv derivatives and the normal-prior control were evaluated on 21 parameter combinations; all prospective derivative gates passed. Maximum discrepancy of the upstream Hessian: 2768.87582486896. See PRIOR_AUDIT in raw artifact15867104461/run47388459786, and EVIDENCE.json. Source: https://github.com/philchalmers/mirt/tree/v1.48 . The compiled source contains the same erroneous formula.
UPSTREAM_REPRODUCER.R is a concise scalar reproducer. No package namespace was patched. Python retains its correct derivative. No ML/MAP estimator, prior, parameter metric or inference gate changed. The former Richardson BL.LL target mismatch and Oakes failed references remain preserved under Batch4; they are not overwritten or recategorized as successful.
No maintainer communication has been sent.
