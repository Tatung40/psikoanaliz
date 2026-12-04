# Upstream library issues — evidence register
PolicyD applies. No maintainer has been contacted. This register does not create scientific certificates.

## Confirmed software defect: R mirt1.48 lognormal prior Hessian
Pinned sources: R/utils.R::DerivativePriors and src/dpars.cpp::d_priors in https://github.com/philchalmers/mirt/tree/v1.48 .
For v>0,sigma>0 and ell=stats::dlnorm(v,mu,sigma,log=TRUE):
g=-(log(v)-mu)/(v*sigma^2)-1/v;
h=(log(v)-mu-1)/(v^2*sigma^2)+1/v^2.
The implementation has the opposite sign on the log(v)-mu Hessian term. Correct-minus-implemented equals2*(log(v)-mu)/(v^2*sigma^2); at log(v)=mu the defect is invisible.
Existing installed-R function versus stats::dlnorm/numDeriv checks at21settings, plus normal control, confirmed this. Maximum erroneous Hessian difference2768.87582486896.
Evidence: global_output_batch5/EVIDENCE.json, run47388459786/raw15867104461. Version-pinned mathematical reproducer: global_output_batch5/UPSTREAM_REPRODUCER.R; note: global_output_batch5/UPSTREAM_NOTE.md.
The correct Python derivative and production estimators remain unchanged. No installed R namespace was patched; this is not a CI-coverage claim.

## API limitations and representations — not upstream mathematical defects
Python mirt1.2.0 mirt.estimation.standard_errors.estimate_covariance treats latent-density parameters as fixed in its existing API audit. A conditional item block is not full joint covariance when latent nuisances are free. See global_output_batch2/REPORT.md, item_se_api.py and run47109889460 (zero fits).
Native FitResult may omit/return None for fixed-zero latent mean. PR258 corrected a strict application attribute check, not an upstream statistical defect. Explicit nonzero means remain outside these scopes. See global_output_batch5/COLD_MEAN_SCHEMA_AUDIT.json and cached-only run47395332697.

## Estimator/reference differences — not automatically software defects
Archived Phase1 R constrained nloptr and Python native EM use different optimization paths. Equal probabilities or convergence alone do not establish equal full covariance.
The prior Batch4 Richardson BL.LL target mismatch is preserved in global_output_batch4/POSTERIOR_REFERENCE_AMENDMENT.json and REPORT.md. It does not mean Richardson differentiation generally fails.
Batch6 uses actual Rmirt1.48 probtrace, numDeriv::hessian, mvtnorm::dmvnorm at the original fit/raw_parameters.csv centers with GH15². No Oakes/vcov reference or new calibration.

## Methodological limitations
Inverse observed-information/posterior-Hessian numerical agreement is not repeated-sampling SE or interval coverage. Active constraints, weak identification, omitted nuisances and singular information require scope restriction.
Batch6 retains all original gates and adds no CI/p-value/sampling-coverage certificate. Missing evidence is not mathematical impossibility; no excluded failed campaign is reopened.
