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


## MASTER evidence audit (2026-12-06; no external communication)
Pinned R mirt1.48 remains the CRAN stable version checked in this tranche. No old successful reproducer was rerun. Pure ML has no item-prior Hessian term and is not affected by the lognormal-prior defect.

| Finding | Classification and exact scope | Source / retained evidence |
|---|---|---|
| expected.info not forwarded in recursive response-pattern fscores | Confirmed argument-propagation defect in the pinned path, not proof that every information implementation is wrong. Compare actual mirt::testinfo at the same theta and observed items. | mirt1.48 R/fscores.internal.R; global_output_closure/REPORT.md, MATCHED_ORIGINAL_REPORT.json; actual run46998603333 |
| Nominal all-minimum/all-maximum shortcut to infinite ML score | Confirmed invalid shortcut for the two archived NRM patterns: nominal labels need not order ability. Actual probtrace likelihood and independent Brent optimizer have finite interior maxima. Do not generalize the ordinal extreme theorem to NRM labels. | fscores.internal.R; global_output_closure/NRM_EXTREME_MLE.json, run47005751755 |
| Richardson center/state mutation | State-restoration/API hazard and reference-target mismatch are separate. BL.LL in the archived MAP path omits priors/custom masses; this does not invalidate generic Richardson differentiation or pure ML. Preserve old failed comparisons. | global_output_batch4/POSTERIOR_REFERENCE_AMENDMENT.json; mirt1.48 R/08-SE.methods.R and utils.R |
| WLE return.acov and optimizer termination | API diagnostic limitation: a returned inverse weighted-objective Hessian is not by itself optimizer success or expected-Fisher SE. Check actual termination, KKT, bounds and PD independently. | fscores.internal.R; global_output_batch2/WLE_FAILED_REFERENCE.json; MASTER_WLE_EVIDENCE.json |
| EFA rotation/loading behavior | Coordinate/rotation behavior; not automatically a mathematical defect. Source-lock rotated slopes, constraints and uncertainty transform. The archived EFA strict all-row optimizer failures remain failures. | mirt1.48 rotation/summary/fscores sources; MASTER PORT raw run47635491325 |
| Python mirt1.2 multidimensional WLE weighting | Different weighted objective/information reduction must not be silently substituted for determinant weighting. New determinant-WLE evidence uses the explicit full expected information logdet objective and weighted curvature. | global_output_batch2/mirt_wle_kernel.py; MASTER_WLE_EVIDENCE.json; actual matched Native-center run47634231767 + offline comparison47634798958 |
| SIBTEST crossing rounding | Confirmed convention difference, not automatically a production defect: R mirt1.48 signif(ks,1L) before splitting strata versus Python unrounded crossing. M7 crossing5.7126 becomes6; beta gap.00890842 and chi-square gap.79169180. Ordinary SIBTEST agreement preserved. No crossing certificate. | validation/evidence/dif_gap_closure/COMPARISON.json; mirt1.48 SIBTEST.R find_intersection |
| ICC(2,k) interval discrepancy | Preserve the CORRECTED current certificate. Current evidence numerically validates monotone Spearman–Brown transform of ICC(2,1), same Satterthwaite df, matching psych to4.4e-16. irr0.84.1 historical lower-limit mismatch7.4e-4 retained; irrNA documents a corrected df route. Old PR152 audit WITHHELD text is historical, not current status. No new coverage inference. | validation/rater_reliability/evidence.json ci95_resolution; CERTIFICATION_MATRIX.md; old CERTIFICATION_AUDIT.md and comparison.csv retained |
| mfrmr alternative facet interactions | Documented joint facet_interactions and full design covariance are available in mfrmr0.3.2. API availability alone is not a successful fit or matched TAM quadrature. One new bounded pilot uses its own matched GH61; TAM default unchanged. | cran/mfrmr@d4ff3c842297ba7c2647c6c13663f5d097b955b4 man/fit_mfrm.Rd, R/api-fit-engine.R; MASTER_MFRMR_PROTOCOL.json |

Raju is an IRT parameter-area method; its signed/unsigned numerical area match does not certify Z/p without a matched parameter covariance. Missing-response calibration, posterior scoring, sampling uncertainty and interval coverage remain separate layers. Identifiable REML boundary-zero variance is not automatically covariance-component confounding: MASTER_GT_BOUNDARY_EVIDENCE.json checks the intercept-projected covariance kernels and constrained KKT at the original points.

Maintainer notes are prepared internally only. Existing negative evidence, exact reproducers and version-pinned sources are retained. Latest-version behavior beyond the explicitly checked versions is UNKNOWN.


## Completed master follow-up (same tranche, no external communication)
- EFA/M255 determinant-WLE canonical GPCM conditions are proved explicitly in MASTER_CANONICAL_WLE_CONDITIONS.md. An exact probability-moment gradient/Jacobian with independent nleqslv Newton/dbldog now passes three previously failed fixed-point profiles. Original nlm/nested-gradient nleqslv/PORT failures remain archived; this is a genuinely different solver implementation, not a reclassification of their terminations. Weighted curvature covariance is not expected-Fisher or repeated-sampling covariance.
- Existing mfrmr0.2.4 four-facet point was already converged in reference.csv. Full10-coordinate item/facet/step/latent mean/logvariance information and Schur complement now independently agree with mirt probability/numDeriv at its original GH61 point. Conditional block inverse differs from full nuisance-marginal block by0.0001661011; never replace one by the other. TAM uniform61 compatibility still fails stationarity and is not enabled; mfrmr0.3.2 160s timeout remains UNKNOWN/no retry.
- New R reference cache serialized a2001/4001-node grid into an R environment name and exceeded10000bytes. This was our harness serialization/cache issue, not a mirt/mfrmr mathematical defect. Hashing the exact key resumed only unfinished mathematical totals; completed information was reused.
- Current Python Feldt CI used reversed F degrees of freedom. Correct df1=N-1, df2=(N-1)(k-1), independently matched psych2.6.9 alpha.ci at54settings to6.55e-15. See MASTER_FELDT_DERIVATION.md and pinned primary bibliography. The full publisher article was not available; no claim that it was read. This is an application formula fix, not a psych defect or universal coverage certificate.
- Stable expm1 Nagelkerke R² and direct delta-R² avoid cancellation.225scalar IEEE-input Rmpfr1.1.3/256bit references agree to5.55e-16; the old formula differed by.00320544 in the extreme panel. The initial comparison mistakenly used rounded LL display metadata; offline alignment used original inputs with completed R outputs, unchanged gates, no R rerun. Effective N/missing refusal rules and old256R numerical certificates preserved.
- PCM HB/SL actual plink1.5-1 point/covariance comparisons numerically agree, but preregistered independent nlminb success-code gate failed (code1 for both). These new outputs remain WITHHELD. A small gradient is not retroactive permission to ignore the recorded termination gate. This is a solver/strict-protocol failure, not a mathematical impossibility or unsupported poly API workaround.


## Confirmed TAM4.3-25 legacy R helper defect (2026-12-07)
Pinned CRAN source commit: ca84c6e6f8c0f4313811a40e59dbe43e6db9eac6;
R/msq.itemfit.R.R blob c910adb8cce8d06d10c695c8318271800eee3ae0.
The grouped Infit_t loop reuses kurt.ii from the last item of the preceding
Outfit loop. Each item's posterior-integrated fourth central moment must instead
be used in that item's variance contribution. In symbols, q =
sum_i sum_n sum_t posterior_nt*(kurtosis_nit-variance_nit^2) /
(sum_i sum_n sum_t posterior_nt*variance_nit)^2.
Using the final item's kurtosis in all summands violates item-order invariance.

One prospectively registered deterministic fixture (two four-category items,
two posterior nodes, three mathematical response patterns, no participant data)
confirmed: forward Infit_t=0.3689602483497637; reversed=0.4267245905275382;
independent formula=0.3826515320620859; order gap=0.057764342177774486.
Point Infit and Outfit are invariant. Actual source bytes were verified against
the Git blob before execution. Run47786989809/job146519539997;
R CPU0.516958 seconds, zero fits/Monte Carlo.
Reproducer: global_output_closure/third_tam_helper_repro.R; pinned unchanged
source: global_output_closure/upstream/TAM_msq_itemfit_R_pinned.R (TAM GPL>=2).
Protocol: global_output_closure/MASTER_THIRD_TAM_PROTOCOL.json.

Scope: the legacy R helper only. Public msq.itemfit calls tam_rcpp_msq_itemfit;
its compiled implementation has NOT been shown affected. tam.fit has a separate
posterior-simulation estimand. This finding creates no ZSTD/p-value certificate
and does not establish a current production defect. No maintainer contacted.


## TAM4.3-25 fixed-evaluation API and finite-grid likelihood
Source pin ca84c6e6f8c0f4313811a40e59dbe43e6db9eac6. Actual fixed-only probes47796809482,47798456939,47799761876 used no optimizer/calibration.
- `est.variance=FALSE` standardizes the latent variance to1: documented API behavior, not a mathematical defect.
- R/tam_mml_mstep_regression.R (blob5c89278e584fe594a6a21e463840ee0d28412a72) adds eps1e-10 after setting fixed variance. Observed fixed-entry drift1.00000008274037e-10; the documented userfct.variance callback imposes the intended exact fixed value. This is a narrowly reproduced fixed-constraint perturbation, not evidence that every free-variance fit fails.
- R/tam_mml_inits_beta.R (bloba322d089a8b894cbc47d55ced7ac6ac8707553c5) initializes beta to0 unless beta.inits is supplied; beta.fixed alone does not initialize the first E-step. A one-E-step fixed likelihood must specify both. API initialization limitation; no forced convergence claim.
- R/tam_stud_prior.R uses unnormalized dnorm values and likelihood includes thetawidth. Its finite-grid ML objective differs from a prior renormalized over the truncated grid when latent mean/variance vary. A normalized-grid or GH estimator is a different numerical objective, not an interchangeable TAM certificate.
Correctly initialized all-fixed public TAM::tam.mml: parameter drift0, probability gap4.9960036108132e-16. No failed TAM3000-iteration attempt was rerun. Evidence MASTER_THIRD_TAM_FIXED_EVIDENCE.json and third_tam_fixed_probe.R; maintainer not contacted.
