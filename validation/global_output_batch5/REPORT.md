# Batch5: root-cause-driven numerical closure
Baseline: 0dac66c8e613d01d59954f30ee4b3a151de905c0; main required CI verified green before production changes (2483 passed/39 skipped, PR-only shard intentionally skipped on push).

## Confirmed and rejected explanations
R mirt1.48 lognormal prior Hessian has the wrong sign on log(v)-mu in both R/utils.R and src/dpars.cpp. Actual installed DerivativePriors versus stats::dlnorm and numDeriv confirmed the defect at21 scalar conditions; normal control passed. Python's correct mathematics is preserved. UPSTREAM_NOTE.md and UPSTREAM_REPRODUCER.R are prepared for later maintainer communication; none sent.
An initial MIRT preflight used fixed_python/fit.json, which is a zero/start object, not the archived fitted R center. Its stationarity failure did not prove a new calibration was needed. CENTER_CACHE_CORRECTION.json and ATTEMPT1.json preserve this failure and its exact cause. The corrected loader restores actual fit/raw_parameters.csv coefficients, covariance, and constraints before derivatives.
The old Richardson BL.LL mismatch, Oakes failures, all prior negative evidence and gates remain unchanged.

## Independent numerical evidence
Prospective protocol c9ff78b1de7f896da631ccb2d34d9fda3859a291; M2PL expansion independently preregistered at4840ac5e143f9585003a9c04af12ea2639b9ad79.
P1 common-a1PL: maximum curvatureSD difference8.43520e-10, standardized full covariance2.40000e-8.
P1 2PL: maximum curvatureSD difference5.20536e-9, standardized full covariance5.52915e-8.
P2 Rasch2D: maximum jointSD difference3.19270e-6, standardized covariance5.90572e-5, including rho nuisance and item/rho crossblocks. Score/person6.60293e-8; probability difference4.996e-16. No latent variance/mean nuisance is omitted: these are explicitly fixed in this identified profile.
P2 M2PL2D expansion passed all original gates: maximum jointSD difference4.16626e-6, standardized covariance7.92740e-5; full31-coordinate slope/intercept/rho information. Native derivative evaluation51.65s versus Rasch5.93s, once per changed fit then cached. No speed superiority is claimed. See EVIDENCE.json for exact gates and raw artifact provenance. R mirt1.48 probtrace, mvtnorm dmvnorm, stats dlnorm and numDeriv full physical-coordinate Hessian are the actual APIs; archived GH nodes/masses/free masks/common constraints are matched. No fitted coefficients drifted. No installed R package was patched.
Raw config, sources, matrices, versions and diagnostics persisted with actions/upload-artifact BEFORE parsing. Successful original raw outputs were reused via standard actions/download-artifact, never recomputed. See evidence artifact IDs. No response rows, person scores or private person-level covariance are newly published.

## Production scope and software acceptance
New binary tables read the existing native full/tied covariance without changing ML/MAP fits, priors, bounds, defaults or uncertainty algorithms. Same-profile availability is LIMITED posterior curvature SD, not frequentist sampling SE/CI.
New native binary2D joint information uses a separate cloned model and includes free correlation. It refuses outside the registered N500/J15/GH15/pure7+8/complete profile or on nonstationarity, active bounds, invalid masks, unstable information or bad conditioning. No pseudo-inverse or hidden refit.
UI tables, dynamic Word/CSV/XLSX/ZIP and faithful analysis replay carry the actual outputs and scope; source/evidence-sensitive caching is preserved. Default scoring, first-click producer chain and no-refit reruns remain unchanged.
PRODUCTION_EVIDENCE.json and generated inventory must be archived from actual successful tests before PR readiness. No forecast counts are scientific evidence.

## Remaining prerequisites, inference and omitted scopes
Linking SEE skipped: no matched two-form joint sampling covariance in the registered linking fixtures. MAP posterior curvature or an unrelated single-form matrix is not a substitute. Actual equateIRT modIRT/direc input/covariance/anchor APIs reviewed; no linking R experiment claimed.
Other MIRT dimensionality, GRM/GPCM/NRM, missing-data covariance and calibration require their own matched joint stationary centers/evidence; no automatic48-cell expansion.
All101 inferential cells remain. Existing Batch3 INFERENCE_PLANNING is reused; minimum dataset counts follow the actual prospective endpoint, dataset-cluster variance, simultaneous gates and precision, never a universal2969 rule. No campaign launched. See PREREQUISITES.json for separate missing-calibration protocol and cost planning.
M255 code3, EFA WLE UNKNOWN, 4PL c/d coverage, failed DIF and MFRM calibrations are not reopened.
OMITTED_SCOPES.json separately documents existing multiple-group, Q3, distractor, one-step and C(alpha) scopes without changing the historical699 denominator or claiming new validation. Platform-exhaustive=false, global avoidable count UNKNOWN.
Scientific item calibrations0; MonteCarlo0. First-click/offline replay software fits are counted separately in actual acceptance evidence.

GLOBAL SCIENTIFIC CLOSURE: NO.

## Actual acceptance and census
Initial run47393773469:11passed/2failed. Specialized2PL Word lacked the new curvature table and the new test incorrectly looked for generic Word instead of the real specialized producer; both actual table integration and faithful download assertion corrected. MIRT test initially supplied default8+7 instead of registered7+8; original failure preserved. Recovery47394762624:2PL passed, registered MIRT still withheld. Cached artifact15870414140/audit47395332697 proved native fixed-zero mean is represented by an absent latent_mean field. The scoped helper now follows existing native-policy semantics for absent/None; explicit nonzero means remain refused. No estimator or threshold changed. Final recovery47395567211:1passed/63.61s, actual MIRT first-click exports and fresh-process numerical replay, no rerun refit. Total13 targeted contracts covered across these source-specific runs; final exact-head PR CI independently required.
Canonical generators ran successfully after actual acceptance. Historical699 counts: validated310→310, limited55→63, numerical123→115, inferential101→101, runtime75→75, undefined13→13, NA22→22. Eight newly eligible cells are LIMITED availability only. Scoped avoidable withholding0 after integration; platform-global UNKNOWN, not an exhaustive census.
Acceptance used6 successful software fits(3firstclick+3offline replay) and3 additional fits in preserved failed tests; required CI software fits are separate. New scientific item calibrations0; MC0. First task clock2026-12-04T17:22:37Z; active and passive durations are not independently metered.
