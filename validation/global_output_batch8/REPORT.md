# Batch 8 — conditioned Rasch3D reference and bounded cold-2PL continuation

Baseline: 75d33037ecd667cbfb2f158736a245d422c5b039; main CI 2507 passed /39 skipped.
Prospective protocol: 404378bb6679cdbbb7727b43a0bc03053a29ab82.
One numerical run: 47529490943/source61ec0ef14f37117fdaa04a8429bf06d00424b2a4.
Raw artifact15936782324 persisted before parsing; comparison15936662691.
Standard download-artifact recovery47529985606; permanent RAW_Rasch/RAW_2PL and manifest preserve exact bytes.

## Rasch3D — PASS
Actual R mirt1.48 probtrace, numDeriv::hessian, mvtnorm::dmvnorm. Same independent archived center, original masks, all3375 GH15^3 nodes, mean0/unitvariances/three free correlations and item-latent cross blocks.
Previously successful native checkpoint reused; no repeated native Hessian. Exactly one new R attempt with previously validated centered-affine derivative coordinates s=max(abs(v),.1) and exact physical Hessian back-transform.
Max curvature SD gap1.501397822734063e-8; standardized covariance5.608321136358055e-7; probability5.551115123125783e-16. R two-step stability2.04273728851583e-6; Jacobian3.92971211127247e-11; center drift0; score/N1.683864476425307e-7; condition4.95488372737061. All original gates PASS. R process15.036027568s (internal numerical12.567s).
Exactly two conditional complete-data LIMITED cells: item_SE_vector/full_item_covariance, regular stationary N350/J15/C2/pure3D5+5+5/GH15^3/ML/max1000/tol1e-7. No CI/p/sampling-coverage certificate. Original failed unconditioned R evidence remains untouched in Batch7.

## Native cold2PL3D — WITHHELD
One bounded clone-only continuation from the actual saved EM endpoint; no EM fit or R seed. Prespecified3Newton steps/8backtracking/10seconds, unchanged ML/objective/mask/covariance/GH/bounds/gates.
Raw EM logLik -3384.6590957710023; score/N1.6202453220362907e-5. One accepted Newton trial raised logLik to -3384.659095419368. During subsequent verification, the 10-second guard refused (10.047950514s including unwind;4544 objective evaluations). Final stationarity/full-information validation did not complete. This is NOT a demonstrated mathematical defect, PASS or verified refined-center covariance.
The returned candidate FitResult is the unchanged original EM endpoint; transient accepted-iterate coordinates were not persisted before timeout (trial likelihood retained). No new R2PL reference executed, no optimizer retry, no production refiner, checkbox, default, estimator or cold-score gate change. Existing regular stationary API evidence is unchanged. Actual cold uncertainty remains WITHHELD.

## Production acceptance / inventory
Pending actual targeted adapter/export and one genuine Rasch first-click/numerical offline replay, original cold2PL refusal and report-cache regression. Actual generated inventories must be archived before PR.
Historical699 denominator unchanged. Only the two Rasch complete ML cells may advance after successful integration. Existing2PL cells are not duplicated.
Scientific item calibration campaigns0; MonteCarlo0. Local saved-endpoint continuation attempt1 (parameter-update trial, not item-calibration campaign); software acceptance fits counted separately after actual execution.
No private/person-level raw uploads. Historical certificates, failures, inference gates, thresholds, estimator bounds/defaults unchanged.

Initial software run47530351735 failed during pytest collection because both Batch7/8 files shared basename production_contract.py under prepend import mode. Zero software fits/tests ran. The narrow new workflow uses documented --import-mode=importlib; all scientific/output assertions retained. Recovery requestrevision2 runs only the same affected software contracts, no R or continuation.
