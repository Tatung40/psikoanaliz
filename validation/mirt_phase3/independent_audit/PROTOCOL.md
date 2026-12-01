# Independent Phase 3 closure audit — prospective technical protocol

Baseline branch: mirt-phase3-free-asymptote, 769310870a577609eb2b2dfcda4ef6f3da9d1da9.
Policy D applies. This protocol is committed before any new numerical execution.

## Scope and known defects
Audit all 16 claimed profiles: eight fixed-asymptote cases, two previously accepted tight-bound 2D between-item free cases, and six new wide-bound free cases.
Keep every historical report, failure, fitted R coefficient table, trace and original acceptance criterion.
The six new report.json files contain Python convergence/iterations/logLik but do not archive Python parameter vectors. SUMMARY.json contains only the last two cases.
Rectangular c=[0,.999],u=[.001,1] does not enforce c<u; the current box optimizer cannot enforce that coupled domain. Do not promote these wide free-4PL profiles. Add a pre-fit refusal for unsupported overlapping boxes without changing default tight-bound fits or their objectives.

## Permitted numerical work
1. ZERO new R calibrations and ZERO Monte Carlo campaigns.
2. Reevaluate all cached R solutions and six cached fixed-parameter preflights: probabilities, information, normalized GH masses, covariance and native/common likelihood.
3. Check existing analytical gradients against bound-aware finite differences at step 1e-4 and 5e-5. Reuse the existing derivative check atol=2e-6/rtol=2e-5; never reinterpret this as an optimization-stationarity criterion.
4. At the four failed saved R solutions, calculate free-coordinate observed Hessians at the same two steps, projected scores, active bounds and numerical sensitivity. No fitting in this diagnostic.
5. Recover only the two successful new 3PL Python caches, because their actual vectors were never saved: free_c_3PL_2D_within and free_c_3PL_3D_between. Exactly ONE original-start Python fit per case, original data/start/bounds/GH15/max2000/ftol1e-13/gtol1e-7, SciPy1.17.1, no R initialization, no alternative starts or retry. Persist every returned fit before comparison, including nonconvergence/failure.
This is necessary missing-cache reconstruction, not a claim that the original unarchived fit has been recovered byte-for-byte, not fresh statistical confirmation, and not a repeat of twelve already archived calibrations.
No other Python calibration is authorized by this audit. If a raw cache is available, load it and do not fit.

## Gates and decisions
Unchanged validation/mirt_stage1/criteria.json (SHA256 5b666c899ee9cc53e3683b99fe6d192816fdcc0731ca0a32b61607f612910d44).
Use its exact mapping and calibrated-output gates for parameters, probabilities, IIF, latent covariance, all-person EAP/posterior SD and common/native logLik. Verify parameter count and AIC/BIC identities separately. Full posterior covariance and TIF are measured only; no borrowed acceptance threshold or certificate. MAP and unsupported SE/CI/p remain withheld.
Both calibration engines must have genuinely converged. Small likelihood differences alone never establish parameter/probability agreement, global optimality, or absence of optimizer limitations.
Historical accepted reports may retain their historical scoped numerical decisions; record whether full raw-fit replay is actually available. Do not silently equate an archived summary with a cached parameter vector.
The four original failed decisions remain failed/withheld unless new independent evidence supports a separately registered correction. Do not refit them or force equivalence in this protocol.

## Reproducibility and integration
Archive full-precision diagnostics, all source/data/criteria hashes, new Python caches, original reported differences and actual comparison outcomes.
Never overwrite original per-profile reports. Preserve original SUMMARY before regenerating a complete six-case derived summary.
Fix stale documentation and scope entries; retain EXPERIMENTAL / NOT CERTIFIED and all unsupported inference gates.
At most one consolidated PR. Phase 2 branch mirt/phase2-3d currently contains prospective protocol de794699a3fa419313fa815959c463c02b72849d only. Do not merge before Phase 2 integration, synchronization, compatibility tests and exact-head mandatory CI. Do not alter Claude's branch.
