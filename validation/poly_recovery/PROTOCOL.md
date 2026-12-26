# Polytomous validation • prospective amendment to numerical scope

Parent #320, which includes #319. See manifest.json for original IDs, locks,
full item points and sources. Preserve historical claims, failures, exclusions
and both PCM scopes. No edits to the locked inference, linking, RSM or
calibration kernels. Add response-aware postprocessing beside them. P4-C1
interval rules remain unmodified. No borrowing coverage or MAP claims.

## Numerical gate and references

One cold application fit per parity case. Python mirt 1.2.0, ML N(0,1),
GH61, tol 1e-8, 1000 iterations (allow 5000 as in Batch3), original box,
unmodified masked GPCM continuation only in its registered profile.
Complete and partial require matching dimensions, integer categories with
all levels observed per item, no imputation, model, identity/free masks,
latent scale, convergence and actual LL within 1e-6. Interior margins
1e-4 for [.1,5] slopes, ±6 steps/intercepts and ±5 nominal slopes,
strictly ordered GRM gaps >1e-4. Physical score/person ≤1e-5, full Louis
information PD, condition ≤1e8, no regularization. Check score derivatives
at two steps 1e-4 and 5e-5 times max(1,abs(v)); normalized stability and
Richardson identity ≤.001. Require full Oakes agreement where returned,
including diagonal SE squared identity rtol 1e-8 atol 1e-12. Explicitly
check fitted category curves and observed LL, including missing masks.
Refuse missing full information. New SE only as limited numerical evidence
for passing model/mask routes with independent parity and local gates.
No automatic fit change or CI. Support extension by diagnostics, not by N.
Preserve original partial limitations where a separate solver is required.

Independent R 4.6.1 mirt 1.48 fixed evaluation, custom identical nodes,
physical Jacobian ≤1e-8, center ≤1e-12, probabilities ≤1e-10,
LL ≤1e-6. Independent base R bounded ML from neutral starts with analytic
score and numerical Jacobian, no truth starts. Require successful termination,
same constraints, interior, gradients, PD and conditioning. Parameter and
objective gaps ≤.001, |SE error|≤1e-5+.001|reference| and full covariance
error divided by outer reference SE ≤.001. Compare same-point information
separately from independent estimates. Check GPCM EAP/SD with mirt traces
GH241, native 121/241/481 audit and original theta .001 and SE gates.
Blank rows unscored. Link wrapper may take one feasible nonincreasing
SL Newton step after original solve. Repeat all original gradient, Hessian,
Richardson and covariance gates at the new center. Verify both archived
GRM/GPCM comparisons. NRM complete expected-information statistic only,
all 4^8 patterns and full nuisance projection, no size/power or inference.

## Prospective profiles and budget

PCG64 SeedSequence([20261225,320,2941,index,stage,rep,form]), zero-based
rep, form 0 except independent Y 1. Stage 0 parity, stage 1 twenty
production spot checks, stage 2 separate confirmation. Initial application
path timed end to end with persistent imports, include generation, calibration,
uncertainty, gates and decisions. Independent normal people then row/item
uniforms, exact probabilities. Fixed missing mask default_rng(2026120502)
random(shape)<.05, as univariate_prepare.py. No response rows published.

* Index 0 GRM complete N500 J10 C4 using polytomous_mc_study.truth.
  Also run separate default refusal control on the same data.
* 1/2 GRM, 3/4 GPCM, 5/6 NRM complete/partial J8 C4 N500. Use
  r_polytomous.json R item parameters in manifest, orient NRM by
  first last slope. 7/8 PCM numerical controls only. Additional
  GPCM observed EAP check on p5_browser ordinal with original mask.
* 9 GRM links, two N500 J8 independent forms, X as in index 1,
  reuse its calibration, Y shift +.35 in theta per MASTER_POLY_LINK,
  true A=1, B=−.35. HB and SL full delta ellipses ≤5.991465.
  Use frozen second-link protocol independent R/gate requirements.
* 10/11 RSM ML complete nonextreme/partial observed at archived
  delta, tau, sigma, N300. Blocked before generation by RSM_SCOPE_DECISION
  unless separately frozen population, grid, masks and conditional gates
  exist. Diagnostic patterns cannot define this coverage design.

Single thread, 3900 CPU-s total scientific budget including parity, no
retries or substitution. Fixed R=5000 per admitted profile. Require all
numerical checks including independent R before spot checks, replay and
separate confirmation-start commit. Admission requires 1.5 × measured
end-to-end CPU × 5000 +120 within remaining budget before spots and
again using mean spot cost. Prioritize affordable profiles by outputs/CPU,
tie by index. Refusals count as uncovered. Each prespecified parameter
block (Wald ±1.96 SE) or ellipse uses one cluster per attempted dataset.
Require refusal ≤.01, MCSE ≤.004, point error ≤.02 and coverage
±2.690 cluster MCSE within [.925,.975]. Keep itemwise diagnostics.
Hard stop if budget exhausted, no interim promotion, no failed reference
substitution. No qualifying record without full confirmation.
