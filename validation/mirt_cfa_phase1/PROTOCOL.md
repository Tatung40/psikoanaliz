# Prospective MIRT–R CFA Phase 1 protocol

Policy D; baseline c1b2ebced1974b9f3bebb5db779551ade84f2a09. Register before generating any result. Numerical reproducibility only; no item SE/CI, coverage or inferential certificate.

## Fixed design

N=500 complete persons. Binary J15, two categories, seed20261201011; ordinal J15/C5, seed20261201012; nominal J10/C4, seed20261201013. Between-item Q2: first floor(J/2) items load on F1, remaining on F2; at least five pure items/axis. Latent theta N(0,S), diag(S)=1, rho=.2. IDs and code/label maps saved. Generate exactly once per data family with native mirt.simdata; reuse binary for Rasch/2PL, ordinal for GRM/PCM/GPCM. Missing #237 data/calibration never used. Refuse any absent category or missing value; never replace seeds or responses after results.

Binary DGP: unit slopes, intercepts linspace(-.8,.8,J). Ordinal DGP: native PCM/GPCM with unit slopes, steps [-1.2,-.4,.4,1.2]+.3*sin(item index). Nominal DGP: native nominal_start slopes times 1+.15*sin(item index), reference category0, reference intercept0, other intercepts .2*cos(item index*category). Nominal codes are labels, not ordered achievement.

## Matched estimator

Production core.irt_multidim.fit, Python mirt1.2.0, independent R mirt1.48. All profiles: positive pure CFA loadings, mean0/unit marginal variances, one estimated latent correlation, ML/no priors, D=1, common GH15x15 nodes/masses; starts are the existing production defaults. Rasch means the actual production restricted a=1/unit-variance profile (R 2PL with fixed unit slopes), not a free-variance R Rasch estimand. PCM also fixes unit slopes. Bounds follow production physical parameters; R preserves coupled ordinal physical step/threshold bounds and GRM ordering gap1e-6. NRM reference category0; same signed category slopes/intercepts and canonical first-pure-item category1 factor signs.

Existing validated controls: max_iter1000/tol1e-7; NRM existing C1 max_iter3000/tol1e-9, item optimizer production ftol1e-10/maxiter200. R EM no acceleration; verified SLSQP constraints / nominal BOBYQA, existing xtol_rel1e-8/maxeval1000. No cross-engine starting values, new priors, changes to estimands or automatic retries. Save every original fit, diagnostics and failure. At most one initial calibration/model/engine. Any continuation requires a documented new hypothesis/amendment and cached independent starts; never repeat unchanged failures.

## Outputs and gates

Unchanged validation/mirt_stage1/criteria.json: fixed P1e-10, information1e-8, prior masses1e-12; calibrated parameters/covariance/EAP/posteriorSD/IIF .001, P .0001, common logLik .001, native/common LL1e-6. Both converged, constraints feasible, identical parameter counts; count exact and ML AIC/BIC identities checked. Between-item difficulties/thresholds transformed explicitly; NRM has no scalar difficulty/ordered thresholds. Boundary flags retained; no global-optimum or uncertainty claim.

Fixed preflight compares common parameters, probabilities, IIF/TIF, GH likelihood/prior and all500 EAP/MAP/SD/posterior covariance before any calibrations. End-to-end comparisons use both independent fitted solutions; also cross-score Python at saved R parameters to distinguish scoring versus calibration differences without refitting.

All500 person IDs/order mandatory. EAP/SD use production mirt.fscores; full covariance uses public ability_posterior. R uses actual mirt probabilities on the matched transformed GH grid. MAP uses production fscores and independent bounded R optim of the same likelihood + N(0,S), theta box[-6,6]. No established cross-engine MAP, posterior-covariance or TIF acceptance threshold exists: report differences as MEASURED/NOT CERTIFIED. They cannot gain certification from EAP/IIF gates. AIC/BIC differences are reported with exact parameter counts and their algebraic ML relation to LL. Registered-output PASS is not certification of these unthresholded outputs.

## Execution

No Monte Carlo, EFA, bifactor, M3PL/M4PL, UI/DIF changes. One R process: six no-fit preflights, wait for cross-engine preflight approval, six independent calibrations. Python one fit worker alongside R, one BLAS thread/process, cached common grids and response patterns; at most two active engines. Complete all model attempts independently; any failure never silently skipped. R/Python versions, source/data/protocol hashes, settings and logs archived. Execution-blocking corrections must preserve completed caches and evidence. Archive commits do not retrigger calibration.

Scientific statuses: PASS registered numerical targets only; FAIL numerical/convergence failure; NOT COMPARABLE unmatched estimand/constraint; NOT EXECUTED unavailable runtime. No universal numerical or inferential certification. Stop active work at60min; CI waiting reported separately. Preserve concurrent DIF branch.
