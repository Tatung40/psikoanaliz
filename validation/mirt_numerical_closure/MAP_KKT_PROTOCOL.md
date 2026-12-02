# Prospective M255 fixed-parameter MAP KKT correction
Baseline main275dc3bdd168eb9cc6738283deba05c4ab8b3502; Policy D.
Commit this protocol and production correction before the R/Python execution.

## Exact problem / restricted scope
MICRO_EVIDENCE M255 fixed R GPCM parameters, same32 rows(25 distinct).
Native Python maximum projected gradient2.4125578e-5 at rows3/28,
five distinct failing patterns. R row22 convergence52. Same N(0,S), theta
box[-6,6]^2 and exact log-space GPCM posterior. Original raw results retained.
No private1365-person calibration closure, new item fits, Monte Carlo or
inferential coverage claims. Five earlier successful records remain unchanged.

## Production correction
Native public fscores runs exactly once. Existing log-space model uses native
per-pattern MAPScorer numerical-gradient SciPy L-BFGS-B fallback. Record the
ACTUAL optimizer return via passive validation profiling (no monkeypatch).
Only native modes with projected-gradient>existing1e-5 are refined with
the verified full joint analytic GPCM theta gradient/Hessian, maximum3
Newton steps and12 bounded backtracks/step. Normal prior covariance/mean,
observed-response mask, latent box and scalar objective are unchanged.
No pseudoinverse or rescaling. Require PD theta curvature, non-increasing
objective up to32*machine-epsilon arithmetic allowance, and projected
gradient<=1e-5. Internal1e-8 refinement target is stricter, not a gate change.
Failure gives unavailable MAP values with raw diagnostics retained.
No item parameter uncertainty or new prior is introduced. Conditional MAP
curvature SD is updated at a changed accepted mode; never a frequentist SE.
Fully missing persons remain prior-only and suppressed in production exports.
No change to other model families, EAP, information, posterior covariance,
calibration or native stored logLik/AIC/BIC.

## Independent R reference (one batch, no retries)
Reuse actual cached R1.48 item parameters. Construct fixed R object using
existing reference.R prefix ending before any person scoring. All estimates
fixed; no M-step. Confirm actual item coefficients and N(0,S).
Reproduce ONLY original R failure row22 once with its original zero start and
finite-difference L-BFGS-B settings; preserve actual full message/code.
For all same32 rows, one unique-pattern analytic-gradient optim route:
stats::optim(method='L-BFGS-B',gr=exact GPCM theta score), same box,
same original factr1000,pgtol1e-8,maxit500; start from each saved R MAP mode.
This is a theta numerical refinement, not item calibration or estimand change.
Retain all raw/refined theta, flags, objectives and derivatives.
No alternative optimizer campaigns or retrospective adjustments.

## Original gates and production verification
Both refined outputs: projected gradient<=1e-5; all R refined codes0.
Coordinate max gap<=0.001 (unchanged MICRO_PROTOCOL/calibration_EAP target).
Objective same independently within1e-8 engineering arithmetic bound.
Two-step numerical theta gradient/Hessian audit unchanged1e-5/1e-4.
Confirm actual core.irt_multidim.report MAP table equals refined helper result.
Cache/ID/order/export contract; partially missing observed-response objective,
fully missing suppression, native box, nonzero latent mean and correlated
prior, forced-refinement refusal. Never claim a native Python optimizer flag
the public result does not export; validation-only profile records raw flags.
If either refined engine fails, retain M255 MAP WITHHELD. Preserve original
MICRO_EVIDENCE and all historical statuses. One bounded execution only.

## Pre-execution runtime correction
The first focused production check failed on NaN-to-integer conversion before
any independent MAP reference batch ran. Native category validation can retain
NaN; normalize ONLY NaN to the documented negative missing sentinel in the
new theta-refinement adapter. Infinity remains invalid. No observed response,
likelihood, prior, optimization gate, seed, row or parameter was changed.
Original precheck failure remains in run46852733456. This correction is
committed before the first actual R/Python comparison, not a scientific retry.

A second precheck (run46853388509) found only a test fixture mutating a pandas3
read-only to_numpy view. Request an explicit copy in that fixture; production
code is unchanged. Four focused tests passed, reference batch was skipped.
This fixture correction also precedes all independent comparison results.
