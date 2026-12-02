# RSM SE — successful bounded numerical recovery (Policy D)
Baseline497ae85c7dba8dcccde8a484d1c5fac51a09773b (MAP PR246 merged).
One original irt_027 fixture, N300/J8/C4, cached native ML coefficients.
No item calibration, Monte Carlo, production/UI change or threshold change.

## Exact cause and supported fixed-estimate evaluation
The original attempt46866222494 failed its strict1e-12 parameter-preservation
check; EXECUTION_FAILURE.json and R_FAILURE.log.txt remain unchanged.
Source inspection: R mirt1.48 SE.Numerical calls numerical_deriv on original
longpars[est]; BL.LL invokes reloadPars, whose C++ implementation mutates S4
parameter slots. Richardson ends at its last variance-coordinate perturbation.
EMstep.group breaks on TOL=NaN BEFORE Mstep, so this is not a refit.

The prospective recovery predicted only COV_11 changing by
-2*(1e-5*1000/2^3)=-.0025. Actual post-SE drift was-.00250000000000006,
all other coordinates unchanged. The information object's original internal
free parameter vector matched supplied estimates EXACTLY (maxdifference0).
A fresh public TOL=NaN,SE=FALSE scoring object also preserved all supplied
parameters EXACTLY (maxdifference0). Thus observed covariance is evaluated at
its verified original center; the perturbed SE-object parameters are never
used for probability/person calculations. No preservation gate was removed
or relaxed. Full before/after tables and native covariance labels retained.

R itemtype rsm actually loads gpcmIRT; steps=b_s-c_i, slope1,
mean0 and sigma free. Full joint observed covariance (Richardson) is mapped
to delta_i=mean(b)-c_i,tau=b-mean(b),sigma=sqrt(COV_11).
Native coordinates are(delta,free tau,log sigma); derived last tau and sigma
use the full inverse information and delta method, including nuisance effects.
The fixed point is near stationary (normalized score1.65725e-10).
Native information minimum eigenvalue31.7395. Two-step R Jacobian
difference1.88236e-11.

## Actual independent numerical results
[Run46868406052](https://github.com/Tatung40/psikoanaliz/actions/runs/46868406052),
prospective recovery head51777ef24861e22be1924e9811d0035f7c72acbe.
R4.6.1/mirt1.48. Original nativeGH61 and R regular101[-6,6] retained:
same continuous likelihood target, not identical finite-grid quadrature.

| Output | Maximum absolute difference |
|---|---:|
| Item/shared-step/sigma SE |2.59758e-8|
| WLE theta |1.90619e-6|
| WLE model-information SE |1.34517e-6|
| Category probability |1.11022e-15|
| Native/R logLik |4.90357e-7|

Maximum relative item SE difference4.26583e-7; SE-standardized covariance
difference8.53166e-7. All prospective gates pass without alteration.

Default R fscores(WLE,full.scores.SE=TRUE) uses weighted-likelihood Hessian
curvature, whereas production declares1/sqrt(I): NOT COMPARABLE, not a
production defect. The explicitly matched expected.info=TRUE option passes;
the default-convention difference.0275229 is descriptive only.
Neither numerical item SE agreement nor person information SE agreement
establishes CI coverage or repeated-sampling calibration.

Two scoped numerical output records: full joint item/step/sigma SE and
person WLE/model-information SE, at this recorded fixture/point/conventions.
No arbitrary population, missingness, identification or quadrature extension.
No new inferential/CI certificate, no unsupported output gate opened.

Original failure: one aborted SE comparison, zero completed comparable outputs.
Bounded recovery: one completed independent comparison,0 refits/0MonteCarlo.
Actual recovery numerical batch10.770s (including R startup and native
computations); no further alternative attempted. Existing certificates,
source hashes, historical negative evidence and acceptance gates preserved.

## Decision
Supported RSM SE numerical scope: PASS.
Confirmed production estimator defects:0.
Remaining actionable validation gap within this request:0.
Full scoped production closure remains conditional on required PR CI/merge;
it does not mean universal statistical certification.

## Exact sources
core/irt_rsm.py; validation/r_mirt_rsm/reference.R (unchanged).
R mirt1.48 R/06-LoadPars.R,R/08-SE.methods.R,R/numerical_deriv.R,
R/utils.R(BL.LL/reloadPars),src/Misc.cpp,R/EMstep.group.R,
R/fscores.internal.R; original and recovery PROTOCOL.md.
