# RSM SE closure attempt — BLOCKED / NOT CERTIFIED

Baseline497ae85c7dba8dcccde8a484d1c5fac51a09773b; MAP PR246 is merged and its PR checks passed.
One existing irt_027 fixture and cached Python ML point were reused.
No Monte Carlo, production/UI change or threshold modification.

## Verified mathematical/API scope
- Native item covariance is the inverse full observed marginal-information
  matrix in(delta,free tau,log sigma). Last tau=-sum(free tau);
  sigma SE uses derivative sigma. No sigma-conditional inverse is substituted.
- R mirt1.48 rsm actually loads gpcmIRT; its adjacent steps are b_s-c_i.
  The unused legacy rsm class must not be mistaken for the active constructor.
- R documented SE.type=Richardson evaluates observed Hessian information.
  Full joint covariance must be propagated through
  delta_i=mean(b)-c_i,tau=b-mean(b),sigma=sqrt(COV_11).
- Original quadrature conventions retained: PythonGH61 versus R regular101
  on[-6,6]. Same continuous likelihood target, not identical finite-grid math.
- Default R fscores(WLE,full.scores.SE=TRUE) uses weighted-objective Hessian
  curvature. Native person SE is1/sqrt(I). These definitions are NOT COMPARABLE.
  Explicit expected.info=TRUE matches the declared native information SE;
  no numerical person comparison was reached.

## Actual failed execution
Prospective protocol and code7be743f7f9f8d3abb86779be3e02bce9ea93fd12.
A YAML-only pre-execution failure46865701190 executed zero jobs.
Corrected request head1d652c02ef160c3b001df8253abb6c5c8a2f9663,
[run46866222494](https://github.com/Tatung40/psikoanaliz/actions/runs/46866222494),
job143408195353, actual R mirt1.48.

After documented TOL=NaN evaluation with Richardson SE, the check
`max(abs(mod2values(fit)$value - sv$value)) <1e-12` failed.
No completed comparable covariance, item-SE or person-SE result is available.
The maximum drift and responsible parameters were not printed before failure.
Thus no numerical difference can honestly be supplied. Whether this is native
preprocessing, numerical-SE perturbation state, or another cause is UNKNOWN.
Do not classify it as a demonstrated production estimator defect.
Do not remove/relax the preservation check or pretend this is an unchanged
fixed-point covariance comparison.

The source requested zero item optimization, but unchanged-point execution
was NOT established. Item-SE attempts1/completed0; Monte Carlo0;
new numerical/inferential certificates0. Full partial artifacts and stderr
remain in the original workflow; EXECUTION_FAILURE.json and log excerpt
preserve the blocker. All previous evidence and production gates unchanged.

## Minimum remaining work
Read and archive exact native pre/post-SE parameter tables before the failing
check; isolate which fields/values move and when. Only then choose a supported
unchanged-point information path. This run was not retried; no calibration,
alternative estimator, UI or new inference was introduced.

**Remaining actionable validation gap:1 (RSM item/person-SE numerical closure).**
**Confirmed new production defects:0.**
**FULL SCOPED IRT PRODUCTION CLOSURE:NO.**

Sources: actual core/irt_rsm.py; validation/r_mirt_rsm/reference.R;
R mirt1.48 R/06-LoadPars.R,R/08-SE.methods.R,R/fscores.internal.R;
documented mirt TOL/SE.type and fscores expected.info APIs.
Numerical SE equivalence would not establish CI coverage even after this
implementation/API blocker is resolved.
