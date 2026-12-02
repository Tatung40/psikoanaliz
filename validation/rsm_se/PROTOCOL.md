# RSM SE prospective numerical comparison
Baseline497ae85c7dba8dcccde8a484d1c5fac51a09773b. Policy D.
One fixed-cache R item-SE execution; no fitting/Monte Carlo.
Fixture irt_027 from validation/evidence/r_rsm.json, original data SHA256
fccfafaa23be25ec1f72baae05f5a6f905b0ad2c8c97eeab82e62a755f19af1c.
Reuse saved Python ML point (steps, sigma), no recalibration. a=1,
mu=0,sigma free, nativeGH61 and original R101 regular nodes[-6,6].
They target the same continuous observed marginal likelihood, NOT an identical
finite quadrature formula. Require native/R logLik gap<=existing0.001,
probability mapping<=1e-10, native cached normalized score<=1e-6 and PD info.
No coverage certification from numerical equivalence.

R mirt1.48 itemtype rsm ACTUALLY loads gpcmIRT, not the unused legacy rsm
class. Its adjacent steps are b_s-c_i. Set b_s=delta_1+tau_s,
c_i=delta_1-delta_i, first c fixed0, shared b_s, variance=sigma^2 free.
Require same parameter count k+C-1 and exact category probabilities.
Use documented TOL=NaN to evaluate saved estimates without EM optimization;
SE=TRUE,SE.type=Richardson (observed likelihood Hessian),
technical info_if_converged=FALSE. Record full mod2values, vcov, named
equality-constraint coordinates and actual information. No expected/complete
information or conditional-on-sigma inverse is substituted.

Transform full joint R covariance by J:
delta_i=mean(b)-c_i; tau_s=b_s-mean(b); sigma=sqrt(COV_11).
Expand tied coordinates from native information labels; stop if layout cannot
be verified. Native coordinates(delta,free tau,log sigma), full information
inverse, last tau=-sum(free tau); sigma derivative sigma.
Compare individual delta/tau/sigma SE with atol1e-5 + rtol0.001, chosen before
execution: <=0.1% relative SE numerical error (not sampling accuracy).
Compare covariance in SE-standardized units with max absolute error<=0.005,
a separate0.5percentage-point correlation/covariance engineering accuracy.
Free observed info must be PD; singular full transformed covariance is
expected because sum tau=0. Record Hessian chain/near-stationary limitation;
no claim of exact covariance equivariance away from an optimum.

Person WLE target: maximize logL+.5logI, bounds[-10,10].
Default R fscores(method=WLE,full.scores.SE=TRUE) uses weighted-objective
Hessian curvature; NOT COMPARABLE to native model-information1/sqrt(I).
Also execute the explicitly matched expected.info=TRUE option, same WLE
and max_theta10. Compare theta<=existing0.001, model-information SE using
same0.1% relative+1e-5 engineering gate. Preserve both R SE conventions.
No assumption that either is a frequentist CI coverage certificate.
One batch only; no optimizer retry, altered scientific gates or UI changes.
Stop/withhold on API/mapping/grid/identification failure. Existing production
withholding/certificates/negative evidence remain unchanged.

## One prospective bounded recovery (before new numerical execution)
R mirt1.48 SE.Numerical evaluates numerical_deriv at original longpars[est].
BL.LL calls reloadPars; src/Misc.cpp reloadPars replaces shared S4 par slots.
Richardson2 ends at the last free coordinate minus2*(delta*1000/2^3):
with defaultdelta1e-5, predict only COV_11 drifts by-.0025 in returned objects.
EMstep.group breaks on is.nan(TOL) BEFORE Mstep: no optimization is requested.
One recovery attempt will archive supplied/post-SE parameters, require the
predicted drift (diagnostic1e-10), verify original internal parvec matches the
covariance coordinate point exactly1e-12, and construct a separate SE=FALSE,
TOL=NaN object that MUST pass the original1e-12 unchanged-point gate for all
probabilities/person scores. V comes from the observed-Hessian API at its
verified original center; no covariance or threshold is adjusted.
Stop if source prediction/center/restoration fails. No alternative attempt.
Original failure retained. Existing parameter, SE, covariance, likelihood and
WLE acceptance gates remain unchanged. Maximum new R computation300seconds.
No R refit is needed if this supported fixed-estimate state isolation passes.
