# M255 fixed-coefficient MAP: production KKT refinement
Baseline main275dc3bdd168eb9cc6738283deba05c4ab8b3502. Policy D.
This closes only the recorded fixed-coefficient MAP numerical gate; the
private1365-person calibration remains PARTIAL and is not replayed here.

## Proven root cause
Actual production profiling identifies Python mirt1.2.0 MAPScorer's
per-pattern SciPy1.17.1 L-BFGS-B numerical-jacobian fallback on the exact
log-space GPCM subclass. For original zero-based row3 (also row28):
success=True,status0,message
`CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH`,
6iterations/27function evaluations. Native numerical jacobian
[-7.63833446e-6,-2.41584532e-5]; independently verified physical gradient
[-7.90414258e-6,-2.41255783e-5]. Thus ordinary objective-change termination
does not imply the unchanged1e-5 physical KKT gate. Five distinct patterns/
seven rows fail that original gate.
All modes are interior; minimum box-face distance3.70877, positive Hessian
minimum7.67654. No weak-identification or changed-estimand explanation is
supported for this fixed-person objective.

Original R row22 code52 remains in immutable MICRO_EVIDENCE. The detailed
original optimizer message was not saved. The new zero-start numerical-gradient
diagnostic returns code0; its separately assembled, mathematically equivalent
objective can differ in floating-point summation order. This is NOT an exact
bitwise replay or proof of the original52 message. No historical failure is
converted to success.

## Minimal production correction
core.irt_multidim.report calls the new conditional refinement after ONE native
public MAP call, only for the existing exact log-space multidimensional
PCM/GPCM scoring view. An accepted full-joint analytic Newton step is bounded,
objective-monotone to floating-point arithmetic precision, and audited against
the original1e-5 KKT gate. No pseudoinverse. Internal1e-8 target is stricter.
Only native failures trigger correction; all seven affected rows require ONE
step each. Other models and already-passing native modes are untouched.
Raw/refined coordinates, objectives, residuals and flags are exported in
MAPDiagnostics; unsuccessful refinement is WITHHELD. Native ScoreResult's
unexposed optimizer status is explicitly labelled, not invented.
The posterior objective, normal mean/covariance, theta box[-6,6], item
parameters, EAP, probability/information calculations, native calibration and
stored likelihood/AIC/BIC are unchanged. MAP curvature SD is evaluated at a
changed accepted mode; it remains conditional curvature, not certified
frequentist uncertainty. NaN/negative missing masks are preserved. Infinity
is invalid. Fully missing persons remain explicitly prior-only and suppressed.
Public report signatures/native ScoreResult shape/IDs/order are preserved.
Cache source fingerprint, postprocess classification and bundled runtime
include the correction; no global monkeypatch is used.

## Actual independent comparison
Prospective protocol is in MAP_KKT_PROTOCOL.md; final pre-execution commit
753fdccda167320730362d38cc6f8ef46e2f9305.
[Canonical run46854005806](https://github.com/Tatung40/psikoanaliz/actions/runs/46854005806).
Actual core.irt_multidim.report, same cached R coefficients, same32 complete
diagnostic rows(25 distinct). Python3.11.18/mirt1.2.0/NumPy2.4.6/SciPy1.17.1;
actual R4.6.1/mirt1.48. ZERO item fits; evaluation batch4.357s including
production reporting, R startup and reference calculations; no latency/P95 claim.

R uses actual native probtrace and stats::optim(method='L-BFGS-B',gr=...),
same theta box and original factr1000,pgtol1e-8,maxit500; each starts from
its OWN archived R mode. All refined R codes0. No retry/alternative campaign.

| Measure | Original | New |
|---|---:|---:|
| Python maximum projected gradient, all32 |2.412557834e-5|8.674261977e-6|
| Python row3/28 projected gradient |2.412557834e-5|7.111200517e-12|
| R analytic maximum projected gradient |not previously tested|5.669433085e-7|
| Python/R mode max coordinate difference |2.209197461e-6|6.730954081e-7|
| Max objective difference |2.818190126e-11|3.129940751e-12|

Both original KKT gates pass, and all R convergence flags pass. The largest
remaining Python residual belongs to an already-passing untouched native row.
Independent two-step derivative errors remain score<=1.17228e-8,
Hessian<=4.69012e-9; R score audit<=1.16517e-8. Bounds unchanged, none active.
Accepted scope: **SCOPED CONDITIONAL MAP NUMERICAL PASS** at this fixed
parameter set and diagnostic data. No new item calibration, population
recovery, uncertainty coverage, global optimum of item fitting, arbitrary
user DGP or broader model certificate is implied.

## Integrity and checks
Five earlier numerical records and original failed MAP evidence remain
byte-for-byte unchanged. New evidence stores all raw native optimizer traces,
original/refined R flags, actual production MAP/diagnostic tables, data, IDs,
settings and source hashes. Both digest families use explicit scientific
source amendments; no old pins/checkers/thresholds rewritten.
First two no-fit prechecks failed on NaN handling and a pandas read-only
fixture respectively; both retained, no independent comparison executed
in those runs. Final focused tests:5PASS; broader no-fit contracts:58PASS.
No item recalibration or Monte Carlo. Existing unidimensional/DIF evidence
and inference gates unchanged. Private M255 calibration remains PARTIAL.

## Sources
- Actual versioned Python MAP source:
  https://github.com/Cameron-Lyons/mirt/blob/v1.2.0/src/mirt/scoring/map.py
- Documented R gr/bounds route:
  https://stat.ethz.ch/R-manual/R-devel/library/stats/html/optim.html
- GPCM mathematical parameterization: Muraki(1992),
  https://doi.org/10.1177/014662169201600206 (existing verified reference).
- Existing MICRO_PROTOCOL/MICRO_EVIDENCE and REFERENCES.md.
