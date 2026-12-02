# Final scoped MIRT micro-closure
Baseline main `3dcf2a3c9f0195b76c978b4168f7bbe131e46415`; Policy D.
This supplement does not replace the original REPORT.md or historical evidence.

## Calibration versus conditional scoring
The original M255 1365-person response matrix is not in the compact archive.
Public ordinal diagnostics cannot stand in for those persons. The native
calibration remains PARTIAL; its stored logLik/AIC/BIC are not replaced by a
post-fit exact log-space calculation. Inspection of python-mirt1.2.0 confirms
separate probability clipping in model likelihood/E-step and prepared
polytomous item objectives/M-step. A scoring-only subclass is insufficient to
establish a corrected EM objective. No estimator/default or calibration
certificate is changed. A future real-data claim requires the exact private
matrix and an independently validated, consistently stable E/M likelihood.

## New numerical evaluation
See MICRO_PROTOCOL.md committed before execution, and MICRO_EVIDENCE.json.
Two converged cached R parameter sets, 32 new deterministic complete response
patterns each. Fixed coefficients; zero item calibration; actual R mirt1.48.
Both continuous MAP objectives use the same N(0,S), physical theta box and
GPCM log-softmax. Full joint scores/Hessians are independently checked.
TIF is a matrix sum of independent R iteminfo matrices. Full posterior
covariance is a matched-GH15 conditional moment, not item-parameter covariance.
Output-specific acceptance and refusal are reported separately below.

## Deliberate non-promotion
Existing archived EFA end-to-end MAP/TIF/posterior-covariance differences remain
MEASURED / NOT CERTIFIED. Passing new identical-coefficient arithmetic does
not retrospectively certify independently estimated item solutions.
No arbitrary user model, frequentist coverage, untested quadrature, missing
data or sample-size scope is certified by this supplement.
The public API does not expose a Python MAP optimizer flag; independent
projected-gradient and positive-curvature gates are used instead.

Binary bifactor nonconvergence/recovery failures and PCM testlet
parameterization mismatch remain withheld. Existing successful GRM/GPCM
bifactor numerical evidence is retained without new fitting.
No new demonstrated efficient exact native 3D NRM route is available:
unaccelerated analytic SLSQP and Ramsay600s failures are preserved, not
repeated. Stochastic integration is not silently equated with the registered
GH likelihood. Four withheld free-asymptote profiles remain unchanged.
Existing unidimensional IRT/DIF certificates and all inference gates unchanged.

## References
Original verified references in REFERENCES.md apply: Muraki(1992), Chalmers(2012),
Reckase(2009), plus versioned native Python/R implementation sources.
R probabilities and iteminfo are independent native calculations; R posterior
moments/modes are explicit matched mathematical references, NOT a claim that
native R fscores was used.

## Actual execution and decisions
Prospective protocol/code commit `1e9543bfae53428179456b104ad49c2f4260438a`,
independent run [46833633195](https://github.com/Tatung40/psikoanaliz/actions/runs/46833633195).
Python3.11.18 / python-mirt1.2.0 / NumPy2.4.6; actual R4.6.1 / mirt1.48.
One batch,11.95s evaluation excluding environment setup; zero item calibration.
32 diagnostic rows per parameter set (25 distinct patterns), not32 independent
population/calibration replications. Source item fits were converged.
The no-M-step R object's iteration flag is not treated as new calibration
convergence; person MAP optimization is audited separately.

| Fixed cached R parameters | IIF max difference | TIF max difference | Posterior covariance max difference | MAP max difference | MAP gate |
|---|---:|---:|---:|---:|---|
| M255 2D CFA MGPCM |6.43929e-15|5.32907e-15|5.41234e-16|2.20920e-6|FAIL / WITHHELD|
| 2D EFA MGPCM high precision |4.66294e-15|4.44089e-15|1.60982e-15|1.34834e-6|PASS / SCOPED NUMERICAL|

Five NEW output/parameter-set numerical records pass: two TIF, two full
posterior covariance, one EFA-fixed MAP. IIF is corroborated, not counted twice.
Certificates concern identical fixed coefficients on the stated complete
patterns/grids only. No new end-to-end calibration or inferential certificate.
Existing historical end-to-end unthresholded measurements remain unthresholded.

M255 MAP is explicitly NOT CERTIFIED: native Python maximum projected
gradient2.41256e-5 exceeds the prospective1e-5, and R person22 returns optimizer
code52 (the saved table does not include the detailed optimizer message).
R max projected gradient2.52971e-6. No retry, status laundering or threshold
change. Near-identical coordinates/objective (max2.81819e-11) do not override
these failures. Strongly positive local Hessian (minimum7.67654) does not
support a weak-identification explanation for this fixed-person objective.
EFA-fixed Python/R projected gradients7.84324e-6 /3.24920e-7; Hessian minimum
3.80475. EFA MAP objective gap5.43565e-12. No active theta boundaries.
Two-step derivative maximum errors: score1.17227e-8, Hessian4.69012e-9.

MICRO_EVIDENCE.json retains source fits, parameters, new data/IDs, settings,
R outputs, raw MAP convergence codes and full covariance/info values with
per-file hashes. Dense node probability/likelihood arrays remain in the
original complete workflow artifact; omission is explicitly listed by hash.
Original EVIDENCE.json and all failed evidence remain byte-for-byte unchanged.
Production defaults, UI gates, native item estimators and historical
certifications are unchanged. No universal model promotion.

**Scoped production closure:** released supported outputs can remain available
with these explicit limitations; full MIRT numerical/inferential certification
is not claimed. M255 calibration, M255 MAP stationarity, incomplete3D NRM and
previous withheld profiles remain the exact outstanding scopes.
