# PR 331 re-audit at 877b9714

Reproduced before editing against the independent re-audit archive
(SHA-256 db959eb1cd03575ed36d310e403ec2434ac8ea4e3d9abce8c880e58c64064166).
These are numerical regressions. No inference, identification or global optimality
claim. Original CALIBRATION.csv, the earlier code-1 failures, the 140 references
and the 699 inventory records remain unchanged.

## Person scores

For six middle responses with slopes (0,s,2s), intercepts (0,-6,-2st),
s = 2^-30 and t = 6 + 2^-25, the exact score has the sign of t minus theta.
At 6 it is +1.54904380068e-25. The old page released 5.999999995024654
with SE 438624822.21. Now both fields are empty. The exact-wall grid
(1, 2 or 6 items, s = 2^-j for j=1..30, middle intercept 0, .5, 2, 3,
-4, 6 or -6) fell from 292/630 false interior classifications to 0/630.
The distinct near-wall case 5.99995 remains within the existing 1e-4
refusal band. A finite unconstrained diagnostic is insufficient for release.
Check both inner score signs and the candidate. Resolve nominal cancellation
at the wall with 80-digit evaluation of the supplied binary64 inputs.

## 4PL ML

Use the full registered physical box and strict c < d. For every c in [0,.5],
d = c + (1-c) exp(-u), u >= 0, covers (c,1]. A flat limit is ineligible.
The optimizer uses the chain rule. Acceptance checks the physical gradient
at actual walls, likelihood gain, feasibility and solver success. On the
symmetric one-coordinate slice (one positive in four million), d = 5e-7
rather than 1e-6 gains 0.30685294444 log units. The physical d score per
person at 1e-6 is -0.250000125, formerly projected to zero. This slice
does not identify four free parameters.

On tests/test_4pl_ml_upper_bound.py::_data(), GH41 log likelihood rose from
-7635.082569656138 to -7633.423011208448. Independent base R at FOUR_POINT.csv
(rows a,b,c,d) yielded a 4.55e-12 gap and maximum projected physical score
5.544e-8 per person. Reproduce from the repository root with the test fixture:

~~~sh
python -c "from tests.test_4pl_ml_upper_bound import _data; import numpy as np; np.savetxt('X.csv',_data(),fmt='%d',delimiter=',')"
D=validation/irt_audit_recovery
Rscript --vanilla "$D/walls.R" X.csv "$D/FOUR_POINT.csv" -7633.423011208448
~~~

## 3PL independent reference

On Windows R 4.6.1 the cold, curvature-scaled nlminb returned code 0 on
3pl_1000x10_5. Its scaled free condition number was 373.204, gradient/N
1.48233903e-9 and coefficient error 1.04853804243632e-5, outside the 1e-5
gate. A 1.08654980e-5 Newton displacement predicts only 1.59166125e-13
log units, smaller than one ulp at -4930. Relative objective stopping
cannot resolve it. The same single score correction on each free face uses
only the R fit, with no comparison-point initialization or optimizer retry.
The original controls and gates stay fixed. That case reached 3.80117610e-7
distance and 1.08570930e-14 free score/N. No production coefficients changed.

CALIBRATION_POLISHED.csv records five cold runs with pre-step diagnostics.
COLD_POINTS.csv gives every before/after coefficient, final score/N and face.
An initial post-write assertion compared named and unnamed R masks using
identical and stopped after writing the vectors. Checked all 210 saved entries
against POINTS.csv, ignoring names only, and normalized the largest active
score column by N as labelled. No refit or substitution. All five pass,
maximum distance 6.53631139e-7, minimum scaled curvature .00153912.
Independent Python GL32 vs R GL10 at these saved points gave maximum absolute
differences 5.01e-12 in log likelihood and 2.86e-15 in score/N.
Use calibration.R as in README.md with a fresh output path and optional
fifth argument for each point table. The cold-point pytest rechecks the
full vectors against the generated fixtures without an optimizer.

## Golden comparison

EAP_ROWS.json lists 1-based indices independently checked by GL24 and
the Simpson regression (GRM 24, PCM 248, GPCM 276, NRM 0). Largest changed
error fell from 0.000273185 to 2.45e-15 or less. Compare the old values
against same-run library output, then change only the two posterior moments
and method string expected in those cells. Keep identity, raw totals,
other rows and the full new reports under exact comparison. The former ID
substitution passed with the prefix exemption. The new comparison rejected
30/30 single-cell mutations of actual snapshots. The pytest control also
injects changes outside the reviewed rows.

Run python -m pytest -q tests/test_audit_recovery.py tests/test_4pl_ml_upper_bound.py
from the repository root. Numerical comparisons depend on the stated builds.
