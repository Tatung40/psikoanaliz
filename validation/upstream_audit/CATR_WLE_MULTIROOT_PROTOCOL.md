# catR 4PL Warm-WLE multiple-root audit

Status: **VERIFIED IN PINNED R — NOT A PRODUCTION CHANGE**

Base commit: `0762ea1f5d2893df24acaa86645eaafa5c9a6aea`.

## 1. Registered question

For dichotomous 3PL/4PL items, the Warm weighted-score equation need not be
monotone. Can `catR::thetaEst(..., method="WL")` return one of several roots
without reporting nonuniqueness?

This is initially classified as an API/methodological limitation, not an
upstream defect. It becomes a reportable defect only if the pinned reproducer
shows that multiple roots exist, the returned value silently depends on root
selection, and the documented contract provides no warning or selection rule.

## 2. Frozen source and case

- R 4.3.3
- catR 3.17, CRAN source mirror
- source path: `R/thetaEst.R`
- source behavior: a scalar root is returned after endpoint/optimization
  bracketing; no multiple-root diagnostic is returned.
- repository case: `tests/fixtures/irt_b11/data_irt4pl_ok.csv`, person 15
- item parameters:
  `tests/fixtures/irt_b11/py_items_irt4pl_ok.csv`
- response vector:
  `c(1,0,0,0,1,0,1,0,1,0,1,0)`

The existing frozen B11 fixture records
`thetaEst(..., range=c(-12,12)) = -0.872759282084693`.
The independent physical Warm equation has three sign-changing roots near

[
-0.87275893,qquad 0.37719515,qquad 0.68483502.
]

This source case was selected from an existing committed regression fixture,
not generated or optimized for this audit. Existing B11 checks record
nonunique Warm roots for 54 and 207 of 3000 persons in the two registered 4PL
cases; EserPsychometrics returns missing for such persons rather than choosing
silently.

## 3. Reproducer contract

`catr_wle_multiroot_reproducer.R` must:

1. require exactly catR 3.17;
2. evaluate the physical 4PL Warm equation independently;
3. enumerate every sign-changing root on ([-12,12]);
4. confirm exactly three separated roots for the frozen case;
5. call `thetaEst` on the full interval and on three isolating intervals;
6. show that each isolating interval yields a different legitimate root;
7. show that the full-interval result equals one root without a nonuniqueness
   status, warning or alternative-root output.

The independent equation and catR results must agree within (10^{-4}).
No item fitting, response generation, Monte Carlo, bootstrap or changed
parameterization is allowed.

## 4. Interpretation

Passing the reproducer establishes:

- the 4PL Warm estimating equation is nonunique for a finite ordinary input;
- a single returned scalar is insufficient to communicate that nonuniqueness;
- changing the admissible search interval can select a different root.

It does **not** establish that every root has equal statistical desirability,
that catR's numerical root is inaccurate, or that Warm WLE is unusable
generally. The appropriate upstream request would be a warning/status field,
documented root-selection rule, or optional enumeration—not a demand to choose
a particular root.

## 5. Stop and reporting rules

Do not contact maintainers until the script passes in a clean pinned
environment and its console output is archived with package/session identity.
If current catR differs from 3.17, rerun the unchanged case separately and
report versions independently. Do not alter production estimates, historical
fixtures or certification statuses. A maintainer report must be concise,
neutral, reproducible and limited to the verified behavior.

## 6. Executed result

The frozen reproducer passed without modification:

- workflow run: https://github.com/Tatung40/psikoanaliz/actions/runs/51352565464
- source commit: `dc5f1c60e7dd587b5e1c2e6ef69c8fbc5d55c8ba`
- R 4.3.3; catR 3.17
- independent roots:
  (-0.872758934736400, 0.377195150045959, 0.684835015953275)
- full-range `thetaEst`: (-0.8727592820846930)
- isolating-range results:
  (-0.8727620184932993, 0.3771884928884359, 0.6848333486513550)
- maximum absolute difference from the corresponding independent root:
  (6.66\times10^{-6}<10^{-4})
- output SHA-256:
  `f639752e3da570c5292197134dd461a6c076f1b0c7cacce771f9d452a9943cfb`

Verdict: **SUPPORTED as a silent nonuniqueness/API limitation.** The numerical
root returned by catR is accurate; the verified problem is that one scalar is
returned without exposing that the Warm equation has multiple admissible roots.
No maintainer contact has yet been made.
