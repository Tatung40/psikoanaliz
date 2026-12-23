# catR 4PL Warm-WLE multiple-root audit

Status: **VERIFIED IN PINNED R — NOT A PRODUCTION CHANGE**

## Registered question

For dichotomous 3PL/4PL items, the Warm weighted-score equation need not be
monotone. Can \`catR::thetaEst(..., method="WL")\` return one of several roots
without reporting nonuniqueness?

This is classified as a reportable API/methodological limitation, not a
numerical-root defect.

## Frozen case

- R 4.3.3
- catR 3.17 from the CRAN source package
- source path: \`R/thetaEst.R\`
- repository case: \`tests/fixtures/irt_b11/data_irt4pl_ok.csv\`, person 15
- item parameters: \`tests/fixtures/irt_b11/py_items_irt4pl_ok.csv\`
- response: \`c(1,0,0,0,1,0,1,0,1,0,1,0)\`

The independently evaluated physical Warm equation has three sign-changing
roots:

\[
-0.872758934736400,\qquad
0.377195150045959,\qquad
0.684835015953275.
\]

The source case came from an existing committed regression fixture. It was not
generated or optimized for this audit. Existing B11 checks also record
nonunique roots for 54 and 207 of 3000 persons in the two registered 4PL cases.

## Reproducer contract

\`catr_wle_multiroot_reproducer.R\`:

1. requires catR 3.17;
2. evaluates the physical 4PL Warm equation independently;
3. enumerates every sign-changing root on \([-12,12]\);
4. confirms three separated roots;
5. calls \`thetaEst\` on the full interval and three isolating intervals;
6. verifies that each isolating interval returns its corresponding root.

The independent equation and catR results must agree within \(10^{-4}\).
No item fitting, response generation, Monte Carlo or bootstrap is used.

## Executed result

Pinned run:
https://github.com/Tatung40/psikoanaliz/actions/runs/51352565464

- full interval: \(-0.8727592820846930\)
- left interval: \(-0.8727620184932993\)
- middle interval: \(0.3771884928884359\)
- right interval: \(0.6848333486513550\)
- maximum discrepancy: \(6.66\times10^{-6}<10^{-4}\)
- output SHA-256:
  \`f639752e3da570c5292197134dd461a6c076f1b0c7cacce771f9d452a9943cfb\`

The numerical roots are accurate. The verified limitation is that one scalar
is returned without exposing nonuniqueness or documenting which root is
selected when several are present.

## Fair interpretation

This does not establish that all roots are equally desirable, that every 4PL
case is nonunique, or that Warm WLE is unusable. A proportionate upstream
request is a warning/status field, a documented selection rule, or optional
root enumeration—not a demand to select a particular root.
