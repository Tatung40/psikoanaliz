# Prospective expected-information and precision audit

Base 2f7a0aaf7ffbbb1595143fc65e8dc9d8350dfecc. Research only. No fits,
simulation, status revision or replacement of an observed-information gate.
Reuse points.py with its Git-blob checks and ARCHIVE_RESULTS.md. Frozen rows
45/44 and 77/76. Primary H0 rows 45 and 77 embedded in H1. H1 rows 44
and 76 are diagnostics. Same constraints, mean/SD, group weights 3:1:1,
M3 omnibus, M7 free, 4 shifts, 12/24 genuine directions, 32 regular.
Keep planned Holm M=2/6. Do not execute earlier experiments again.

## Expected Fisher

For all 4096 patterns per group require simultaneous positive continuous
probability bounds, mass enclosing one and derivative sums enclosing zero.
Form the full probability Jacobian Gram weighted by inverse probability.
Two separate implementations (Python fixed-theta normal derivatives and
R moving-node derivatives). Use outward arithmetic including truncation,
linear algebra residuals and verified matrix bounds. Require full, nuisance
and efficient Schur lower eigenvalue bounds positive and condition upper
<=1e8 independently. Compare every matrix entry by enclosure consistency.
No success by overlap. Report any inconclusive checks. Verify information
identity, local rank, one-sided smoothness and LAN assumptions separately.
No global identification conclusion from local positivity. If successful
derive localization and loss checks without changing the empirical optimizer.

## Multiprecision

Benchmark full physical derivatives of the archived observed log likelihood
through order two at both H0 rows in the full H1 chart, including cross terms.
Use 80 and 160 bits on the parent 577-node grid for a controlled precision
comparison, fresh processes. Report CPU and peak working set, compare to
the independent frozen continuous enclosures for all entries. Benchmark
rounding is not evidence of enclosure unless independently bounded.
Do not run or reclassify older experiments. No new response data or
calibration and no production activation. Preserve all failures.
