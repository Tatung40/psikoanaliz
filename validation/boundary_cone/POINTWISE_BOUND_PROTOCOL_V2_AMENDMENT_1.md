# Joint-DIF production receipt V2 — engineering amendment 1

Parent protocol commit: `f2427b8d0a2e239cf31fb101dbec5459ef572c40`  
Measured implementation commit: `f479d650b263782d8a50004eb5b90416d4bb977d`

This prospective amendment changes engineering budgets only. It does not alter
the likelihood, estimand, physical coordinates, nuisance dimensions, profiling
map, quadrature, finite-difference stencils, numerical gates, receipt binding,
Holm families, or the pointwise asymptotic claim.

## Evidence

The frozen protocol treated a 5 CPU-second 3PL receipt ceiling as an engineering
hypothesis. Exact same-call reuse preserved every registered calculation and
produced byte-identical cached/uncached receipt payloads, unchanged refusal
classes, 306 passing tests, and the original 64-point reconciliation tolerances.
The measured cold/warm receipt costs were:

| Model | Cold CPU | Warm CPU | Cold/Warm peak RSS | Cold RSS increase |
|---|---:|---:|---:|---:|
| 3PL | 12.344 s | 12.469 s | 176.38 / 185.77 MiB | 75.36 MiB |
| 4PL | 28.672 s | 35.219 s | 173.54 / 187.55 MiB | 71.91 MiB |

Approximately 94% of CPU was required by the registered full physical
information calculations and both finite-difference stencils. Source hashing,
canonical serialization, and Schur profiling were not material bottlenecks.
Therefore the 5 CPU-second hypothesis is rejected for the exact NumPy
implementation on the measured host. This is not a statistical or numerical
failure and is not a hardware-independent lower-bound claim.

## Amended engineering limits

| Engineering limit | 3PL | 4PL |
|---|---:|---:|
| Incremental receipt CPU, hard ceiling | 15 seconds | 40 seconds |
| Incremental peak RSS, hard ceiling | 96 MiB | 96 MiB |
| Total process peak RSS, hard ceiling | 400 MiB | 400 MiB |

The preferred receipt/fit CPU ratio remains 20%. The total paid-target wall
budgets remain 65 seconds for 3PL and 600 seconds for 4PL, but they are deployment
acceptance targets rather than pre-merge code gates until they are measured on
the designated Render `0.5c-512mb` service. The current free `0.1 CPU / 512 MiB`
service is not an admissible substitute. Production activation remains off until
the paid-target benchmark is explicitly authorized and passes its identity and
resource checks.

No compiled kernel is introduced by this amendment. A future implementation
may use one only under a separate prospective review with identical arithmetic,
source/runtime parity, and platform coverage. No scientific calculation or gate
may be weakened to satisfy an engineering budget.
