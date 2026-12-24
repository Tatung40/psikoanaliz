# Prospective M1 archive implementation check

Base 81154401. Use the first archived joint omnibus M3 comparison for each
model (45/44 and 77/76), all rows and all 12 items. M7 slopes and difficulties
remain group-specific. Use the registered V5 reference for 77 and the original
GH201 vector for 76 in f479d650b263782d8a50004eb5b90416d4bb977d
tests/fixtures/joint_dif_receipt_v2. Check source blobs. No fits or simulations.

Evaluate continuous-normal observed negative Hessians and physical scores at
both archived points. Use mean and SD. Embed H0 in H1, retain four M3 slope
and difficulty shifts plus all 12 or 24 genuine coordinates, profile 32 regular
nuisances. Verify positivity or a negative direction by enclosure, otherwise
report unresolved. No ridge or deletion. Compare all entries against separately
implemented R quadrature. Require R likelihood, scores and per-person Hessians
consistent with enclosures (or report discrepancies). Numerical agreement alone
never certifies. Check original 1e-5 per-person physical residual, condition 1e8
and .001 LR discrepancy without changing historical classifications. Also report
exact-face residual, saturated gaps and what can be proved about loss, separately
from global localization. No isolated sample establishes asymptotic rates.

Benchmark increasing precision on the same archived response patterns, with
a separate directed MPFR calculation at 80 and 160 bits, varying grid order
with sample-size schedule as well. Require containment of the continuous value
by proof, compare to full-jet audit. Record CPU and process peak memory, state
scope of costs. No claim of production readiness. Retain failures.
