# Computational Phase 1 — bounded measurement checkpoint

Presentation optimization is complete and is not profiled again.
Current executor is unavailable; only the next automatic bounded CI measurements are pending.

Actual production functions measured on existing repository fixtures:
Rasch objective/analytic gradient and finite-difference observed information; single-group 2PL
and two-group DIF marginal likelihood/gradient; native MIRT model probability on GH225;
multivariate G-Theory matrix MoM; linear/equipercentile observed-score equating; CTT item statistics.
Each reports first-call time after imports, three warm calls, Python peak allocation,
process high-water RSS, exact deterministic output fingerprint and cumulative cProfile call costs.
Existing fixture hashes are recorded; no response/person/posterior arrays are uploaded.

No simulation, calibration, R process, optimizer or EM fit is launched.
This avoids redundant completed scientific work but does NOT measure EM iteration counts,
REML fitting or complete user-action latency. Different workload sizes are disclosed.
The largest measured warm time in this bounded suite is not a universal app bottleneck.

A concrete allocation candidate for the shared Rasch score/information path computes eta once
instead of twice. It exists ONLY in the benchmark. Both complete/missing archived inputs,
all parameter-coordinate central perturbations and objective/gradient arrays must match bitwise.
Runtime evidence, not an operation-count argument, will determine whether it merits production use.
No new speedup or numerical/R equivalence is claimed before the artifact exists.

No production core, scientific test, original threshold, independent R evidence, 699 statuses,
localization, export/replay or missing-response code changes in this measurement commit.
Browser installation failures remain infrastructure failures; scientific tests are untouched.
