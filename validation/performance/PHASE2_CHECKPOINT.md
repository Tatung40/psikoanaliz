# Actual 4PL batching — validation checkpoint

Base: eb6faf403a8ff0a8a1cd4e64ebdc9eff3b624a2b.
Exact uploaded prototype archived at 17b226356f1b58d1d67a7b9c255587458150b88f.
Expected prototype SHA256: 31765797138a7b9f5d0d8f9e91a9215f1fc41e7fb28258c47d683b29e933b747.
The prototype is read as bytes only; its synthetic experiment is never executed.

Candidate: validation/performance/batched_4pl_candidate.py.
Adaptation uses mirt 1.2.0's actual clipped tail arithmetic, closure sufficient
statistics, prior objects, inward-adjusted bounds, and item optimizer options.
Independent reverse-communication states retain the original dot/reduction
order. Grouping does not replace per-item dot products with einsum.
SciPy's default gtol is 1e-5 here, not the synthetic prototype's 1e-8.
Each validation M-step checks every objective/gradient and complete per-item
optimizer trajectory, final values, iteration/evaluation counts and status.

Bounded push workflow: performance-phase2.yml, one job, 15-minute wall limit,
600 CPU seconds in the validator, single numerical-library thread.
Reconstruct only registered D4 seeds 416/417, N3000/J12, MAP, GH61,
max_iter50000, tol1e-10. One instrumented pair and two alternating timed pairs
per seed. No new DGP, Monte Carlo campaign, R fit or synthetic benchmark.
Require installed source equality to inspected upstream commit
0cf47428e43364d9c1b1c5ac8f2f0c5dc268e3d2 before calibration.
Archive actual source identities, SciPy driver, aggregate timings, output hashes,
and failures even when admission fails. Raw response/person arrays are not emitted.
RSS is whole-process high-water memory, not attributable candidate memory.

Status: NOT EXECUTED locally (executor unavailable); Actions result pending.
No actual-D4 speedup or equivalence claimed yet.
The original archived D4 reference evidence and historical failures are immutable.
Exact baseline/current fit equality transfers existing independent-reference
contracts only within their original scopes; it creates no SE/CI certification.

Production activation is deliberately withheld. The candidate is imported only
by the bounded validator, whose temporary EM hook is restored in finally.
No protected production source or source-amendment registry is modified.
After both D4 cases and repeat timing gates pass, a separately reviewable exact
adapter source amendment, reversal proof, all transitive guards/standalone auditors
and production admission checks are still required before default integration.
Do not merge this draft as a claim of validated production acceleration.
All 699 IDs/statuses, TR/EN, estimands, gates and replay remain unchanged.
