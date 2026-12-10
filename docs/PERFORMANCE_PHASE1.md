# Phase 1 performance roadmap — baseline 262b07d

No new speedup is claimed before the bounded profiling artifact is available.
No production source, scientific test, inventory, locale catalog, gate or estimator is changed.

## Reused measured evidence (historical environments, NOT new-baseline timings)

| Evidence / workload | Cold seconds | Warm seconds | Peak | Decision |
|---|---:|---:|---:|---|
| performance/rerun_benchmark.json, Rasch, after existing caching | 5.883 | .801 median | 14.8 MB tracemalloc | Existing improvement; retain operation-count/session-isolation tests |
| same archive, MIRT, after existing reuse | 32.768 | 1.362 median | 115.8 MB tracemalloc | Existing improvement; do not repeat fits |
| global_output_closure/MASTER_PERFORMANCE.json, boundary reports cases4/9 | 6.620 / 6.652 medians | .267 / .263 medians | 112.04 /111.83 MiB tracemalloc | Existing cached evidence; zero new REML fits |
| evidence/p1_4pl_score_perf/BENCHMARK.json, optimized 4PL scorer | 4.028 median | 3.666 median |13.55 MiB | Already implemented; not a new optimization |

These archives measure different workloads/environments. Do not compare them as a ranked whole-app benchmark.
Original benchmark files, negative evidence and numerical-equivalence gates are preserved.

## Ranked next steps by risk and implementation cost

1. **Exact catalog-label lookup index:** source confirms label() scans the entire catalog on every call.
   A first-match index has identical outputs/exceptions for the immutable catalog; a last-match dictionary is NOT equivalent.
   The profiling harness checks every registered static label, both locales, invalid locale, unknowns and duplicate-key semantics.
   It times a bounded representative workload and records index memory separately.
   Candidate code exists ONLY in the benchmark, not production. Apply only after measured benefit and regression review.
2. **Shared presentation/report serialization and reruns:** retain already-enforced operation-count contracts;
   use the static application census to select actual new hotspots before replaying a cached report.
   No claim that the census proves redundant refits. Current whole-app cold/warm/peak profiling remains incomplete.
3. **EM/quadrature/likelihood/derivatives:** no new timings or low-risk optimization established in this pass.
   Require a measured kernel hotspot and independent archived-equivalence contract before changing reduction order,
   precision, integration nodes, missingness masks or native algorithms.
4. **JIT/Cython/C++/parallelism:** deferred; no measured justification for dependencies or compilation overhead.
   BLAS/OpenMP thread caps are retained; no nested-pool changes.
5. **CI:** full-suite shards already use pip caches and isolated thread caps. Separate installations are not proven redundant
   across isolated runners. Do not remove tests or weaken required workflows. Setup/test critical-path timings still need measurement.

## Bounded new measurement

One Python-only automatic profiling job; no application/engine imports or model calibration.
Isolated ui/i18n.py import avoids ui.__init__ side effects: its cold measurements are catalog import costs,
NOT complete UI startup. Three fresh processes, three warm samples, cProfile, Python allocations and process RSS are recorded.
All app/pages/ui/reports/core Python sources are statically indexed and hashed.
No user data is uploaded. New measurement status is PENDING_AUTOMATIC_CI.

## Completion and preservation

The requested full-application measured roadmap is not yet complete. Runtime and peak-memory measurements for
statistical kernels, all Streamlit pages, bilingual exports and CI critical paths are not fabricated.
This PR is a measurement checkpoint; zero production improvements are applied without evidence.
699 canonical IDs/statuses, independent R evidence, original estimands/thresholds, missing-data behavior,
TR/EN localization, canonical cache keys and reproducibility/export code stay byte-unchanged.
No full-suite rerun is manually triggered. After publication, stop without polling.

## Verified lookup optimization — run48502332159

Actual measured workload: baseline median .108439738 seconds, candidate .001301883 seconds,
10902/10902 output/exception comparisons equal. Ratio83.293 is lookup-only, not app latency.
Permanent emitted evidence/digest: validation/performance/LOOKUP_EVIDENCE.json.

Production label() now uses a module-local immutable catalog index with setdefault:
first duplicate wins exactly as the old full scan. Unusual non-string inputs retain the original
equality/exception path. No translations, templates, numerical calculations, canonical keys,
data values, sampling assumptions or scientific statuses change. One index is built per module
load, never per lookup or rerun. Keys/values reference existing catalog strings.

Followup measurements report construction time, Python peak and retained dictionary overhead
separately; no hidden amortization claim. Four actual production entry points (table frame,
CSV, XLSX and DOCX localization) are profiled on one deterministic display fixture against
the original source on the same runner. Numerical/user data and semantic export contents must
match exactly. No model fitting, broad scientific profiling or repeat of the completed timing
experiment. Expensive cold/warm application routes remain outside this bounded followup.
Further optimizations require actual hotspot evidence; none are guessed.

Automatic followup is PENDING. Stop after push; no polling.
