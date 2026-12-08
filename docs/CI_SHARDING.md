# Full regression CI

Infrastructure-only repair for main run47969997841/job147153378729, which timed out after75minutes at2592 reported outcomes(99%),with39observed skips and no reported failure. Coarse72-result timestamps do not identify one slow test. A collection-only bootstrap maps those timing blocks to whole files; deterministic longest-processing-time assignment balances six workers while keeping file fixtures together. Newly collected file costs fall back to test count. Each worker records actual durations for diagnosis.

The mandatory pytest check remains the aggregate gate. Main and opt-in full-regression PRs collect the default full pytest inventory, require every worker to independently collect that exact inventory, and execute its disjoint selection. Aggregation rejects missing/duplicate tests, failures, incomplete calls and any changed skip set. Existing test files, scientific assertions, environments, dependency requirements, Golden Master, LSAT6 and Native R gates are unchanged. Standard PR shard A/B retain their existing selection.

CI artifacts retain the plan, all per-node outcomes/JUnit, measured worker CPU/wall time and full union/skip audit. These costs are CI infrastructure and charge zero seconds to the scientific ledger, whose remaining3709.64434487seconds is preserved. No production or certification change.

Actual collection-only run47987506987/job147211441685 passed:2616 tests and39observed original skips; reference artifact16134858330, SHA256 1029a3d20b3f5da25190ee1e84fd313e962660421232513aa0bf7bb96395f3a8. Six predicted loads are797.37–797.44seconds each. These coarse estimates are not measured per-test times or a completed suite result. Full PR and main execution must pass the exact inventory/outcome audit.
