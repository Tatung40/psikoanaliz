# Phase 2 — landed and handover (Codex)

Landed: `core/irt_multidim_general.py` `Objective.evaluate` reuses the bitwise-identical last evaluation
(callback re-request) and hoists `1-data`; ~1.9x end-to-end on mirt_065–072, all outputs bitwise equal.
Documented amendment: `validation/SOURCE_AMENDMENTS.json` (6a7c8d4→7a330e6) with exact reversible
replacements in `validation/mirt_phase3/independent_audit/EVALUATION_REUSE_AMENDMENT.json`;
`tests/test_mirt_phase3_closure.py` proves exact reversal to the frozen baseline suffix.

## 4PL M-step (mirt 1.2.0 D4: ~9.8 s, 805 EM iters × 12 items)
~85% is per-item scipy `minimize` + prior/validation overhead, not arithmetic (objective ~38 µs, already vectorized).
- Highest-impact shared solution (4PL, multistart, DIF bootstrap): one repo-owned batched M-step —
  all J items' penalized objective/gradient evaluated in one (J×Q) vectorized call, J independent
  L-BFGS-B instances driven via `scipy.optimize._lbfgsb.setulb` reverse communication in lockstep.
  Iterates are identical only if each item keeps its own setulb state and identical float op order;
  prove bitwise vs library on the N3000/J12 MAP/D4 fixture before use. Requires protected-source
  amendment of `core/irt_python_mirt_adapter.py` (hook) — not done.
- Prior fast path (`/tmp` prototype: bound-box cache + no-mask in-support LogNormal/Beta): bitwise,
  only ~6% → NOT retained.
- Numba/C++: no gain without batching (overhead is call count). Parallel items: GIL-bound; process pools
  cost > 1 ms/item; use only for independent multistarts/bootstrap replicates (seeded, order-preserving).
- Analytic simplification: none needed in the objective.

## Diagnoses
- mirt_074: `Specification` rejects `cb[1] > ub[0]` but default boxes touch at .5, so c=u=.5 reachable →
  evaluate raises. Fix (needs amendment): reject `cb[1] >= ub[0]`, or give the example disjoint boxes.
- `test_master_gt_source_amendment` fails on unchanged baseline locally (`_records` recomputation ≠
  saved comparisons); likely pandas 3.0.5 parsing vs CI version — unverified; not scientific code.
