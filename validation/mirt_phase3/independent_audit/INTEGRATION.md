# Phase 2 → Phase 3 integration handoff

MERGE BLOCKED until Claude's Phase2 integration is on main. Observed branch mirt/phase2-3d at5bd416ce9d9ccff8007d665913b64244a6ac6372; Phase2 PR #242 is open and unmerged; its browser check was failing at this audit. Do not alter that branch.

Phase3 shared changes: core/irt_multidim_general.py adds validated explicit c/u bound fields and refuses unsupported overlapping boxes. Documented source amendment retains original ownership pins and an exact frozen-kernel proof. Default tight-bound objective, fitting algorithm, EAP and exports remain unchanged. No core/irt_multidim.py, native adapter or UI change. Scope registry updates are confined to existing Phase3 entries; preserve any subsequent Claude updates when synchronizing.

Stable contract: Specification(...,c_bounds=None,u_bounds=None); default c=[0,.5],u=[.5,1]; existing fixed and2D-between free routes unchanged. Wide free-c with fixedu=1 is a validation-only numerical scope. Wide joint-free c/u raises a clear unsupported-domain error before calibration. Do not catch it and invent successful inference.

After Phase2 merges: synchronize main without rewriting frozen evidence, run the scoped Phase3 tests and Phase2 compatibility tests, verify exact-head mandatory CI, remove draft only when the merge gate is satisfied, then squash-merge and verify main CI. No scientific recalibration is required solely for a conflict-free integration. If relevant objective/constraints/scoring actually change, reassess only affected scopes under PolicyD.

No UI scope promotion, itemSE/CI/p, MAP, TIF/posterior-covariance certification or broad inferential certificate. Four original failed profiles stay withheld. Preserve all first-attempt failures and raw R histories.
