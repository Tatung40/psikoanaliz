# Phase 2 → Phase 3 integration handoff

Phase2 PR #242 is merged at 9cc43c14024c56e7fc8bdc4240fc87a4646f4319. This branch preserves its files byte-for-byte and combines both PR-suite additions. INTEGRATION_STATUS.json records every imported file blob; a focused no-fit compatibility regression verifies them.

Phase3 changes: optional c/u bound configuration and pre-fit safety refusals in core/irt_multidim_general.py; both changed protected configuration sources use the existing documented SOURCE_AMENDMENTS mechanism. Original ownership pins remain unchanged. Immutable baseline tests prove the full Python calculation/optimizer/EAP suffix and the entire R reference after reversing only optional-bound reads are identical to their protected originals. No native Phase2 engine/UI source changed.

Stable contract: Specification(...,c_bounds=None,u_bounds=None); original defaults c=[0,.5],u=[.5,1]. Wide joint-free c/u refuses before fitting; wide free-c/fixedu1 has only its tested validation scope. Four original failures remain withheld. No MAP/SE/CI/p, TIF or full posterior-covariance certification is added.

The frozen scientific EVIDENCE.json was produced before Phase2 integration and retains that original execution status/provenance. It is not rewritten as a later run. Current integration is recorded separately here and in INTEGRATION_STATUS.json.

Run Phase2 and Phase3 no-fit compatibility tests and all exact-head mandatory CI. Remove draft and squash-merge only when they all pass; then verify main CI. No scientific fit/campaign is rerun for this integration.
