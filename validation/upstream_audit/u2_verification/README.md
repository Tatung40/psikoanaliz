# Isolated verification of nleqslv issue #16

Original: d58667b661a8e84c6443b137783898a8d840c959 (3.3.7).
Correction: 06e733260bdac5efdfeb81b1b8516e5172ba0985 (3.4.0), its direct child.
Upstream: https://github.com/bertcarnell/nleqslv/issues/16

No upstream source modification is made. The workflow builds/checks both versions
once and reuses the check-installed packages for targeted verification.

The original callback-retention regression must fail, the correction must pass.
Fifteen matched deterministic cases require exact numerical results, returned
Jacobians, solver counts and call-time histories. Corrected-only GC-torture,
named-argument and post-error cleanup checks audit the specific protection path.
R CMD check --no-manual executes each version's complete upstream tests; the new
test-callback.R is retained verbatim in evidence. No tests or expectations removed.

The successful summary requires zero check errors/warnings/notes, zero upstream
test failures/warnings/skips and both targeted suites complete. Missing outputs
cannot become PASS. Failure logs are archived with a PARTIAL verdict.

The evidence directory is committed automatically only on this isolated branch.
The triggering paths exclude evidence to prevent repeated runs. Checksums, pins,
check logs, targeted outputs, RDS comparisons, environment and a verification
email draft (only if VERIFIED) are permanent Git records. Artifact retention is
additional, not the sole archive.

Scientific limitation: one Ubuntu x86_64 R/compiler environment, no PDF manual
check, no ASan/Valgrind or universal memory-safety claim. Forced GC plus static
protection analysis and exact comparisons provide bounded evidence for this fix.

No production changes, scientific-status changes, merge or external submission.
699 original statuses remain untouched. AI assistance: verification design,
implementation, static review and drafting; numerical claims require actual logs.
