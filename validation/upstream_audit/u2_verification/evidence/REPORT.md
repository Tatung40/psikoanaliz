# U2 upstream verification — VERIFIED
Original d58667b661a8e84c6443b137783898a8d840c959, corrected 06e733260bdac5efdfeb81b1b8516e5172ba0985.
Executed run: https://github.com/Tatung40/psikoanaliz/actions/runs/49097588137

|Build|Targeted assertions|Upstream assertion counts|R CMD check|
|---|---:|---|---|
|original|73|{'fail': 0, 'warn': 0, 'skip': 0, 'pass': 496}|OK|
|fixed|126|{'fail': 0, 'warn': 0, 'skip': 0, 'pass': 562}|OK|

Original aliasing is an expected failing property, not a failed numerical solver.
Corrected callbacks must preserve fn/jac arguments, names and caller inputs.
Numerical parity requires bitwise-identical results, returned Jacobians, counts
and call-time callback histories across 15 matched deterministic cases.
Fixed-only tests cover forced GC and clean recovery after callback errors.

Static audit: make_callback_x duplicates the protected original template;
the result is immediately protected by its caller before any allocating work.
fcnval balances two protections; fcnjac balances three. The initial callback
template is not the mutable Fortran work vector. These statements concern this
specific path, not the entire package's memory safety.

Limitations: One Ubuntu x86_64/R/compiler environment; sessionInfo archived; R CMD check --no-manual: PDF manual generation not checked; Static protection audit plus forced-GC tests; no ASan/Valgrind or universal memory-safety proof; No claim beyond the inspected callback value-semantics correction.
No upstream source edits, production changes, merges or external submissions.
Original 699 scientific statuses unchanged. AI assisted verification design,
source review and drafting; archived runtime outputs identify executed results.

EMAIL READY: YES.
