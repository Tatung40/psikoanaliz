# Final coherent U3/U4 pipeline checkpoint

Six failed runs inspected: 48435428198 / 48436073574 (AST), 48439263032 (locked namespace; U5 PASS), 48440268818 (CRAN/upstream source identity), 48441402269 (RcppArmadillo), 48443797999 (pak any::stats/stats4/methods/splines resolution). Original failed evidence retained.

Install only repository packages; base packages remain mandatory in prebuild namespace/version checks. Exact upstream commit e9cb414d8bc283b47e9c1eec5ad509f3ef9f8ad4, source blob 1ff42ae138b70197c4f57556f3f0a5cc320b011b and exact DESCRIPTION must match before installation. Unique source patches and reversibility assertions remain. One shared patched installation, explicit version/path checks, no runtime namespace mutation. Independent baseline/patched U3/U4 processes archive outcomes and fail aggregate on unresolved assertions. Baseline is CRAN 1.48, patched upstream 1.48.7; version distinction is recorded, not claimed identical. All test estimands/tolerances unchanged. No speculative numerical edits.

U1/U2/U5/U12 PASS evidence preserved, not rerun. Dependency failure is archived as not-yet-executed, never PASS. One new automatic CI cycle pending; stop without polling.
