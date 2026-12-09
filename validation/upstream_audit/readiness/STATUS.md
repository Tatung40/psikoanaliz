# Upstream readiness status (isolated; nothing submitted)
| ID | Status | Evidence | Remaining limitation |
|---|---|---|---|
| U1 mirt lognormal Hessian | READY | Actual master `d_priors` C++ compiled original vs patched, 45-point grid: original gap 1687.55, patched 2.07e-9, gradient 8.2e-10 (run 48430351053) | No full mirt package rebuild/test suite run |
| U2 nleqslv aliasing | READY | 3.3.7 source patched (6 lines, fresh argument vector), installed; reproducer FALSE→TRUE, termcd/x unchanged, package examples OK | `R CMD check` not run |
| U3 expected.info forwarding | PENDING | v1 harness error ("'...' used in an incorrect context", deparse/eval) preserved in READINESS_v1_run48430351053.json; v2 language-level patch (readiness_u34.R) | awaiting CI |
| U4 nominal extreme shortcut | PENDING | same as U3 | awaiting CI |
| U5 TAM msq.itemfit helper | CONFIRMED legacy-helper defect; public impact NOT demonstrated | Exported `msq.itemfit` body does not reference kurt; reversed item order changes grouped Infit_t only by 2.2e-8 (≈ estimation tolerance; Outfit_t 2.3e-8) | Do not claim user-facing impact |
| U12 L-BFGS-B status | READY (v3 = submission patch, status 51) | v3 PGTOL priority: interior-stationary and bound-optimal starts unchanged (status 0), reproducer 0→51 (pgtol_v3_output.txt); SciPy 1.18.1 reproduces | Earlier status 52 came from the v1 `info=-8` patch (history/); not other architectures |
