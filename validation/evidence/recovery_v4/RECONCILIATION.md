# RECOVERY_PROTOCOL_V4: reconciliation (read-only)

- **Branch:** research/3pl-4pl-active-set-v4, from base cb04981.
- **Base CI:** 27 success, 6 skipped, 1 neutral, 0 failures.
- **Untouched:** PR #305, the pilot, validation-output/joint-dif-pilot, all historical evidence, production code and the 699 statuses.

## Commits

| Commit | Content |
|---|---|
| 7a1d47dc | Preregistration (protocol only, before any fit) |
| 7d27e482 | Phase A implementation and tests |
| e9c83799 | Phase A evidence |
| 779eae77 | Phase B implementation |
| 2a44df1b | Phase B evidence |
| this commit | Reconciliation |

The gate passed on 7d27e482 and on 779eae77: exact Python/R/mirt/nloptr versions, source sha256 values, protocol byte-identical to 7a1d47dc and an ancestor of the SHA, and baseline hashes.

## Phase A: 3PL row 56 (run 50650547174)

| Pass | Start | Fixed g = 0 | logLik (R native) | Iterations | CPU s | Rule hits (g, score) |
|---|---|---|---|---|---|---|
| 0 | R default | none | −10088.3461940613 (= V3) | 54 | 32.1 | 10 items with 0 < g ≤ 1e-4 and score < 0; only M8 lies above the active tolerance (g = 4.38e-6, score −0.049) |
| 1 | R default (new cold start) | M1, M2, M3, M4, M5, M7, M8, M9, M11, M12 | −10088.3461938544 | 52 | 30.6 | none |

**Row 56 gates (all unchanged limits):**
- KKT per person: R native 1.67e-7, Python native 8.29e-7, common GH201 1.90e-7 (R) and 8.29e-7 (Python).
- ΔlogLik 4.1e-8, latent 6.5e-6.
- λmin 10.78, condition 1387, curvature stability 4.6e-6.
- Feasible, 10 active bounds.

Row 56 **PASSES**.

**3PL model-wide** (31 immutable V3 rows plus the new row 56): 32/32 rows, max ΔlogLik 2.6e-6, max ΔLR 5.1e-6.

The model is **NUMERICALLY RECOVERED**. All 24 contrasts have an active bound, so **inference stays WITHHELD**.

## Phase B: 4PL rows 77, 80, 93, 102 (run 50651608154)

The preregistered reproduction gate **STOPPED** the phase. The cold-start Python refit of row 77 differs from the archived V3 `exact_python` by 2.04e-7, above the 1e-9 tolerance.

No R start, polish or selection was executed, and the tolerance was not changed. The cause is not verified; a different hosted-runner CPU/BLAS path at the tol = 1e-9 EM stop is plausible.

**4PL stays UNRECOVERED** (V3: 28/32 rows), and inference stays WITHHELD.

**What would unblock it:** a new preregistration (V5). It must either archive the Python 4PL refit coefficients from the V3 run's own environment, or define reproduction against a freshly archived Python reference within the same run. It must be decided before any fit.
