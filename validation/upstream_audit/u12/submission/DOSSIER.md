# U12 — `optim(method = "L-BFGS-B")` reports convergence after a line search that made no progress

**Verdict:** CONFIRMED DEFECT (status propagation), not a documented limitation.
**Novelty:** the mechanism is a PREVIOUSLY KNOWN ISSUE in the L-BFGS-B user community (SciPy downstream reports, 2015–2026). No R Bugzilla or R-devel report of it was found. The ORIGINAL CONTRIBUTION is the finite-valued R reproducer, the exact causal trace, the observation that R's documented code 51 can never occur, and a status-only patch validated on R-devel.
**Submission:** prepared, not sent.

## 1. Defect

When the Moré–Thuente line search (`dcsrch`) stops with a `WARNING` and has not decreased f, `lnsrlb` still returns `task = "NEW_X"`. `mainlb` then applies the relative-reduction test to that non-step:

  (f_k − f_{k+1}) / max(|f_k|, |f_{k+1}|, 1) ≤ factr·ε,  with f_{k+1} = f_k.

The left side is 0, so the test passes for every factr ≥ 0. The result is reported as `CONVERGENCE: REL_REDUCTION_OF_F <= FACTR*EPSMCH`, so `optim()` returns `convergence = 0`.

The test is only informative after an accepted step. Any step that passes the Armijo condition f_{k+1} ≤ f_k + c₁α gᵀd (c₁ = 10⁻³) has f_k − f_{k+1} ≥ c₁α|gᵀd| > 0. With no step there is no evidence of stationarity at all. The projected-gradient test, which has just failed, is never re-examined.

There is a second inconsistency. `?optim` documents code **51**, "a warning from the L-BFGS-B method", and `optim.c` maps `task = "WARN*"` to 51. However, the only source of warnings is `dcsrch`, and `lnsrlb` always rewrites them to `NEW_X`. So code 51 can never occur in R.

## 2. Minimal reproducer (`reproducer.R`)

f(x) = 10(x−0.6)² + 10¹⁰⁰·z²(3−2z), with z = min(1, max(0, 4(x−0.75))), on [0, 1]. The second term is a smoothstep barrier for x ≥ 0.75. f is finite and C¹, with an exact gradient and a unique minimiser 0.6.

| Build | par | convergence | message | counts | gr(par) |
|---|---|---|---|---|---|
| R 4.3.3 (Ubuntu) | 0.5 | **0** | CONVERGENCE: REL_REDUCTION_OF_F | 3, 3 | −2 |
| R 4.6.2 (r90785, from source) | 0.5 | **0** | same | 3, 3 | −2 |
| R-devel r91044 (2026-12-08) | 0.5 | **0** | same | 3, 3 | −2 |
| R-devel r91044 + patch | 0.5 | **51** | WARNING: ROUNDING ERRORS PREVENT PROGRESS | 3, 3 | −2 |
| SciPy 1.18.1 (C port) / 1.14.1 (Fortran 3.0) | 0.5 | success=True | RELATIVE REDUCTION OF F | nfev 3 | −2 |

The projected gradient is 0.5, far above pgtol = 10⁻⁸. Because `iback = 1`, the existing `iback ≥ 10` warning (`info = −5`) does not engage.

R stops with an error on non-finite `fn`. In R the defect is therefore reached through large *finite* values such as penalties or sentinels; that is how it arose in our application. In SciPy the usual trigger is `inf`.

## 3. Exact trace (instrumented copy of `lbfgsb.c`; `../warning_trace.txt`)

1. Iteration 0, with both bounds set. The Cauchy point is the upper bound, so d = 0.5 and the first trial is α = 1 (α_max = 1). This gives φ(1) = 10¹⁰⁰ and φ′(1) = 4, with φ(0) = 0.1 and φ′(0) = −1.
2. `dcstep`, case 1 (φ(1) > φ(0)): θ = −3·10¹⁰⁰ and γ = 3·10¹⁰⁰. Then p = γ − φ′(0) + θ = **0** exactly, through cancellation. So α_c = 0 is chosen over α_q = 5·10⁻¹⁰¹, and the next trial is α = 0, which re-evaluates x₀.
3. `dcsrch`: brackt = 1 and α ≤ stmin = 0, so `WARNING: ROUNDING ERRORS PREVENT PROGRESS` with f = f_old = 0.09999999999999995.
4. `lnsrlb` (src/appl/lbfgsb.c, r91044, l. 2543–2556): `WARN` is treated like `CONV`, giving `task = "NEW_X"` with `info` unchanged.
5. `mainlb` (l. 830, 838): pgtol fails (0.5), then fold − f = 0 ≤ tol·ddum, which gives `CONVERGENCE`. `optim.c` (l. 699) then returns `fail = 0`.

## 4. Affected sources

- **R:** `lnsrlb`'s `WARN → NEW_X` rule and `mainlb`'s test are present in every tag checked: R 1.0.1 (r8828, 2000-04-14), 1.1.1, 1.2.1, 1.9.0, 2.0.0, 3.0.0, 4.0.0, 4.3.3 and 4.6.2, and in trunk r91044. Every one says "L-BFGS-B (version 2.3)". `src/appl/lbfgsb.c` (sha256 bc7317b9…8748) and `optim.c` (dfb9b0fc…5e0e) are byte-identical in 4.6.2 and r91044. 4.3.3 differs only in its header and includes.
- **Reference code:** Fortran L-BFGS-B 3.0 `lnsrlb` (SciPy v1.14.1 `lbfgsb.f` l. 2556) has the same rule, and so does SciPy's C port (main 23fcc82, `src/lbfgsb.c` l. 2647).

## 5. Prior reports (one bounded audit; Bugzilla and GitHub search are blocked to automated access, so searches went through a web index)

- **R:** PR#8261 (2005; a Cholesky failure in `formk` with a non-zero step: a different mechanism) and PR#3000 (2003; not reproducible). No identical report was found. *Search Bugzilla manually before filing.*
- **SciPy upstream:** #23161 (C-port regression; a maintainer proposed rejecting no-progress steps; related, not identical). A scipy-dev thread from 2015 shows a NaN objective giving success=True at x₀ (same symptom).
- **Downstream (2026):** scipp-atlas/pyhs3#441, vboussange/ilg-toolkit#151, RMKruse/mltpy#134 and gvcallen/paramrf#352 all report x₀ returned with success=True via RELATIVE REDUCTION after a non-finite trial point. tensor4all/tenferro-sci-rs#41 documents that `lnsrlb` accepts `dcsrch` warnings as `NEW_X`.
- **Original code history:** versions 2.1 and 3.0 (2011). The authors' page describes no change in this area.

**Classification.** This is a known mechanism and symptom, with no upstream fix and no R report found. Do not claim novelty of the mechanism.

## 6. Patch (`lbfgsb_warning_status.diff` = `../u12.patch`, v3; +24 lines in `mainlb`; against trunk r91044, also applies to 4.6.2)

Right after `lnsrlb`, the patch acts only if all of the following hold:
- `info == 0` and `iback < 20` (the existing failure paths keep priority);
- `task == NEW_X` and `csave` starts with `WARN`;
- **f ≥ fold**, i.e. the line search obtained no decrease;
- **−gᵀd > factr·ε·max(|fold|, |f|, 1)**. Here −gᵀd = −gdold is the *first-order prediction* of the reduction for the full step α = 1. It is not a guaranteed or achievable reduction; it is used only as a scale-consistent gate, so that a stall whose predicted gain is already inside the user's tolerance still ends as before;
- **the projected-gradient test fails at the evaluated point** (sbgnrm > pgtol). This keeps PGTOL its priority, as in the unpatched `L777` order.

In that case it stops with `task = csave`, which `optim()` returns as **convergence 51** with the `dcsrch` message. x, f and g stay at the evaluated point. Only if f > fold is the previous iterate restored; that never happened in any run here. Before the branch is taken the code is unchanged, so runs that never meet these conditions follow the original path. The patch makes no general claim about trajectories beyond the tests in §7.

History is kept in `../history/`:
- **v1** (`info = −8`). Rejected: `−8` already means "triangular system is singular", and v1 changes trajectories (39 status and 16 parameter changes in the 288-run harness).
- **v2**, the status-only version without PGTOL priority. Superseded by v3.

## 7. Validation (real `optim()`, R-devel r91044, v3 patched vs unpatched)

- **Reproducer:** convergence 0 becomes 51 with "WARNING: ROUNDING ERRORS PREVENT PROGRESS"; par = 0.5 and counts (3, 3) are unchanged. `regression_test.R` fails on the unpatched build and passes on v3 (`evidence/`).
- **Battery** (`battery_optim.R`, deterministic; 296 runs: 12 Moré–Garbow–Hillstrom problems plus `flb` from `?optim`; bounds none, inactive or active; exact complex-step gradient or `optim`'s finite-difference gradient; factr ∈ {10⁷, 10², 1, 0}; pgtol = 0):
  - R 4.6.2 and unpatched R-devel are identical in all 296 runs.
  - With v3, par, value and counts are identical in **296/296** runs. The 35 status changes are all 0 → 51, **none at factr = 10⁷**, and the exact-gradient ones occur only at factr = 0.
  - One changed run had been reported as converged 3.21 above the best value found.
  - The PGTOL-priority branch was *not exercised*: pgtol is 0, so in these runs sbgnrm ≤ pgtol only at exact stationarity. It is verified by code inspection only.
- **Portability of the trigger** (instrumented harness, GCC/x86-64): `-O0`, `-O3 -ffp-contract=fast -mfma -march=native` and `-O2 -ffloat-store` all give 0 before the patch and 51 after. The exact cancellation p = 0 in `dcstep` was **not tested on other architectures or compilers** (aarch64, clang/macOS, Windows). The regression test asserts exact values, so R Core should confirm it on their check platforms.
- **Full test suite:** `make check` (v2) and `make check-devel` (v2 and v3) on the patched build: see `evidence/check_summary.txt`. **No unpatched full-suite baseline was run.** The NOTEs and the single locale-dependent failure are attributed to the environment by their content (none of their diff lines mentions optim or BFGS), not by comparison against a baseline.

## 8. Behaviour change to disclose to R Core

Runs that ended only through a no-decrease line-search warning, at tight factr (≤ 100 or 0) and failing the PGTOL test, now return 51 instead of 0, with an accurate message. In the battery the returned point and counts did not change.

## 9. Upstream channel

R Bugzilla (bugs.r-project.org). Filing requires membership (email bug-report-request@r-project.org from the login address). Before filing:
- check trunk `doc/NEWS.Rd`;
- search Bugzilla manually;
- regenerate the diff with `svn diff` on a fresh trunk checkout and re-run `make check-devel`;
- disclose AI assistance (§10).

R-devel discussion is optional for bugs. SciPy shares the mechanism; no SciPy issue is filed here.

## 10. AI assistance

**Maintainer's attribution statement:** Grok contributed the initial source-level hypothesis identifying the L-BFGS-B line-search warning-to-convergence mechanism. ChatGPT developed the independent finite-valued counterexample, reproduced the SciPy behavior and audited the source transition. Claude performed R reproductions, patch development, regression testing and submission preparation.

**What the repository records show:**
- Commit 8d90dbc carries `Claude-Session` trailers.
- The U12 register records an independent ChatGPT reproduction in SciPy 1.17.0.
- This session's Claude work: R 4.6.2 and R-devel builds, patch v2 and v3, the batteries and the check runs.

The repository does not record Grok's work or ChatGPT's authorship of the counterexample. Those two points rest on the maintainer's statement above.

All numerical claims come from executed runs whose outputs are in `evidence/`.

Patched file sha256 (r91044 + v3 diff): b4ddfa5f…69e1.

## Files

`reproducer.R` · `regression_test.R` (for `tests/reg-tests-1e.R`) · `lbfgsb_warning_status.diff` · `battery_optim.R` · `scipy_reproducer.py` · `BUGZILLA_REPORT.txt` · `evidence/` (raw outputs).

## Independent readiness amendment (2026-12-09; controls earlier readiness wording)

See ../../readiness/SUBMISSION_PACKET.md for the source audit and exact CI adjudication.
The later pgtol_v3_output.txt stationary/bound-optimal START tests pass but exit before
the new L666 inner branch; they do not close its branch-coverage gap.
A focused synthetic exact-v3/projgr check has been prepared (GCC/clang); it remains
PENDING until its automatic CI artifact exists. It is not a real-optim or full-R build.
The v3 patch and all archived 296-run/full-suite outputs are unchanged.

Submission readiness remains conditional on disclosure of the missing unpatched full-suite
baseline, limited natural-trigger portability, manual Bugzilla duplicate clearance and
fresh-trunk diff applicability. A successful check command with a FAILED item is not an
all-tests-pass claim. Scale-gated v3 is not a general false-convergence or optimality guarantee.
"No new iterate" in the patch comment means no accepted decrease; equal objective values do
not prove equal parameter vectors. Source inspection independently confirms the warning
mechanism still exists in current trunk blob a1e53127128b21451273a4f15de7c8d3e2c3e20d.

This Codex pass reused all successful results, packaged pending targeted checks and
qualified the submission claims. Existing Grok/ChatGPT authorship allocations remain
maintainer attestations where repository provenance does not independently establish them.
No report was sent. No claim of first discovery or exhaustive duplicate search is made.
