# V5 R recovery (run 50654971034, exact SHA 54b54c45)

The preflight passed on the frozen protocol, the frozen reference manifest and all hashes. The decisive row 80 ran all six preregistered starts (S0–S5) and was then STOPPED. Rows 77, 93 and 102 were not run.

**Every scientific gate passed for row 80 (selected start S1):**
- KKT per person: R native 6.8e-8, Python native 7.2e-7, common GH201 1.3e-7 (R) and 7.2e-7 (Python).
- ΔlogLik 2.7e-6, latent 1.3e-4.
- λmin 0.418, condition 4.2e4, curvature stability 2.8e-6.
- Feasible.

**The failing gate is `mapping`:** the R fixed-point re-evaluation (v4_fit.R `mode=eval`, `TOL=NaN`) returns about −12706.6056 at every start. The evaluator returns −12701.30536.

**Why this is a defect in our verification code, not in the fit:**
- The evaluator reproduces R's own reported EM log-likelihoods to ≤ 4e-11 at all six starts.
- The offset is the same 5.300 even for S3 and S5, where polishing moved the log-likelihood by less than 1.3e-7.

The R eval path itself is therefore wrong (OUR_BUG); its root cause is unresolved. Under the protocol the row FAILS, and nothing was changed after the result.
