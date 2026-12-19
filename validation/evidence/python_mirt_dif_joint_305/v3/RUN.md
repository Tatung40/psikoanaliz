# Protocol v3 execution record

- **Workflow run:** Joint DIF recovery v3, run 50538772033, source commit 24f6ecb.
- **Environment:** Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, Python mirt 1.2.0, pandas 3.1.2, R 4.6.1, mirt 1.48. Versions and baseline hashes were asserted before any fit.
- **3PL and NRM:** complete job outputs decoded from the job log.
- **4PL:** the log line carrying the archive was truncated. The archived evidence is the full per-row table and summary printed by the evaluator, plus the fit log. Coefficients are not archived for this run.
- **RSM:** this run used an R reference with a step-link defect: R had 30 parameters against Python's 18. That result is superseded by the corrected run recorded in `RSM/`; the defective run is kept here as an observation only.
