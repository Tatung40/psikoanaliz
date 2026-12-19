# Protocol v3 execution record

- **Workflow run:** Joint DIF recovery v3, run 50538772033, source commit 24f6ecb.
- **Environment:** Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, Python mirt 1.2.0, pandas 3.1.2, R 4.6.1, mirt 1.48. Versions and baseline hashes were asserted before any fit.
- **3PL and NRM:** complete job outputs decoded from the job log.
- **4PL:** the log line carrying the archive was truncated. The archived evidence is the full per-row table and summary printed by the evaluator, plus the fit log. Coefficients are not archived for this run.
- **RSM:** this run used an R reference with a step-link defect: R had 30 parameters against Python's 18. That result is superseded by the corrected run recorded in `RSM/`; the defective run is kept here as an observation only.

## Governing protocol for this run

The run executed the protocol committed at ca95c6a (`RECOVERY_PROTOCOL_V3.json`, sha256 309b9b9e7bf51324784ba0333757fc94dd863808e6e7f5dd98842bfd51d7ff37), with the code at 24f6ecb.

A concurrent writer later replaced that file (6358b18) and archived an independent 3PL v3 run (2cd1c64). That run reproduces the same row-56 failure: KKT 3.048e-5, guessing parameter 4.375e-6.

Both texts carry the same numerical limits. Neither file is rewritten here.

## RSM (corrected)

Run 50544617971, source commit 7df3754, with the corrected cross-group step links. 12/12 rows pass; outputs are in `RSM/`.
