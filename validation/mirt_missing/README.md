# Native MIRT observed-response support

Policy D applies. Prospective protocol: PROTOCOL.md; executed evidence: EVIDENCE.json (required before the missing-response production gate opens). No absent or failed evidence is treated as PASS.

Supported candidates: Rasch/unit-a 1PL, 2PL, GRM, PCM, GPCM and NRM; existing 2PL/GRM/GPCM exploratory structures only. Actual eligibility requires the exact family fixed-parameter R comparison and the registered missing-M2PL calibration pair. Numerical comparisons do not certify item SE/CI, p-values or missingness assumptions. Existing complete-data certification does not extend automatically.

NA is preserved as NaN at native estimator/scoring boundaries, while internal coded/export masks use -1, never a category, imputation or zero. Partial participants and original responses/IDs are retained; completely unanswered participants are excluded from calibration but retained in exports with person scores/covariance withheld. Entirely missing items and unobserved declared categories are refused. Missingness must be ignorable for the fitted observed-response likelihood; MCAR verification is restricted to the deterministic fixture.

SciPy M3PL/M4PL missing data remains deferred: likelihood, all gradient/count terms, scoring, effective N, independent finite-difference checks and R masked comparisons must be implemented together. No changes to that engine, bifactor, priors or inference gates.

Run the opt-in `MIRT Stage 1 independent R comparison` workflow with `run_missing_data_probe=true`. Final archival commits must not retain the `[MIRT-PROBE]` PR-title activation marker; no scientific fits are needed to inspect archived evidence. Targeted tests: `python -m pytest -q tests/test_mirt_missing.py`. The normal PR suite retains existing archive/integrity tests.

## Separate numerical scopes

| Output | Executed evidence | Claim |
|---|---|---|
| Fixed-parameter probabilities, information, EAP/SD and MAP diagnostics | Six native families plus 2PL/GRM/GPCM EFA, deterministic 2D masked fixtures | Fixed-parameter scoring/likelihood equivalence only |
| Estimated parameters, latent covariance, common-grid logLik and all-person EAP/SD | One independent M2PL pair: N400/J10, GH15, 200 missing cells (5% MCAR) | Calibration equivalence only for this registered M2PL fixture |
| Other families' missing-data calibration, item SE/CI/p, arbitrary missingness or dimensionality | No new independent calibration evidence | Not certified; no transfer from the M2PL pair |

The missing UI/export regression replays the archived converged R calibration through the library's public FitResult deserializer and real Python scoring, production preparation, UI and export code. The estimator is a cache boundary; real EM is forbidden in this test. Its purpose is software-contract verification, not a new R/Python calibration or certificate. A fully unanswered row is added without altering the observed-response likelihood, and its scores must be suppressed.
