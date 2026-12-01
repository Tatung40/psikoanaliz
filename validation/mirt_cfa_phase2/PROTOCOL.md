# Prospective MIRT–R CFA Phase 2 protocol (3D synthetic + real data)

Policy D; baseline main 9ef49f83ef18fb1c855e8c5efef60163b745e6ba. Registered before any Phase 2 fixture, dimensionality analysis or calibration result. Numerical reproducibility only; no item SE/CI, coverage, global-fit or inferential certificate. Phase 1 (2D) is not repeated.

## Reused, unchanged

Phase 1 estimands, identification, matched starts, bounds, optimizers, R reference (`validation/mirt_cfa_phase1/reference.R`, its `covariance_mode="full"` path), production `core.irt_multidim.fit`, criteria `validation/mirt_stage1/criteria.json` (fixed P 1e-10, information 1e-8, prior mass 1e-12; calibrated parameters/covariance/EAP/posterior SD/IIF .001, P .0001, common LL .001, native/common LL 1e-6). MAP, full posterior covariance, TIF and AIC/BIC: MEASURED / NOT CERTIFIED. No threshold is changed after results. Fixed-parameter preflight must pass before any calibration. Exactly one calibration per model and engine; no automatic retries, cross-engine starts, priors or forced convergence. Every failure is retained.

## A. Synthetic 3D fixtures (deterministic, generated once)

Between-item Q=3, full latent correlation matrix estimated (three correlations; means 0, unit variances). True correlations: r12=.30, r13=.20, r23=.25. N=350 complete persons.
- Binary J=15 (5 pure items/axis), seed 20261201021; DGP unit slopes, intercepts linspace(-.8,.8,15). Shared by Rasch (production unit-loading/unit-variance profile) and M2PL.
- Ordinal J=15/C=5 (5/axis), seed 20261201022; native PCM DGP, unit slopes, steps [-1.2,-.4,.4,1.2]+.3 sin(item). Shared by MGRM/MPCM/MGPCM.
- Nominal J=12/C=4 (4/axis), seed 20261201023; Phase 1 nominal DGP. Reference category 0.
Every category must be observed; otherwise the fixture fails and is reported (seed never replaced). Integration: tensor GH15 per dimension (3375 nodes), production limits unchanged. Controls: max_iter 1000/tol 1e-7; NRM 3000/1e-9.

## B. Real data (raw data never committed; only hashes, aggregates and anonymous row indices)

Missing responses: complete cases on the analysed items only, reported explicitly (listwise; no imputation). Category codes 1–5 → 0–4. Production refusals (absent category, <3 pure items per axis, quadrature/memory limits) are never bypassed.

**M255.sav** (ITEM13–ITEM24, 5 categories). Candidate 3F: F1 13–17, F2 18–22, F3 23–24. F3 has two indicators; the production identification safeguard (≥3 pure items per axis) refuses it → recorded as NOT EXECUTED (safeguard), not weakened. Pre-declared defensible confirmatory alternative: the candidate with F3 removed, i.e. 2F CFA F1 13–17, F2 18–22 (correlated). Polychoric parallel analysis and oblimin EFA on ITEM13–24 are reported as dimensionality evidence only; they do not alter this structure.

**Nihai.sav** (19 analitik items). No verified published item-to-factor mapping was found; any structure is EXPLORATORY-DERIVED and is labelled so (numerical engine equivalence only, no confirmatory validity claim). Rule fixed now: polychoric correlations; number of factors k = psych::fa.parallel(fa="fa", cor="poly") suggestion; minres EFA with oblimin; each item assigned to its largest |loading| factor if that loading ≥ .30 and no other |loading| ≥ .30, otherwise excluded; if any factor has <3 assigned items, k is reduced by one and the rule repeated. k=1 → MIRT comparison NOT APPLICABLE (production MIRT needs 2–5 axes). 2 factors → pair correlation; 3–5 → full correlation.

Real-data models: MGRM, MPCM, MGPCM on each retained structure, GH15 per axis (if over the production node/memory limits, the largest admissible per-axis GH count is used and recorded before fitting). Same outputs and gates as A.

## Runtime and evidence

Local execution: Python mirt 1.2.0 production path; independent R 4.3.3 + mirt 1.48 (nloptr built from the CRAN source mirror; versions and sessionInfo archived). Phase 1 used R 4.6.1 on CI; the R version difference is recorded. Synthetic fixtures, settings, fitted parameters, summaries and hashes are archived in the repository; real-data artifacts are restricted to hashes, settings, parameters and aggregate discrepancies (no raw responses or person rows).

Statuses: PASS (registered numerical outputs only), FAIL, NOT COMPARABLE, NOT EXECUTED, NOT APPLICABLE.
