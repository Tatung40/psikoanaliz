# MIRT–R Phase 1: six new confirmatory comparisons

## Decision

All six independently calibrated models passed the existing registered numerical gates on the prospective, complete-data, 2D between-item fixtures. This is scoped numerical implementation evidence, not inferential certification. MAP, full posterior covariance and summed test information are measured, with no new acceptance thresholds or certification assigned. R person-MAP optimizers did not all report convergence; Python's person-MAP API does not expose convergence. Their close numerical values are not promoted to verified person-MAP solutions.

## Provenance and reproducibility

- Baseline main: `c1b2ebced1974b9f3bebb5db779551ade84f2a09`.
- Prospective protocol commit: `0ca28bb3746e8348ac440210670556729e8561cb`; original protocol and criteria hashes are retained in EVIDENCE.json.
- Actual independent fit run: https://github.com/Tatung40/psikoanaliz/actions/runs/46639368436 at `3d32e62c34f4b0e3d7ca6c16039843a6c306d743`.
- Cache-only corrected comparison: https://github.com/Tatung40/psikoanaliz/actions/runs/46641593736 at `fa1701026f470f25a541fba9082ff62b0c70fd3c`; **zero new calibrations**.
- Actual versions: Python 3.11.18, Python mirt 1.2.0, NumPy 2.4.6; R 4.6.1 and official R mirt 1.48.
- Exactly 6 Python + 6 R calibration attempts, all completed and converged. One R process; bounded overlap with one Python worker, one BLAS thread per engine.
- The initial R-seed precheck failure had zero calibration attempts and is retained in FAILED_PRECHECK_1.json and run 46638613618. Large Python DGP seeds were unchanged; only R's integer RNG seed representation was mapped prospectively before fitting.
- The original comparison report, including binary-loader tracebacks, remains in EVIDENCE.json under `original_execution_report.json`.
- Full immutable run artifact ID 15483993423 (ZIP SHA-256 `fdddfae3e92497a698de549aea5310a89c51fa698f8da98feb4cb44f7cb08f2a`) retains all 500-person EAP/MAP/posterior-covariance rows, probabilities, information, native arrays, R logs and sessionInfo. GitHub retention is 90 days: download it before expiry for long-term full-output preservation.
- EVIDENCE.json permanently embeds reusable native fitted models, R coefficients/constraints, fixture responses/IDs/truth, settings, metadata, all summary checks and the complete text-file hash manifest. Large score/curve rows are explicitly external, not claimed to be embedded.
- Reproduce from the cached complete artifact without refitting: download/extract it as `cached-campaign/`, then run `PYTHONPATH=. python validation/mirt_cfa_phase1/inspect_archive.py`. This recomputes comparisons and cross-scores cached R coefficients only.
- Integrity-only PR command: `python -m validation.mirt_cfa_phase1.runner --audit validation/mirt_cfa_phase1/EVIDENCE.json`.

## Fixtures and matched estimands

Three deterministic fixtures, N=500 each, correlated 2D standard-normal latent variables (true correlation .2), pure confirmatory items, at least five pure items per dimension, no missing cells, all categories observed:
- Binary J=15, seed 20261201011, shared by Rasch and M2PL; response codes 0/1.
- Ordinal J=15/C=5, seed 20261201012, generated from PCM and shared by MGRM/MPCM/MGPCM. Production 1–5 is explicitly encoded to 0–4; using the same data does not assert GRM and PCM are the same model.
- Nominal J=10/C=4, seed 20261201013, labels A/B/C/D mapped to reference category 0 and unordered alternatives. Category codes have no ordinal meaning.

Both engines use D=1, ML without item priors, fixed latent means 0 and marginal variances 1, one estimated correlation, tensor GH15×15, matching starts and physical bounds. Rasch is the actual production fixed-unit-loading/unit-latent-variance profile; its R reference uses fixed-unit 2PL loadings, not R's differently scaled free-variance Rasch convenience specification. PCM has unit loadings; unrestricted nominal category slope matrices use the existing verified R matrix-score representation and reference-category identification. Bounds and ordered GRM threshold gaps are checked in the reference, and free native boundary records are retained (no active boundaries in these solutions).

For pure items only, difficulty is defined on the assigned axis. No universal multidimensional scalar difficulty or nominal threshold interpretation is invented. NRM information uses independently checked two-step numerical Fisher information from actual R probabilities; the other references use R mirt information matrices.

## End-to-end results

Maximum absolute differences over all relevant coordinates, probability/information grid points, and **all 500 persons per model**. LL is Python minus R on identical integration nodes/masses. MAP is descriptive, unverified as noted above.

| Model | R/Python convergence | Parameter max Δ | EAP max Δ | MAP max Δ (measured) | SD max Δ | Probability max Δ | IIF max Δ | Common LL Δ | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Rasch | true / true | 6.0357e-6 | 2.6649e-5 | 2.4828e-5 | 2.7811e-6 | 1.5073e-6 | 5.7633e-7 | -6.6017e-8 | PASS (registered outputs) |
| 2PL | true / true | 2.9606e-5 | 3.1199e-5 | 2.8902e-5 | 2.5516e-6 | 5.8328e-6 | 1.8228e-5 | -5.7752e-8 | PASS (registered outputs) |
| GRM | true / true | 6.9212e-5 | 5.5996e-5 | 4.7005e-5 | 2.1848e-5 | 2.8441e-5 | 4.8266e-5 | -4.9908e-7 | PASS (registered outputs) |
| PCM | true / true | 3.9634e-5 | 3.6728e-5 | 2.7546e-5 | 1.2735e-5 | 1.1568e-5 | 1.4136e-5 | -3.0079e-7 | PASS (registered outputs) |
| GPCM | true / true | 5.5355e-5 | 4.6198e-5 | 4.1179e-5 | 1.7964e-5 | 2.2235e-5 | 3.8788e-5 | -3.4465e-7 | PASS (registered outputs) |
| NRM | true / true | 2.8888e-5 | 2.4122e-5 | 2.4262e-5 | 2.8251e-6 | 7.2840e-6 | 1.2332e-5 | -9.2759e-9 | PASS (registered outputs) |

Registered criteria unchanged from validation/mirt_stage1/criteria.json: calibration parameters/covariance/EAP/posterior SD/IIF ≤ .001; probabilities ≤ .0001; common-grid LL ≤ .001; each native versus common LL ≤ 1e-6. Fixture thresholds are numerical reproducibility gates, not SE/CI coverage evidence.

## Fixed-parameter and separate outputs

All six fixed-parameter, no-calibration preflights passed before either engine was allowed to calibrate. Maximum fixed probability Δ=7.7716e-16, IIF Δ=8.2577e-12, EAP Δ=1.0214e-14, SD Δ=8.6597e-15. Fixed covariance differences are zero. Cross-scoring independently fitted R coefficients in Python gives all-person EAP Δ≤1.1546e-14; this is separate from end-to-end calibration agreement.

Full posterior covariance end-to-end max Δ=1.3207e-5; summed test information max Δ=2.5254e-4. These and MAP are measured without retrospective tolerances or certification. No item-parameter SE/CI, p-value, coverage or global-fit certificate is created.

## Likelihood, parameter counts and AIC/BIC

Free counts include one latent correlation; latent means/variances and structural zeros are fixed. Native AIC=-2LL+2k and BIC=-2LL+log(500)k identities were checked separately. R/Python counts match exactly.

| Model | k | AIC Python−R | BIC Python−R | Python iterations | R iterations |
|---|---:|---:|---:|---:|---:|
| Rasch | 16 | 1.3203e-7 | 1.3203e-7 | 24 | 35 |
| 2PL | 31 | 1.1551e-7 | 1.1550e-7 | 27 | 41 |
| GRM | 76 | 9.9817e-7 | 9.9815e-7 | 71 | 99 |
| PCM | 61 | 6.0160e-7 | 6.0156e-7 | 70 | 112 |
| GPCM | 76 | 6.8930e-7 | 6.8929e-7 | 72 | 111 |
| NRM | 61 | 1.8521e-8 | 1.8574e-8 | 80 | 88 |

AIC/BIC differences are reported from the comparable ML fits, without inventing an independent acceptance tolerance.

## Diagnosis and minimal corrections

1. Before any fits, R rejected a seed outside its integer range. R-only seed normalization preserved the fixtures, all starts, constraints and thresholds.
2. All 12 independent calibrations then completed. Binary comparisons failed only while loading saved R intercepts for cross-scoring: R's one-column parameter table had shape (15,1), whereas the native binary API requires (15,). A model-specific validation mapping now preserves binary vectors and nominal category matrices. All original evidence was retained; the fix reran no calibrations.
3. No demonstrated production estimation defect was found. No production estimator, UI, registry, frozen hash, DIF source or inference gate was changed. Concurrent DIF PR #239 is preserved in the final branch.

## Validation and limitations

13 targeted no-fit tests passed in the cache-only run, including real public FitResult loading/scoring for Rasch/2PL/NRM with fitting forbidden. PR adds this file to tests/pr_suite.txt. Mandatory current-head CI must still pass independently.

Six new fixture/model scopes support registered numerical outputs; **zero new inferential certificates** and no blanket model certification. No universal generalization to other N/J, dimensions, within-item structures, missingness, integration settings, MAP estimation, EFA or bifactor. GH15×15 establishes a matched numerical comparison, not universal integration accuracy. One calibration per model does not establish estimator bias, sampling uncertainty or interval coverage. Person MAP remains measured/unverified because not all R optimizer codes indicated convergence and the native API lacks those diagnostics.

No missing-data calibration, Monte Carlo campaign or previous valid experiment was repeated. Existing scientific certificates and negative evidence are unchanged. Phase 1 comparison execution is complete; unresolved person-MAP convergence and uncertified inferential scopes remain explicit.
