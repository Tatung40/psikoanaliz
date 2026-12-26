# G-theory and rater extension

[Prospective checks](PROTOCOL.md) · [Observed values and hashes](RESULTS.json) · [Upstream discrepancies](../UPSTREAM_R_DEFECT_REGISTER.md)

These deterministic checks supplement the evidence at caa42f07a5d78812bc311a37784daabbf2e84f18. The source of the candidate formulas and examples was the owner's supplied technical report. The implementation uses a separate physical REML check and independent R calculations. The historical 699 decisions, archived failures, evidence whitelists and simulation coverage remain unchanged. In particular this does not reclassify h699:3ea945dd7bb655b2a7e4, h699:4f0db78d5331e1435112, h699:25bc2f18d4bcd90ac4d1, h699:9874e8c2293eae38cf31 or h699:fe0660b9d82a40bb67e2.

| Scope | Independent check and result | Reporting limit |
|---|---|---|
| R1–R4 | Equal discordance gives χ² = 0, p = 1 exactly as in base R. Tests cover no discordance, additive ratings, constant or tiny samples, mixed refusal, spreadsheet protection and both languages. | No test with zero discordance. No F, p or F interval for zero ICC error. |
| R5 | Four disconnected tables, effective df 2, 2, 3, 1. Largest absolute error 1.16e-14 or less versus component solves and irr Bhapkar. | Sample-dependent support, approximate p only. Type I error unknown. |
| R6–R7 | 22 irrCAC checks across ten methods including incomplete alpha. Maximum estimate, SE and interval endpoint differences 4.445e-6, 4.838e-6 and 0.000489 or less, within printed rounding. Kendall W labels its permutation p separately. | Unit sampling with fixed raters. SE and t limits stay outside the public whitelist. No coverage claim. |
| G1 | Zero i for p × i, zero p:i and i:r for p × i × r, zero p:r for p × (i:r). Dense base-R REML absolute likelihood error ≤2.246e-12, score and curvature discrepancy ≤1.336e-11, KKT per observation ≤2.845e-8. One-way G gap ≤1.04e-10. | Local constrained points only, no global claim. No boundary intervals. No recovery for structured cases or zero person variance. |
| G2–G3 | One and three raters versus irr ICC, maximum discrepancy ≤1.063e-8. Mean variance discrepancy ≤5.571e-14. | Single-level random facets apply to D targets only. Subtracting estimated mean variance adjusts the squared distance. The ratio need not be unbiased. |
| G4 | Balanced covariance discrepancy 9.969e-12, moment discrepancy 1.208e-12. **Masked matrix comparison failed** at 3.34931e-7 against 1e-8. Small composite errors cannot override this failure. | Experimental covariance only. Composite G and Phi stay hidden. |

For the disagreement graph, the margin covariance is a Laplacian. Its null space contains exactly one constant per component. A component sum of zero makes the margin contrast estimable. The runtime checks compare a merged reference-category representation with a spectral quadratic form. Bhapkar additionally requires full effective rank after subtracting dd′/N and uses the original N.

For unstructured REML, evaluate all physical variance derivatives after removing the intercept with the residual precision P. Each score is half the difference between y′P K P y and tr(P K). Sparse mixed-model solves give these traces and the complete observed free information. Strictly negative active scores, positive free curvature and the registered tolerances support a local solution. Original fit diagnostics remain available. Active set selection alone cannot reopen results. The historical restricted audit has priority.

## Reproduction

Use a fresh working directory, with the checkout on PYTHONPATH and D set to its absolute validation/gt_rater directory. Use the repository Python environment and R 4.6.1 with irr 0.85, irrCAC 1.4, psych 2.4.1, gtheory 0.1.2 and lme4 2.1-0. The local Windows run used these versions rather than the report's R 4.3.3. Some Windows binaries reported a later R patch build. The input files and package archives are hashed in RESULTS.json. CSV bytes can depend on platform line endings.

```sh
python "$D/support.py" && Rscript "$D/support.R"
python "$D/uncertainty.py" && Rscript "$D/uncertainty.R"
python "$D/face.py" && Rscript "$D/face.R" && python "$D/targets.py"
python "$D/multivariate.py" && Rscript "$D/multivariate.R"
Rscript "$D/upstream.R"
```

Retained exceptions and provenance

- The first independent multivariate script used an identity residual kernel across dimensions. Its invalid diagnostic remains in mv_reference_invalid_residual_kernel. The corrected R calculation at the same matrices pairs dimensions for the same person and item. See mv_event_reference. Neither the estimates nor the matrix comparison changed. The original numeric passed flags 1 and 0 represent true and false.
- The initial regular g3 output predates the mean-variance accessor and has an unused zero placeholder. Use dense[3].variance = 0.11645833586103292 from the independent check. The reproduction script requires the accessor. The cut fixtures used actual fitted variances for g0–g2 only.
- SOURCE_REVERSALS.json reconstructs both protected parent sources. The timing snapshot refers to its own historical commit. The new test digest is recorded separately in amended_sha256 to avoid attributing old timing to new code.
