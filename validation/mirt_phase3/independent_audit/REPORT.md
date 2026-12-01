# Independent MIRT Phase 3 closure audit

Baseline: 769310870a577609eb2b2dfcda4ef6f3da9d1da9. Policy D applies.

## Decision
12 scoped numerical decisions are supported at their explicitly different bound domains: 10 historical accepted reports and 2 necessarily reconstructed missing Python caches. Four original failures remain WITHHELD. Zero new inferential certificates; no new production model/UI activation. See FINAL_MATRIX.md for all 16 cells.

The historical 12 PASS / 4 FAIL count is not a certificate for 16 common feasible regions. In particular, the accepted free-4PL 2D between case uses the old c≤.5,u≥.5 restriction; none of the newly widened joint-free 4PL cases is promoted.

## Confirmed defects and minimal corrections
1. SUMMARY.json was overwritten by selected runs and contained only the last two failures. Preserve its exact original in independent_audit/ORIGINAL_SUMMARY_7693108.json and regenerate the six-case derived summary from the unchanged per-case records. Stale in-progress narratives and missing scope entries are corrected.
2. The new runner discarded Python parameter vectors. The two successful new 3PL cases therefore could not be independently replayed. Prospective protocol c0383c7ff44a5477a8a815680aa4b0ff89e20516 authorized exactly one original-start Python reconstruction each, with existing cached R references. Both results and diagnostics were saved before comparison and are permanently frozen. No successful archived old calibration was repeated; no R fit or Monte Carlo was run. The runner now persists new vectors/diagnostics and reuses existing per-case reports instead of overwriting/refitting them.
3. Separate widened c/u boxes do not enforce the physical c<u requirement. The Python box optimizer throws on invalid proposals, while the R reference only checks final ordering. New pre-fit validation rejects unsupported overlapping joint-free boxes, invalid probability bounds and free bounds crossing a fixed counterpart. Existing tight-bound objective/starts/probabilities/information are unchanged and bitwise tested. This is a safety refusal, not an implementation of a coupled optimizer or a numerical fix for the four failed fits.
4. The runner previously called a successful R preflight process “OK” without comparing its numerical outputs. Future uncached runs now require the existing fixed-probability/information/prior gates before either calibration. The independent audit reevaluated all six saved preflights and actual R solutions without refitting: every mapping/common-objective gate passed.
5. The claim that a near-identical likelihood and a positive tangent Hessian exclude optimizer error was unsupported. Preserve the original diagnostic and replace that exclusive interpretation. Both slow/stagnating optimization and weak local curvature can contribute; no global-optimum or structural-identifiability claim is established.

## Protected-source governance
The existing MIRT ownership gate correctly rejected the changed configuration source at headf03c29f8. The original pin is retained; the existing SOURCE_AMENDMENTS mechanism now records a scoped configuration/safety amendment with an immutable baseline and exact calculation-kernel equivalence test. No physics, gradient, optimizer or EAP byte changed; no source-audit check or scientific tolerance was weakened. See SOURCE_AMENDMENT_IMPACT.md.

## Matched mathematical scope
Complete binary N400/J10 (2D) or J14 (3D), original retained 2PL fixtures, positive CFA with four pure items per axis and the recorded within-item cross-loadings. No new responses were generated. Fixed tensor GH15 gives 225/3375 nodes; mean0/unit variances and normalized-Cholesky eta∈[-3,3] match the actual R customGroup density. D=1, marginal ML, no item priors. Raw data and all registered criteria hashes match.
All six R preflight/solution probability, information, mass, covariance and native/common-LL checks passed. Maximum common-objective mismatch at the actual saved R points is below 5.1e-12. This proves pointwise objective agreement on valid solutions; it does NOT prove identical globally constrained feasible regions for widened joint-free 4PL.
Actual backend: existing SciPy component, not an invented native Python mirt 3PL/4PL API. Original R metadata records official mirt1.48 and R4.4.3; new Python cache execution records its actual version in EVIDENCE.json.

## Four failures: independent cached diagnostics
The standard unit-step gradient mapping is x−projection_box(x−gradient). This explicitly projects a proposed diagnostic step; no estimate/output is clipped. Strict-equality raw-bound scores and sqrt(eps) active-coordinate diagnostics are also preserved. One-ULP distances to a bound explain why raw outward scores of 5–10 are not free-coordinate stationarity scores.

| Profile | Gradient-mapping max | Coordinate | Tangent Hessian min eigenvalue | Unscaled condition | Two-step Hessian relative difference |
|---|---:|---|---:|---:|---:|
| free_c_3PL_3D_within | 2.083e-4 | c[13] | 3.434e-3 | 375149.0 | 4.729e-8 |
| free_4PL_2D_within | 1.935e-3 | u[8] | 7.965e-2 | 16081.9 | 1.274e-7 |
| free_4PL_3D_between | 1.312e-3 | u[13] | 4.692e-2 | 33016.3 | 9.820e-8 |
| free_4PL_3D_within | 6.133e-4 | c[11] | 2.260e-2 | 59769.8 | 6.523e-8 |

Analytical gradients pass the unchanged existing atol2e-6/rtol2e-5 derivative check at both prospectively amended 1e-5 and5e-6 steps. Coarse one-sided 1e-4/5e-5 truncation failures are preserved in FIRST_AUDIT.json; they were not erased or reclassified as PASS. Tangent Hessians are step-stable and positive in the retained free-coordinate subspaces; the condition numbers depend on parameter units and do not prove structural nonidentifiability.

- 3PL3D within: R actually stopped at3000, false convergence flag and exact last-pair max change3.919591e-7>1e-8. Parameter/probability gates also failed. Preserve failure; no repeat fit.
- 4PL2D within: reported calibration convergence does not imply the registered parameter/probability gates or exact stationarity. Δparameter=.00164246 and ΔP=.000365242 fail. Widened coupled-domain support is absent. Preserve failure.
- 4PL3D between: both reported convergence, but Δparameter=.00173110 fails despite passing P/LL gaps. R's last change is zero, consistent with stagnation; weak tangent curvature is observed, but an exclusive cause is not proved. Widened coupled domain is unsupported.
- 4PL3D within: R actually stopped at3000; exact last-pair max change4.859268e-7>1e-8. Δparameter=.00286091 and ΔP=.000226454 fail; widened coupled domain is unsupported.

## Recovered caches and limits
The two new 3PL caches pass parameters, item probabilities/IIF, latent covariance, all400-person common-grid EAP/posterior SD and native/common ML likelihood gates. Parameter counts and ML AIC/BIC identities match. Their new full parameter/diagnostic records are NOT portrayed as the unavailable original vectors. TIF/full posterior covariance differences are measured only, without retrospectively borrowing IIF tolerances. No native R fscores comparison, sampling-SE/CI coverage, population recovery or inference certificate is introduced.
Historical workflow heads match all three permanent report records: 40491591755 and40499970808 succeeded; mixed run40493446306 failed overall, and only its individually converged accepted cells are retained. The original raw workflow artifacts are no longer listed by the recorded runs; ten historical decisions can be checked from their permanent reports/hashes but their entire raw fit replay was not repeated or falsely claimed.

## Execution and reproducibility
- Prospective protocol: c0383c7ff44a5477a8a815680aa4b0ff89e20516.
- Actual two cache reconstructions + initial no-refit diagnostics: run46718549571, head2244bf332ed1dfbdc8ec3eb23398bf7a99f23109;56.4s for the audit/caches together.
- Final corrected diagnostics: run46729289616, heada3f970cafe75e2b4d9915369ad6ab5ded16318a0; **zero new Python/R fits**. All41 targeted tests passed before execution.
- FIRST_AUDIT.json, CACHED_PYTHON_FITS.json, EVIDENCE.json, original R files and all original failures are retained. EVIDENCE.json is permanent and self-contained for new parameter/diagnostic/score outputs; it also verifies every original per-case file hash.
- Initial metadata and postprocessing code failures occurred before optimization and are retained. No threshold or historical result was changed.
- PR archive checks: python -m validation.mirt_phase3.independent_audit.audit --verify validation/mirt_phase3/independent_audit/EVIDENCE.json . ZERO fitting, no missing-cache fallback. REQUEST.json is unchanged by archival commits, so no campaign is relaunched.

## Integration gate
Phase2 branch mirt/phase2-3d is not integrated into main at this audit. Do not merge before Phase2 integration, synchronization and compatibility checks; see INTEGRATION.md. Current main9ef49f8 checks are green. The independent Phase3 PR remains draft while this external gate is pending. Unsupported scopes remain disabled regardless of CI color.

## Scientific references
Bibliographic details verified from primary publisher/author pages; see independent_audit/REFERENCES.md. Chalmers2012 DOI10.18637/jss.v048.i06; Bock&Aitkin1981 DOI10.1007/BF02293801; Reckase2009 DOI10.1007/978-0-387-89976-3. These references do not certify these fixtures or prove the exclusive cause of their numerical failures.

### Replay qualification
The four failed rows retain originally REPORTED Python convergence and cross-engine gaps: their original Python vectors were not archived, so these particular claims cannot be fully replayed. The saved R native convergence, probabilities, likelihood and geometry were independently verified. Withholding does not depend on pretending those Python vectors are available. Historical accepted rows are record/hash/workflow verified, not a new raw-fit replay. No broader R-default feasible region is certified; decisions use actual configured bounds only.

## Phase 2 integration update
PR #242 merged at 9cc43c14024c56e7fc8bdc4240fc87a4646f4319. Its exact file blobs are preserved and both PR-suite entries combined; INTEGRATION_STATUS.json and the focused Phase2/Phase3 test contract verify compatibility without recalibration. The earlier integration status above and in frozen EVIDENCE.json is an execution-time snapshot, not a current merge claim. Exact-head CI and post-merge main CI remain required.
