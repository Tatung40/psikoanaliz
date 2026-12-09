# Independent post-Claude audit

Baseline: aaf326e3f6f53f4cbfcde6665f08c78685231292 (last verified Codex production checkpoint, PR271).
Audited main: 78ca3cfd46a9f3a39cd9c11ed4aa834dabf22ed5. Seven intervening commits, PR272–278.
Unchanged validated implementations are excluded. Archived R runs and successful CI are reused; no research refits, R reruns or Monte Carlo.

## Findings and corrections

1. Partial 4PL MAP enabled observed_EAP to fall through to the 2PL proof. The existing production test called scoring but never checked its eligibility or values. Withhold unvalidated partial 4PL person EAP/SD; add a no-scoring regression and assert withheld values in the real production contract. The independent 48-coordinate posterior-curvature proof remains valid.
2. Conditional-inference classification conflated five RSM MAP/EAPsum posterior uncertainty rows with frequentist sampling SE, and asserted numerical prerequisites for failed partial MNRM3D. Correct six rows B→C, A/B/C=3/44/54; preserve all 101 canonical inferential statuses. MLE asymptotic qualifications remain conditional and unconfirmed for finite-sample coverage.
3. Binary qualified-interval admission iterated over supplied evidence blocks without checking completeness. A missing estimator/block could pass silently. Require the exact ten registered blocks and all five original gates; mutation test deletes one block.
4. Broad research artifact globs included R diagnostics containing person masks, CONFIG, response files or raw logs. Replace six workflow uploads with explicit item/aggregate JSON lists; remove raw-log tail publication. Historical records remain historical; no artifact is re-uploaded or research retriggered. The old LINK3PL raw artifact is still used by its already registered production contract, without new publication of its input rows.
5. MNRM3D diagnosis extrapolated three local conditional profile values into nonexistence of an interior solution and a guaranteed boundary result for other optimizers. Preserve the previous statement as history and limit the conclusion to actual local evidence and failed prerequisites.
6. Cache-free MAP3PL diagnostics said new_R_calibrations=1 despite the enclosing driver correctly recording zero. Correct this future emitted metadata field only. Existing raw evidence is not rewritten, and documented termcd1 function-criterion re-evaluation is not represented as a new solver return.

## Mechanism reconciliation

- PR272 MAP3PL: cache-free physical posterior score, exact archived Newton point, unchanged priors/no density Jacobian, full36 information and original R gates. Archived failures retained. Run48102189959: max SE discrepancy6.5273e-7, standardized covariance2.85894e-6, probability5.55112e-16. New cold calibration/root continuation counts remain zero for that verification.
- PR273/278 U1–U12: prior derivative signs, aliasing and L-BFGS-B status propagation checked against the recorded source/derivations and reproducers. U12 patch is a submission artifact, not a production solver patch; no report sent. v1/v2 failures, latest-version qualifications and lack of an unpatched full-suite baseline preserved.
- PR274: exact Louis observed-information kernel retains cross-item blocks and J-fold common-a prior. Independent scalar derivative regressions cover all three ML/MAP forms. Completed fixed-R5000 campaign is reused; post-interim amendment remains explicitly limited evidence, never prospective confirmation or original-parent promotion.
- PR275: full-form 3PL ML/HB/SL numerical parity, original boundaries, independent cohorts and full within-form covariance; new instance evidence is numerical only. Prior failed boundary pair retained. No CI/coverage certification inferred.
- PR276: independent actual-mirt posterior, correct physical lognormal/Beta derivatives, full48 Louis information; independent scalar derivatives cover cross-item blocks. The new local-curvature route does not validate person scoring or Wald inference. Historical 4PL research failures remain unchanged.
- PR277: no production display was released. Six unsupported classification claims corrected before eligibility can be inferred from them.
- DIF and missing-data algorithms: no changed implementation in this range; existing withholding/undefined estimands retained. MIRT estimation likewise unchanged; new MNRM research failure remains a failure.
- UI/export/replay: existing actual production/export/replay evidence reused; changed EAP behavior receives a specific contract assertion. Binary scope declarations and amended-evidence warnings preserved; no visual redesign.
- CI: existing three mandatory latest-main runs48236466721/48236466626/48236466650 were actual SUCCESS. New audit tests use scalar objectives, mutation and no-call assertions, not flags alone. Research workflow triggers stay unchanged, with no dispatch/rerun.

## Inventory and scope

Exactly699 unique original cell IDs and stable IDs preserved. PR272–276 made13 numerical/runtime promotions (3MAP3PL+6link3PL+4MAP4PL); no new AVAILABLE AND VALIDATED or inferential promotion.
Current counts:310 validated,225 limited,4 numerical,38 runtime,101 inferential,13 undefined,8 not applicable.
Ten amended binary qualified records are separate/nonadditive (expanded57→67), not original-cell closure.
This repair changes no original inventory row or certificate. Global scientific closure remains NO.

## Verification

Decisive no-fit regressions: independent scalar gradients/Hessians, full covariance cross terms, nonstationary refusal, missing evidence-block rejection, unvalidated EAP no-call, all101 inference identities/categories, exact699 inventory equality and artifact allowlists.
Execution is GitHub Actions because the selected Cloud executor failed startup. PR CI and final main status are authoritative; no local execution is claimed.

## Actual first verification and additional repair

- Run48311868148/job148330864352:20 decisive regressions PASS in1.19s (artifact16290551068; zipSHA256 c5d30472f92b0bd3a839b82d3751516f29cfc1cd1f02efbfc2f2cf25da596005).
- Run48311867772/job148330863928:4PL production1FAIL/2PASS. Failure was an unchanged demand that a fresh software fit reproduce archived coefficients to1e-10; actual gap7.11164495599e-5. This was before the new withholding assertion. Do not interpret a refit discrepancy as fixed-center R covariance disagreement.
- Production now separately requires fresh physical parameter/objective agreement against the archived independent cold R calibration at the unchanged.001 gates plus actual runtime stationarity/PD/conditioning/interior/stability gates. Exact original archived Native item point is restored without fitting for the full48 R covariance comparison, retaining center1e-12, SE1e-5+.001|R|, standardized covariance.001. No R rerun or science repeat; this is a software contract correction.
- The same run exposed duplicate ZIP runtime source entries introduced by bundling core numerical kernels as both core modules and proof assets. Deduplicate archive entry paths at the central bundle writer, retaining exact bytes; add a ZIP uniqueness/source-equality regression. Existing fresh-process numerical replay remains required.
