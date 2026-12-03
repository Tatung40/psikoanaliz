# Producer lifecycle recovery

Baseline: `f96edeff92da43b469493c528234afe47e76df88`. Policy D and every scientific calculation/gate remain unchanged.

## Reproduced defect

A real `PythonMirtResult` absent from a historical recorder causes the real
`core.irt_binary_methods.person_scores` call to return scores while recording
`PythonMirtResult: no faithful public serialization`. Its DataFrame has no
producer reference. The old person cache subsequently returns this same orphan
DataFrame and copies that old error even after the genuine calibration producer
has been restored. The manifest stays UNSUPPORTED.
Run [47044263971](https://github.com/Tatung40/psikoanaliz/actions/runs/47044263971)
records the exact object identities, missing reference and recovered fit path.
This is a controlled orphan-cache reproduction; the original live first-click
omission has **not** been reproduced.

## Correction

`core.reproducible.restore_cached_producer` restores only an actual recorded call
chain and checks the mutable-result snapshot. A missing/edited producer causes
only person postprocessing to rerun with the existing fit. Historical errors are
not copied; genuine current errors remain blocking. The person-cache key also
includes actual fit identity, preventing a new fit with identical settings from
borrowing old scores. No opaque serialization, fabricated calls, nested recording,
item recalibration or changes to estimators/defaults are introduced.

## Actual acceptance evidence

* Nine cold production-page combinations succeeded with empty recorder errors:
  2PL ML + WLE/MAP/MLE/EAPsum; 1PL/2PL MAP + EAP; GRM ML + MAP;
  actual B14 PCM + WLE; actual MIRT 2PL fit/report.
* Real Chromium: actual first calculation with 2PL ML + WLE, then MLE switching;
  DOCX, CSV, XLSX, scripts and reproducibility ZIP downloaded; offline replay
  succeeded. One server calibration, none on person switching.
  [47043694994](https://github.com/Tatung40/psikoanaliz/actions/runs/47043694994).
* Eight post-fix cache/producer tests passed in 1.65 seconds at `d4688f2e800fb41f9be33de2f27987ea71159389`
  ([47045367102](https://github.com/Tatung40/psikoanaliz/actions/runs/47045367102)).
  An expanded fixed/common-a 1PL, 2PL, 3PL and 4PL conditional-scoring matrix
  is included in the focused PR check. Frozen native coefficients are test
  dependencies, not a new calibration or scientific certificate.
* Genuine absent producers and current errors still block script export.
  Mutated scores are regenerated. Historical failed records remain intact.
* Live URL readiness timed out after 180 seconds before upload; its deployed
  revision and exact original trigger remain **NOT VERIFIED**.
* Baseline main has an independent failure in
  `tests/test_dif_policy_d.py:31` (obsolete visible notice expectation after
  zero-theory presentation); 2381 passed / 39 skipped / 1 failed.
  DIF source/tests are left untouched to preserve concurrent ownership.

No R experiments, Monte Carlo or new scientific calibration campaign.
This PR cannot claim a globally verified live first-run repair until deployment
and required exact-head checks are verified.

## Reproduction

The focused lifecycle workflow runs only `tests/test_producer_lifecycle.py`
and the targeted binary-method browser. Existing mandatory workflows and
`tests/pr_suite.txt` are unchanged. Both canonical generators are run before
the final PR snapshot. Diagnostic runs and their immutable source commits
preserve the original failures in addition to `EVIDENCE.json`.

## Cross-history producer identity

The same fitted object can enter the current recorder through the latest page
history while a cached person table comes from an older history. Dependency
remapping now reuses the actual identical, already-recorded object and validates
both mutable snapshots. It never deduplicates calls merely because arguments or
numerical values match. The focused check prospectively runs the same WLE → MAP
→ cached WLE sequence on the original code and this code, then checks that
distinct genuine fits remain distinct. The browser also requires exactly one
calibration producer in the downloaded replay recipe.
