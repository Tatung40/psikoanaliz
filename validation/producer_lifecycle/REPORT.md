# Permanent producer lifecycle recovery

Baseline main: `f96edeff92da43b469493c528234afe47e76df88`. No estimator, prior, bound, numerical tolerance, certificate, scientific evidence, inference gate, app navigation or presentation-policy source is changed.

## Proven mechanism

A genuine `fit_python_mirt` call completes in recorder A and its `PythonMirtResult` is cached. Streamlit can rerun before page-end history publication. Recorder B then sees that real cached object without A's producer. Actual Chromium traces identify `comparison_context` and `build_report` receiving the unreferenced `PythonMirtResult`, and `library_itemfit` receiving its unreferenced native `FitResult`. Wrapper/ContextVar identities match: this is not an assumed stale-module explanation.

The report freshness guard independently rejected imported first calculations when there was no previous Word history. Default EAP accidentally masked this because its derived scorer was classified as a primary calculation; alternative scorers correctly were not. A later pre-analysis example-picker event also polluted a live widget dictionary after interruption. These failures are preserved in EVIDENCE.json and immutable diagnostic runs.

## Shared correction

* Publish the actual recorder to its own session's page-history dictionary immediately after successful producer registration, before the result reaches the UI cache. The sink does not invoke a Streamlit yield point.
* Retain genuine dependencies through unfinished recorder chains. Freeze calibration input context **before** executing the actual call.
* Authorize a resumed first report only from that real primary producer, with matching page, exact data fingerprint and calibration-time widget values. Current convergence, serialization, stale-input and content-cache guards remain.
* Classify EAP as derived scoring, not another item calibration.
* Restore only real, snapshot-checked cached producers. Re-score orphaned/edited person tables with the existing fit, retain genuine current errors and never copy obsolete errors.
* Reuse actual identical dependencies across histories, not equal-argument calls. WLE → MAP → cached WLE changes replay fit counts from [1,1,2] to [1,1,1]; distinct fits remain distinct.
* Bind person/report bundles to actual fit identity; retire superseded score caches. Preserve the original report-key shape for existing callers, with fit identity stored separately. Numerical algorithms and person-method defaults are untouched.
* When importing a real producer recipe, retain its genuine, still-valid recorded parent paths as well. A display-only cache handoff must not lose `PythonMirtResult`, `.fit` or `.fit.model`. Original child snapshots are checked, not refreshed from edited values.

Existing dataclass field paths `.fit` and `.fit.model` remain replay-resolvable. No arbitrary model internals, pickle, invented calls or references are serialized.

## Actual acceptance

[Run 47055687383](https://github.com/Tatung40/psikoanaliz/actions/runs/47055687383), source `e6d1d61c7931163976d4a4e6f311dbaa81c8eab0`:

**46 passed in 130.19 seconds**, including:
- Fixed/common-a 1PL, 2PL, 3PL and 4PL conditional scoring cache contracts.
- First-click interrupted 2PL ML × EAP/MAP/MLE/WLE/EAPsum.
- Fixed/common-a 1PL MAP + EAP, 2PL MAP + EAP.
- 4PL ML production refinement + WLE.
- Actual B14 PCM + WLE and MIRT 2PL calibration/report handoff.
- Actual recipe execution, genuine-error refusal, data/model/order invalidation, session-scoped cache behavior, distinct-fit preservation and the unchanged graphic-selection/DOCX-byte-identity regression.

Real Chromium passes FIRST-click 2PL ML + WLE, all five person methods, CSV/XLSX/report ZIP/DOCX, selected-method report tables, item MAP controls and actual analysis-script replay. Person-method switching performs no item fit lookup. There are two explicit server item actions (initial ML and requested MAP), not two fits per calculation.

The offline ZIP runs in a **fresh Python subprocess**, imports calculation APIs from its extracted runtime and executes exactly one immutable native dependency lookup. Replayed scores match the downloaded WLE scores under the existing 1e-12 export contract. This verifies software delivery, not a new scientific certificate.

No new R experiment or Monte Carlo campaign. Native PCM/MIRT/Word software acceptance fits are reported separately from scientific validation.

## Final compatibility checks

The display-only handoff failed at `9731446` in [run 47060598610](https://github.com/Tatung40/psikoanaliz/actions/runs/47060598610): the genuine fit recipe was present, but the actual `PythonMirtResult` parent was absent from references. [Run 47061469011](https://github.com/Tatung40/psikoanaliz/actions/runs/47061469011), source `d55c15b1703c6b353ce461c35d9530631be741a8`, passes both the opaque-parent handoff and edited-child-snapshot refusal tests: **2 passed in 1.75 seconds**, one archived fit lookup and no repeated calibration.

[Run 47059434838](https://github.com/Tatung40/psikoanaliz/actions/runs/47059434838) passes the two unchanged existing 3PL/4PL UI/export regressions plus the new report/fit-identity check: **3 passed in 43.37 seconds**. The canonical generators also run on the final computational source; both generated files are byte-identical to baseline, and freshness passes.

The earlier 46-test/Chromium result above is retained as scoped prior evidence. The complete current-head lifecycle check (including the two additional tests), existing mandatory CI and current-head browser replay must pass before this PR can merge.

## Outstanding environment/CI limits

Live Streamlit readiness timed out after 180 seconds before upload; deployed revision and live post-deploy behavior remain NOT VERIFIED.

Baseline main has an independent `tests/test_dif_policy_d.py:31` generic-notice expectation failure after zero-theory cleanup: 2381 passed / 39 skipped / 1 failed. DIF and concurrent PR252 presentation files remain untouched. Required exact-PR-head CI must pass before merge.

Both canonical generators are executed before the final PR snapshot. `tests/pr_suite.txt` is unchanged; the new lifecycle tests run in their dedicated scoped PR check. Existing mandatory workflows and scientific acceptance criteria are unchanged.
