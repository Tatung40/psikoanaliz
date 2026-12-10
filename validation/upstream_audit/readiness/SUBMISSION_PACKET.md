# Independent submission packet: U1–U5 and U12 only

No upstream contact, main/production edits, certificate changes or new scientific scope.
This directory is an internal draft, not evidence of submission or acceptance.
All original failures and patches remain in their original paths.

## Evidence hierarchy and exact latest CI adjudication

- U1/U2: run [48430351053](https://github.com/Tatung40/psikoanaliz/actions/runs/48430351053),
  job 148754978829, artifact 16345279005,
  digest sha256:da4847bc78704966d48df4190a1d56313d6777f11f179a1bc61c6921f920a70d.
  The log's READINESS JSON matches READINESS_v1_run48430351053.json.
  C++ U1 45-point comparison and installed patched U2 function-retention test/examples succeeded.
  The workflow caught U3/U4 errors and exited successfully: workflow success is NOT regression success.
- Latest completed run [48433185371](https://github.com/Tatung40/psikoanaliz/actions/runs/48433185371),
  job 148764966094, artifact 16349146490,
  digest sha256:7e75846bc5729ec3b01f040268a100c5963080b7651bb1802e2a6b1cd0eae39d.
  U3/U4 both errored at the patch stage: editing the S4 generic does not edit its
  SingleGroupClass method. Exact JSON is preserved in READINESS_v2_run48433185371.json.
  Neither proposed repair has a successful patched regression in that run.
- New checks run only U3/U4 fixed-parameter regressions, U5's untested patch, and U12's
  previously unexercised decision cases. No successful item fits or optimizer builds are repeated.
  CI must fail on assertion, compiler or execution errors. New outcomes are PENDING until actual artifacts exist.

## U1 — confirmed mirt prior-Hessian sign error; report-ready

For v>0, sigma>0,
h = (log(v)-mu-1)/(v^2 sigma^2) + 1/v^2.
The implementation subtracts instead of adding the log(v)-mu contribution.
The stationary point for a correct gradient is unchanged; optimizer trajectory and fitted MAP
SE impact must not be asserted unchanged/quantified without further evidence.
Archived installed R gradient/Hessian comparisons and extracted actual C++ d_priors
original-versus-patched grid independently agree with the derivation.
Original C++ Hessian max error 1687.55032994522; patched 2.06500772037543e-9;
gradient max error 8.21614776214119e-10. No full package rebuild/check claim.
Patch: submission/U1.patch (both implementations).
Minimal counterexample: ../mirt_lognormal_repro.R.
Packaged regression: submission/U1_regression.R, reuses the executed 45-point algorithm.
Current upstream blobs: R/utils.R 6b65eead1954ba5b09aee8a69c3adbfb32065377,
src/dpars.cpp 7e9dcaf40b5be3f31574045c38582dc163cd4944 (mirt main).
The domain clamp near zero is outside this sign-error claim.

## U2 — confirmed nleqslv callback aliasing; report-ready, patch candidate

The callback vector is reused and overwritten after callbacks return, violating retained R
value semantics. Caches can affect later function values; do NOT universally claim solver
iterates/termcd remain correct for stateful callbacks. The stateless archived fixture's
point/termcd were unchanged after the six-line patch.
Source 3.3.7 src/nleqslv.c blob 99c89416645137afd684dc50fbfd9f3ecf3eb9b5.
Patch submission/U2.patch is the exact fresh-vector strategy executed in run 48430351053.
The new vector is rooted in the persistent call before eval; no allocating operation occurs
between its allocation and SETCADR on the successful path.
Function-retention regression FALSE -> TRUE, termcd=1, x=(1,2), package examples successful.
No R CMD check, stress-GC or executed Jacobian-retention coverage claim.
Minimal counterexample ../nleqslv_alias_repro.R; submission/U2_regression.R includes
a Jacobian-retention extension, supplied but NOT yet executed. No rebuild repeated here.

## U3 — confirmed expected.info propagation omission; patched regression pending

The SingleGroupClass response.pattern recursion consumes the named formal but omits it
from its recursive fscores call; ... cannot carry it. Requested expected-information SE
silently becomes the observed default in this path.
Source R/fscores.internal.R blob 1ff42ae138b70197c4f57556f3f0a5cc320b011b.
Prior defect evidence: run 46998603333 and global_output_closure retained reports.
Patch submission/U3.patch forwards the argument at the identified recursion only.
verify_remaining.R changes the actual S4 method, restores it with on.exit,
uses fixed 3PL parameters (no estimation), compares against testinfo at identical theta,
requires an observable original failure and unchanged theta.
No passing result is claimed before the new CI artifact. No universal information claim.

## U4 — confirmed nominal endpoint-label shortcut error; patched regression pending

Nominal labels need not order category slopes. Uniform first/last labels therefore do not
generally imply infinite ML ability. The archived two finite interior maxima remain
in global_output_closure/NRM_EXTREME_MLE.json (run 47005751755).
Patch submission/U4.patch disables the ordinal shortcut when nominal items are present;
it does not certify every nominal optimizer return or handle all possible item classes.
verify_remaining.R uses fixed nominal slopes with BOTH endpoint slopes strictly inside
the slope range. l''=-J Var_p(slope)<0, and limiting derivatives have opposite signs:
each target has a unique finite global maximum. Actual probtrace likelihood plus Brent
is the independent reference. Positive-slope 2PL ±Inf controls must remain unchanged.
Nested-logit, mixed-sign ordinal, multidimensional and nonidentifiable cases are not newly validated.
New regression pending; the prior green workflows did not prove this repair.

## U5 — confirmed legacy helper defect; public production impact unproven

R/msq.itemfit.R.R reuses the last Outfit item's fourth moment for every Infit item.
Correct variance uses each item's posterior-integrated (fourth central moment - variance^2),
divided by squared total posterior-integrated variance. The deterministic archived fixture
already demonstrates item-order dependence (run 47786989809), with correct Infit_t
0.3826515320620859 versus forward 0.3689602483497637 and reverse 0.4267245905275382.
Patch submission/U5.patch recomputes the item moment in the Infit loop;
submission/TAM_legacy_fixed.R preserves attribution and supplies the patched function.
Only this previously untested patch is now executed against the existing fixture.
Pinned original blob c910adb8cce8d06d10c695c8318271800eee3ae0 is unchanged.
Public msq.itemfit dispatches a compiled implementation. The archived public API order
probe's ~2e-8 drift is NOT evidence of the legacy bug there; no compiled-impact claim.
Submission should explicitly ask whether this legacy helper is maintained/reachable.
No general ZSTD distributional-validity claim follows from correcting this algebra.

## U12 — confirmed known status-propagation issue; v3 candidate with explicit limits

The exact existing v3 patch and finite C1 reproducer are unchanged in ../u12/submission/.
Independent source audit: WARN -> NEW_X followed by fold-f=0 satisfies relative reduction,
while PGTOL can fail. Reporting code 0 here does not establish stationarity.
Current R trunk lbfgsb.c blob a1e53127128b21451273a4f15de7c8d3e2c3e20d retains that mechanism.
Original counterexample is finite C1 with unique minimum .6; archived real R optim gives
x=.5, gradient=-2, convergence 0; patched gives 51 at the same point/counts.
The exact existing task WARN mapping establishes code 51 for the checked R source.

v3 is a deliberately limited status repair, NOT a convergence theorem or optimizer fix:
- Preserve existing failure priorities (info, iback).
- Require no decrease, WARN, and first-order full-step prediction exceeding factr epsilon scale.
  That prediction is a heuristic scale gate, NOT a guaranteed achievable reduction.
  Small-prediction stalls remain outside the fix.
- Require failed PGTOL at the evaluated candidate. A worse candidate is restored only after
  this test; no claim that v3 instead tests PGTOL at the restored previous point.
- Returning 51 after a warning does not certify the returned point or scientific inference.
- A no-decrease trial need not have x exactly equal to the previous iterate. The patch comment's
  "no new iterate" is shorthand for no accepted decrease, not a general mathematical identity.

Archived 296-run comparison and reproducer remain authoritative; no rerun.
pgtol_v3_output.txt verifies stationary/bound-optimal STARTS only. They exit before L666,
so they DO NOT exercise the newly added inner PGTOL branch. Earlier READY wording overstated coverage.
verify_u12_branch.py now compiles the exact added patch fragment and actual pinned projgr,
with twelve synthetic branch cases under GCC and clang, including equality at PGTOL,
just-failed PGTOL, interior/bound stationarity, failure priorities, scale gate and restoration.
This is direct branch-unit coverage, NOT a rebuilt R optim or a natural optimizer trajectory.
Results remain PENDING until actual CI output.

Portability: archived natural cancellation trigger tested only GCC/x86-64. SciPy reproduction
is not architecture coverage. New compiler checks cover the decision kernel only.
No aarch64/macOS/Windows or whole-R portability claim.
Baseline: patched check-devel exited 0 but had one FAILED locale test and NOTEs; no unpatched
full-suite baseline. "All tests passed" and proven environment attribution are unsupported.
The failure content suggests environmental causes; it does not establish them by comparison.
No repeat full suite is necessary to disclose this honestly; R Core may request a baseline.
Novelty: mechanism/symptom known; related SciPy #23161 remains open on last read, not an exact
duplicate of this R report. Contribution is the finite R counterexample, trace and narrow
status patch with archived comparisons. No first-discovery or complete prior-art claim.
GitHub bounded searches found no exact U1-U5 reports; they cannot clear Bugzilla or establish novelty.
Before actual submission: fresh-trunk applicability, manual R Bugzilla duplicate check,
membership/channel requirements, and maintainer review of platform/baseline caveats remain.

## AI attribution and submission control

Existing authorship is preserved. Maintainer states Grok supplied the initial mechanism
hypothesis; ChatGPT supplied the counterexample/SciPy/source audit; Claude performed R builds,
patches and prior tests. Repository evidence independently records Claude session trailers and
a ChatGPT SciPy reproduction; Grok's work and counterexample authorship remain maintainer
attestations, not independently proved authorship. This independent Codex pass adjudicated
archived CI, corrected the readiness harness, packaged patches and added focused checks.
No new output is called executed until its CI record exists. Any maintainer submission must
disclose this assistance accurately and take responsibility for checking all claims.

This packet does not modify U1–U12 history, the original 699 inventory, estimands,
R parity thresholds, production outputs or any certification.

## Final archival reconciliation — authoritative, 2026-12-10

No further tests, builds, research, CI or submissions authorized by this archival commit.
Main is untouched. Earlier PENDING entries above are historical; this section controls readiness.

| Defect | Final verdict and executed evidence | Remaining submission limits |
|---|---|---|
| U1 | Confirmed; report-ready. Installed-R checks plus actual extracted C++ original/patched 45-point regression passed (48430351053). | Full package check/fitted-model SE impact not demonstrated. |
| U2 | Confirmed; report-ready patch candidate. Installed patched fn-retention regression and examples passed (48430351053). | Jacobian-retention extension, stress-GC and full package check unexecuted. Stateful solver correctness not universally claimed. |
| U3 | Confirmed; patch regression PASS, identical pinned upstream1.48.7 source on both sides (48445942424/artifact16354136809). Expected-information error=0; theta gap=0; original error=.0556638204310693. | Tested complete-pattern recursion only; not a global information or sampling-coverage certificate. |
| U4 | Confirmed nominal-label defect; patch regression PASS (48444879087), both finite optima and ordinal controls; max gap1.42093607663485e-6. Permanent result in U4_PASS_run48444879087.json. | Original baseline1.48 versus patched upstream1.48.7; not claimed identical-package causal isolation. No broader mixed/nested/multidimensional validation. |
| U5 | Confirmed legacy helper; patch PASS (48439263032), order_gap=reference_gap=0. Permanent result in U5_PASS_run48439263032.json. | Public compiled implementation impact unproven; ask maintainer about legacy reachability. |
| U12 | Confirmed known mechanism; v3 candidate, archived real-optim51 and296 comparisons preserved. Twelve exact-v3 decision cases passed under GCC and clang (48435428198). | Synthetic branch coverage is not full-R/platform trigger portability. Missing unpatched full-suite baseline, heuristic scale gate, manual Bugzilla duplicate clearance and fresh-trunk applicability remain disclosed. |

U3's original weak fixture failure is retained in U3_FIXTURE_ADJUDICATION.json.
Nonextreme raw total did not ensure regular 3PL scoring: information≈.00017556,
SE≈75.47, and mirt's SE>30 rule returns signed infinity. No scientific gate was relaxed.
The replacement fixed fixture passed independently evaluated probtrace likelihood,
stationarity and curvature prerequisites before the unchanged regression assertions.
U3 forwarding patch is unchanged; U4 is not rerun in the final U3 comparison.

Permanent U3_PASS_run48445942424.json contains actual baseline/patched results,
fixture diagnostics, raw score/SE arrays, expected-information reference and artifact
digest. Its accompanying raw transcript preserves the exact emitted JSON.
GitHub's binary ZIP itself expires on 2027-03-10; it has NOT been copied as binary
into this repository. Binary download/storage is unavailable through this session's
connector. Do not mistake a permanent evidence manifest for permanent ZIP retention.
Existing Git-tracked reproducers, patches, source pins and historical outputs remain.

No novelty-of-mechanism or exhaustive-duplicate-search claim is made. Previous bounded
GitHub checks and related open SciPy#23161 do not clear R Bugzilla. No upstream contact.
AI attribution remains as qualified above: repository-backed session/proof records are
distinguished from maintainer-attested Grok/ChatGPT authorship. This Codex pass performed
independent source/derivation audits, harness repairs and archival reconciliation.
All U1/U2/U4/U5/U12 successful evidence is reused, never rerun.
