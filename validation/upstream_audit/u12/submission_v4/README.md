# U12 — L-BFGS-B zero-step warning and relative-reduction status

**12 December 2026 | R-devel discussion candidate v4 | Formal Bugzilla/patch submission HOLD.**

This folder supersedes the v3 submission narrative for future correspondence. The original submission and historical evidence remain unchanged. No claim of novelty, upstream acceptance, general convergence correctness or full-suite certification.

## Observed behaviour

On [0,1], define z = min(1,max(0,4(x-0.75))) and f(x) = 10(x-0.6)^2 + 10^100 z^2(3-2z). The barrier is nonnegative; f is finite and continuously differentiable and its unique minimum is at 0.6. Its analytic derivative is 20(x-0.6) + 24*10^100*z*(1-z), including the joins.

With x0=0.5, factr=100 and pgtol=1e-8, the unmodified R-devel r91057 build evaluates x = 0.5, 1, 0.5 and returns x=0.5, f approximately 0.1, gradient approximately -2, counts (3,3), code 0, relative-reduction convergence. The projected-gradient norm is 0.5. Candidate v4 returns code 51, WARNING: ROUNDING ERRORS PREVENT PROGRESS, with identical numerical results.

The finite smooth example is intentionally extremely ill-scaled. We distinguish objective-reduction stopping from stationarity; small function reduction does not generally imply stationarity. This is a question about the information conveyed by the termination status, not a demand that the solver find the minimum on all ill-scaled objectives.

## Source mechanism

The archived r91044 trace and independent arithmetic analysis identify cubic interpolation cancellation yielding a zero trial step; the line-search warning is mapped to NEW_X by lnsrlb. On reentry at L777, PGTOL fails, but fold-f=0 passes the relative-reduction test. The r91057 source retains this path, and the r91057 execution reproduces the symptom. The inspected unmodified optim task path does not expose the line-search WARN as code 51; no universal claim about every R execution is made.

## Prior work and interpretation

R PR14562 (2011), archived at https://github.com/MichaelChirico/r-bugs/issues/4151, reported large finite penalties, the unchanged starting point, counts (3,3) and code 0. It was closed INVALID, with scaling and floating-point arithmetic cited. We do not claim that the exact internal mechanism was demonstrated there. Related SciPy discussion: https://github.com/scipy/scipy/issues/23161. No claim of priority or novelty is made. Live Bugzilla and mailing-list duplicate review is incomplete. We seek guidance on whether a narrow status distinction is desirable despite the documented scaling caveat.

## Candidate v4 (tested diff, not an upstream-ready patch)

Unlike v3, the candidate retains the warning in mainlb's existing static reverse-communication state, resets it on START and records or clears it after the accepted line search. csave itself is initialized on each setulb call. The condition is evaluated inside the existing L777 relative-reduction branch, after PGTOL and after the external optim driver has processed NEW_X and maxit.

It propagates WARN only for stp == 0, f == fold, a retained warning, and -gdold > tol*max(abs(fold),abs(f),1). The last condition is a conservative policy gate based on a full-step first-order prediction, not a sufficient-decrease or stationarity theorem. It does not restore iterates or alter the line-search trajectory. It deliberately does not address positive-step stalls or increased objectives. No claim of thread-safety or general status-only equivalence beyond the inspected branch and executed evidence.

## Executed validation

Source: wch/r-source mirror cfed171b1f1cae28a280c6a811ed96a8f1852be1 (SVN revision 91057, 11 Dec 2026). Ubuntu x86_64, GCC -g -O2, source build without recommended packages. Verified mirror revision via git-svn metadata and SVNINFO build fallback; not a fresh SVN checkout.

CI run: https://github.com/Tatung40/psikoanaliz/actions/runs/48961958625
Workflow commit: 05448342c4ede3cb6652b9cbd8b9845e4c3056dd
Artifact: https://github.com/Tatung40/psikoanaliz/actions/runs/48961958625/artifacts/16611552547

- 8 targeted paired cases: identical par, value, counts, evaluation-point histories and final analytic gradient; three intended 0->51 changes (factr=100, maxit=1, default factr=1e7). maxit=0 remains 1; initial PGTOL, interior, bound and stationary cases remain 0. All target assertions passed.
- The existing regression_test.R passed with v4. The observed unpatched status fails its code-51 expectation; a separate unpatched invocation of that test script was not performed in this CI run.
- Post-warning PGTOL priority was tested by instrumenting a separate build at L777 to set pgtol to the observed projected-gradient norm. It produced the projected-gradient convergence message, not WARN. This is a forced branch test, not a natural trajectory.
- 296 deterministic paired battery records: 295 optim results and one matching caught error (helical none exact 0, non-finite value supplied by optim). All recorded par/value/counts match exactly, including the error record's missing values. Code frequencies: base 249/4/0/42 (0/1/51/52); v4 248/4/1/42, plus one caught error per build. The only changed status was helical inactive exact 0 (factr=0, complex-step gradient), 0->51; no default-factr battery status changed. "exact" is a legacy label for complex-step approximations, not exact analytic gradients.
- Archived v3 battery (r91044) had 35 status changes; this is a historical, different-revision comparison, not a matched v3/v4 experiment.

## Remaining limitations

No matched make check/check-devel suite for v4; historical v3 full-suite evidence included one FAILED item and NOTEs, without an unpatched full-suite baseline. No cross-platform/other-compiler verification. Actual frequency in applications is unknown. Full sessionInfo() was not captured in the successful run; R.version and build logs identify the executed environment. The initial two CI runs failed during audit preparation/build, and are retained in the branch history. Candidate is for discussion only, not certified upstream-ready.

## Reproduction and integrity

Run ../submission/reproducer.R in R-devel. Apply lbfgsb_warning_status_v4.diff at the root of the pinned mirror (patch -p0), rebuild and run the same script. The exact successful workflow is linked above; its archived artifact includes original and candidate source, generated probes, RDS pairs, text outputs, build logs and forced test source. Historical battery_optim.R and regression_test.R in ../submission/ are unchanged. Original C SHA256 bc7317b9e98c2eb947468ee4578bb2db117460dfcc101fb131879a27197e8748; candidate SHA256 4e883c26a4606c5a4cd3c3f6b1b6a172fb6d60dff3a5728d291d616004857439.

## Attribution and disclosure

Mehmet Taha Eser (EserPsychometrics) coordinates the investigation. As reported by the maintainer, Grok contributed the initial hypothesis; ChatGPT assisted the finite counterexample, source analysis and v4 design/CI workflow; Claude assisted prior R reproductions and v2/v3 patch development; Codex assisted independent review, including the related PR14562 and validation gaps. AI tools assisted drafting and implementation. Executed results are distinguished from static analysis and maintainer-provided historical attribution. No claim of R Core endorsement.

## Submission channel

First discuss on R-devel, with the minimal example inline and a link to evidence. Ask whether a linked Bugzilla report or a patch would be welcome; hold formal submission until guidance and remaining validation. Do not send the historical v3 BUGZILLA_REPORT.txt as current.
