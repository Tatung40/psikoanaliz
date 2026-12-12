# GeneralizIT — premature rounding and score-unit invariance

**Executed audit, 12 December 2026. Candidate correction for upstream discussion, not an upstream merge.**

## Observation
For a fully crossed, balanced random p x i design with scores [[0,1],[2,4]], independent two-way ANOVA gives person variance 3, item variance 1 and interaction/error variance 0.25. With two items, G = 3/(3+0.25/2) = 0.96 and Phi = 3/(3+(1+0.25)/2) = 0.8275862068965517. Scaling scores by a positive factor c must multiply variance components by c² while preserving both ratios. Translation also preserves variance components in exact arithmetic.

## Actual results
| Scale | Baseline variance components (p,i,pi) | Baseline G / Phi | Candidate G / Phi |
|---|---|---|---|
| 1 | (3,1,0.25) | 0.9600 / 0.8276 | 0.9600 / 0.8276 |
| .01 | (.0003,.0002,0) | 1.0000 / 0.7500 | 0.9600 / 0.8276 |
| .001 | (0,0,0) | no person coefficient in returned table | 0.9600 / 0.8276 |

At .001 all four uncorrected sums of squares T round to zero. The probe's subsequent lookup of the person row raises KeyError; this is not a claim that the package's public coefficient method itself raises KeyError. At .01 the reported G is spuriously perfect. D-study outputs for two and four items also recover the independent expected coefficients (four items: G=.9796, Phi=.9057).

## Candidate
Remove four intermediate rounding operations (T, variance-coefficient matrix, estimated variance components, adjusted fixed-facet components). Keep the terminal four-decimal G/Phi output table and summary formatting for compatibility. No change to Henderson Method I, negative component handling or design estimands. The patch is the exact git diff printed by the successful CI.

## Executed evidence
- PyPI generalizit==0.1.2 and pinned source 8af4faefa4027e5e7e5b45495a5540b2093dc173: both 10/14 joint variance/G/D cases pass; four fail. Relevant source blobs checked equal to main at audit time (design.py 15c21d963702452d0279c5d0e111b42a44942b8c; g_theory_utils.py c89853b0dd65254aca797ef8c733f2c7b8785ba0; generalizit.py c4bd6f1ce257564a7eaafdcec7fe1e8fd7f25a1f; design_utils.py df9149406f78f696480845839f2de177a9f156c9).
- Patched pinned source: 14/14 pass, comprising two balanced fixtures x seven scale/shift scenarios. The second fixture exercises negative raw components and existing clipping. Two D-study item counts per scenario.
- Direct fixed-facet helper test: baseline 1/2, patched 2/2. Expected scaled adjusted person variance 3.125e-6; baseline 0, candidate 3.125e-6. Not an end-to-end fixed-facet model validation.
- Upstream pytest suite, before and after: 46 passed, 16 skipped, zero failed.
- CI: https://github.com/Tatung40/psikoanaliz/actions/runs/48984840232
- Workflow (pinned): https://github.com/Tatung40/psikoanaliz/blob/3dd7ff1a4ce113d4aac36861346e37fc4f85adeb/.github/workflows/generalizit-precision-audit.yml
- Artifact: https://github.com/Tatung40/psikoanaliz/actions/runs/48984840232/artifacts/16621635174

## Reproduce
With Python 3.11, install generalizit==0.1.2, numpy<2, pandas<3, scipy, pytest. Run python probe.py release. Clone the upstream repository, check out the pinned commit, then set PYTHONPATH to that checkout and run python probe.py source. Apply candidate.diff with git apply inside the upstream checkout; repeat with python probe.py patched and run python -m pytest -q in the checkout. The exact installation and commands are recorded in the workflow.

## Limits
This is a targeted numerical-invariance audit, not comprehensive certification of unbalanced, missing-data, fixed-facet, CI or extreme-offset behaviour. Removing rounding cannot eliminate cancellation inherent in uncentered sums of squares at arbitrarily large offsets. The original tests include 16 skips; no coverage claim is made for them. No claim of priority or novelty. No upstream submission or production changes.

AI disclosure: Codex assisted the initial review reported by the project maintainer; ChatGPT assisted the independent mathematical audit, candidate correction, deterministic probe, CI execution and documentation. Numerical statements above are based on executed CI logs.
