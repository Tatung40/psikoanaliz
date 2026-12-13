# Independent PR #292 verification

Target head be05f9f9d264b288363c2a0d7126de6156d31a5c, base bc3862eb6410e0cd88a976fce857f51f1cbdee4a. Checked 2026-12-13. Issue mapping follows the actual upstream PR, correcting our earlier draft numbering.

| Issue | Verdict | Evidence |
|---|---|---|
| #286 posterior-profile prior | VERIFIED for original case | profile.txt, prior ±.679052740, no-prior ±1.384803724. Prior restored once per original free_id, in eta coordinates and unscaled by observation weights. |
| #287 ML search | PARTIAL | score.txt repairs original case and retains missing/extreme controls. probes.txt demonstrates an admissible fixed-item narrow mode missed by the capped grid. |
| #288 nested DIF | VERIFIED for original add and tested equality operations | group.txt LR14.429285, df2. equalities.txt checks whole-class splitting/merging and incompatible-bound rejection. Drop likelihood analogue is covered by upstream tests, not independently refitted here. |
| #289 convergence | PARTIAL | profile.txt recovers ±2.350977960 even from max_iter=1. Controlled helper tests in probes.txt expose unsafe acceptance branches. |

## Remaining ML limitation

Transform the original 3PL example by theta_new = 2.015625 + (theta_old−2)/1000. Fixed slopes become (3000,1000), intercepts −slope*2.015625, g=.2, upper=1. This is the same likelihood under a bijection. Its unique finite maximum is theta=2.015971364765 with L=.262126578, exceeding left limit .16 and right limit 0. The original proof in ../README.md therefore applies exactly. PR output is −infinity and NaN SE. The steep fixed parameters are accepted by the public API. The capped 1281-point grid spaces points .03125 apart and misses this peak. This extends the existing original proof, without a numerical global oracle or simulation. Additional starts mitigate modes without certifying globality. Multidimensional search is unchanged.

## Convergence policy limitation

_converged_em accepts a mocked continuation falling from log posterior 10 to 9, because 2*(after−before)<1e−4 includes every decrease. It also immediately accepts converged=True with log posterior NaN. A stalled sequence 10,10 is accepted without any stationarity check. These are unit tests of the helper, not claims of observed real EM trajectories. Small objective movement alone does not bound distance to a nuisance supremum. At minimum require finite objectives/parameters and rule out meaningful decreases before invoking any stall policy. Boundary-aware stationarity or an explicitly qualified tolerance policy remains unresolved. The original max_iter=1 defect is repaired by recovery.

## Concavity and regression integrity

For fixed built-in logistic 2PL/Rasch, GPCM and nominal responses, log probability is affine minus log-sum-exp, hence concave. A logistic graded interior-category log probability is affine minus two softplus terms, also concave with valid ordered thresholds. Sums with observed-response masks and a normal log prior retain concavity. The exact-type whitelist excludes custom kernels and copulas. This supports the shortcut for those implemented families and that prior, without proving convergence of finite Newton iterations. probes.py records the classification. No global optimizer guarantee is endorsed.

PR diff preserves existing reference fixtures and existing test assertions. Added tests directly cover our original values, compatible/incompatible equality classes, shared priors, slope prior coordinates and refit failure warnings. The shared/slope-prior tests use generated fixtures, so their source and CI were inspected rather than rerun. No reference values were changed to obtain a pass. changes.diff is the three implementation files against the actual PR base, not main.

ci.json archives actual GitHub checks. Build/lint/docs and several shards succeeded. Three fast shards were still in progress at capture, and full suite skipped. The PR author's 1731-pass local statement is separate from completed CI evidence. No full-suite rerun was performed. pr.json pins metadata. Existing independent R results and historical failures remain at ../results and original evidence commit ed433b5886a241e853262354eeb4d861fa68127c. No fresh R build or dependency installation.

## Reproduction

Use the already audited environment (Python3.12.14, JAX/JAXlib0.8.1, numpy2.3.5, pandas2.2.3, scipy1.17.0). Check out upstream at the target head. With REPO set to its absolute directory, run bash run.sh from this directory. The original group/score scripts remain unchanged. profile.py differs from the archived original only in the two known-defect expected endpoints, now set to independent R targets. Regression failures remain preserved in the parent evidence. probes-initial.txt preserves an initial auxiliary classification constructor error, corrected with explicit category counts. No production changes, merge or upstream messages. All 699 inventory entries remain byte-for-byte unchanged.

EMAIL READY — YES for qualified findings and this partial verdict, NO for blanket closure or optimizer endorsement.
