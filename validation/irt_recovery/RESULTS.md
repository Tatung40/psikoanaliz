# Numerical IRT recovery on PR #323

## Evidence boundary

The integration uses the two owner-supplied reports in order. See [the registration](REVIEW.md) and [the original frozen tree](https://github.com/Tatung40/psikoanaliz/tree/ddb5a3727048fea722f8999838a3f763ee95ebcc). SHA-256 of the consolidated handoff is `8979b3a4930a20b2676f0b12fc497b45f0621ab3622b9d5b3e89bb16a5fd30ee`. Original scripts and partial reference tables remain historical artifacts. Run the review commands below instead of reapplying the integration script. No new coverage or historical cell decision.

| Diagnostic cohort | Result |
|---|---|
| Masked GRM, PCM, GPCM, NRM at 400 × 8 × 4 | 4/4 interior points |
| Complete GPCM 500 × 8 × 4 | two joint steps, score/person 1.24143e−12, condition 187.21 |
| Archived 148 GRM refusals | 132 solved bounded, 16 still refused bounded. The separate optional solver solves those 16 |
| Masked 3PL ML, 24 fixtures | bounded 2 interior and 11 boundary. Opt-in adds 3 boundary. Five quadrature refusals and three unresolved solutions remain |
| Conditional person scores in paired checks | Newton completed 28 MAP and 50 MLE scores. Extreme ordinal MLEs and empty rows stay unavailable |

These are selected diagnostics. The 148 cases informed development. They cannot measure coverage. The new paths preserve ML or the specified MAP prior, a fixed standard normal latent variable, observed masks and GH61. A numerical solution requires the final score, information and stability checks. EM can supply a start without supplying an accepted endpoint. The original library routes retain their evidence gates. The optional ML solver uses separate identity, an independent start and finer quadrature checks. It does not support linking or intervals. Agreement of starts cannot prove global optimality. Active c = 0 gives a point only. No change to RSM, 4PL ML scope or any DIF method.

## Independent checks

Windows, Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, Python mirt 1.2.0, R 4.6.1, jsonlite 2.0.0 and mirt 1.48. Single-thread BLAS. R used its own neutral-start nlminb likelihood, analytic score and numerical Hessian with free-face polishing. All 43 return codes were zero. Physical scores and paired marginal likelihoods are distinct from optimizer-coordinate scores and posterior objectives. R uses an ordered gap chart for GRM and finite computational guards for the optional search. Check the mapped point against the registered physical domain. These comparisons establish local numerical agreement only.

| Cases | Passed | max parameter | max logLik | max objective | max absolute SE | max absolute covariance | max standardized covariance |
|---|---:|---:|---:|---:|---:|---:|---:|
| First stage | 17/17 | 7.9814e−8 | 1.3461e−10 | 1.8190e−11 | 8.1949e−8 | 1.7293e−7 | 1.5533e−7 |
| Opt-in | 22/22 | 1.6260e−8 | 5.4570e−12 | 5.4570e−12 | 1.1299e−6 | 5.6981e−5 | 8.9613e−8 |
| Four bounded checks | 4/4 | 1.3408e−11 | 4.5475e−12 | 4.5475e−12 | 7.0088e−12 | 1.1560e−11 | 1.8205e−11 |

Covariance comparisons use every entry divided by the corresponding R SE product. Four common c = 0 faces have neither covariance nor ordinary SE. In [checks](checks), each points file is base64 of zlib-compressed UTF-8 JSON. `reconcile.unpack()` returns all physical vectors in the Python names order, likelihoods, scores, diagnostics, full eligible matrices, input and comparison digests, paired counts, mean and maximal absolute person differences and the worst pair. Row and face indices start at zero.

Person checks condition on the identical Python item point. Across 33,118 observed rows, mirt EAP and posterior SD maximum differences were 1.128e−7 and 1.835e−7. Base R bracketed scores near the reported MAP and MLE on up to 120 observed rows per case (5,157 and 4,947 finite comparisons, maxima 1.672e−6 and 2.167e−6). These are local root checks. Among 33,071 paired WLEs, mirt differed by more than .001 on 54 rows from optional 3PL cases 4 and 9, maximum 1.98664. Retain the disagreement. An independent base-R search comparing all grid peaks after local refinement and both endpoints agreed with the selected Python WLEs within 3.130e−7 across 16,454 binary comparisons. A local reference root alone is insufficient to select a mode.

### Finite-domain screen

On [−6,6], if f″ ≥ −L, convexity of f(t) + Lt²/2 bounds f above by its chord plus Lh²/8 on a cell of width h. Refine every unresolved cell above the candidate objective plus 1e−6, refusing on resource exhaustion or nonfinite values. For log sums the second derivative is a weighted mean of the individual log curvatures plus a nonnegative variance. Thus the following per-item bounds add for the observed log likelihood. Use one half the largest observed log-information bound for the WLE adjustment. MAP adds one for the normal prior.

* For binary ML the lower curvature bound is −a²/4 by the softplus representation. Log information is constant plus twice log logistic plus log failure minus log success. Its curvature is bounded below by −3a²/4.
* GRM probabilities are products of at most two logistic factors times a constant, giving −a²/2. Information equals a²(1−Σp³)/3, a positive sum of products of at most three probabilities after expanding p(1−p)(1+p). Use −3a²/2.
* GPCM has log curvature −a² Var(category), bounded below by −a²(C−1)²/4. Pairwise expansion of the variance uses products of two probabilities so double this bound for log information.

Floating-point checks cover the stated domain only. They do not certify tails, uniqueness of tied maxima or interval coverage.

## Coverage audit

The original negative study stands. Protocol 2 stopped at 4,825/5,000, reportedly 1,152 CPU seconds versus 1,150 allowed. It remains incomplete. The supplied amendment specifies exactly the other 175 planned IDs. Twelve refusals were already known. The amendment reports sealing before opening hit counts. Independent verification of the time of sealing, amendment CPU charges, bias, SE ratios, raw refusal reasons and raw event-file hashes is impossible from this ledger. Neither the four event streams nor the four original check records were supplied. Their absence is disclosed by owner instruction.

Both freeze digests and available entries, both packed digests, unique consecutive IDs, original partition, binary refusal flags and all-zero hits for the 12 refusals were checked. For reps 0/1250/2500/3750, original and integrated Python points, scores, SEs and full covariance matched exactly. Data prefix and all hit bits agreed with the packed records. The independent R checks above are new. No additional campaign.

| Amended arithmetic | Covered | Rate | Cluster MCSE | Simultaneous band |
|---|---:|---:|---:|---:|
| Slopes | 37,880/40,000 | .947000 | .00128103 | [.94355404, .95044596] |
| Thresholds | 113,781/120,000 | .948175 | .00102581 | [.94541558, .95093442] |

The 12/5000 refusal fraction .0024 and all packed arithmetic clear the registered gates. Only the exact bounded GRM 500 × 8 × 4 design with the fixed 194-missing mask could be considered. Qualification remains blocked on original provenance and separate owner approval. The ledger cannot establish equivalence over all data after a code change.

## Reproduction

Use a full-history LF checkout from the repository root with PYTHONPATH set to the checkout. The first two commands are read-only and never fit.

```sh
python validation/irt_recovery/reconcile.py
python validation/irt_recovery/coverage/ledger.py summary
```

For independent engineering checks use a new temporary directory D. The stage checkout must be the frozen Stage A tree. Run the stage command from that checkout with its own PYTHONPATH and the absolute points.py path from this branch. Do not invoke the campaign drivers.

```sh
python validation/irt_recovery/review_data.py "$D/inputs"
Rscript validation/irt_recovery/reference.R "$D/inputs" 0 2
Rscript validation/irt_recovery/reference.R "$D/inputs" 1 2
python validation/irt_recovery/points.py "$D/inputs" final
# From the Stage A tree only
python "$REVIEW/points.py" "$D/inputs" stage
# Back in this checkout
Rscript validation/irt_recovery/people.R "$D/inputs"
python validation/irt_recovery/diagnose.py "$D/inputs"
python -c 'from validation.irt_recovery.reconcile import *; summary(collect(Path(sys.argv[1])))' "$D/inputs"
python validation/irt_recovery/replay.py
python validation/irt_recovery/replay.py --online
```

For real downloads start `streamlit run validation/irt_recovery/page.py --server.address 127.0.0.1 --server.port 18763 --server.headless true`. Set RUNFOLDER to an empty directory, provide Node Playwright with Chromium or BROWSER_CHANNEL=msedge. Run `node validation/irt_recovery/downloads.cjs`, then `python validation/irt_recovery/verify_downloads.py "$RUNFOLDER"`. The first probe sampled stale English controls during a switch to Turkish. CI caught an incompatible change to historical download keys. The keys are preserved and the probe waits for the target language on the ZIP button and a completed render. Both languages passed for bounded masked GRM and optional boundary 3PL. Checked CSV, Excel, Word, ZIP, solver tags, no boundary covariance and inert formula-like IDs.

Measured CPU seconds summed inside the 43-case loops were 55.797 Python including person scores and 427.07 for independent R optimization and checks. Peak working sets observed for the respective child processes were at least 152 and 298 MiB (sampled, no exact high-water mark). Separate R person checks took 139.891 CPU seconds, 230.85 s wall, peak working set 398.46 MiB. Diagnostics excluding reused points took 39.078 CPU seconds, 137.31 MiB peak. A Windows handle-width error interrupted initial memory collection at diagnostic 14 before output. The corrected diagnostic run used the identical roster and retained previously archived points. Timings are local engineering measurements only.
