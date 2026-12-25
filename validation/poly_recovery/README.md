# Polytomous numerical and coverage review

This work depends on #320 at 983d0deb (includes #319). No change to the
699 historical entries, the earlier negative evidence, PCM qualifications
or the locked fitting, P4-C1, RSM and linking sources. The six-character
prefixes below resolve uniquely in [manifest.json](manifest.json).
A numerical pass does not confer confidence interval coverage.

## Disposition by original cell

| IDs | Claim | Outcome |
|---|---|---|
| 688364, 87ad2f | Complete GRM item intervals | R X hit maxeval and exceeded the parameter limit. No confirmation. |
| 32447a, 86fb1a | Masked GRM slope, threshold intervals | See fixed-size study below. |
| 0a601f, f83a31 | Complete GPCM item intervals | Python reported convergence but failed physical stationarity. No replacement. |
| a2990c, f39877 | Masked GPCM item intervals | Numerical pass. Confirmation forecast 9055.55 CPU seconds exceeds budget. |
| d8462b, ff3c69, 87f914, d0353a | Complete and masked NRM item intervals | Numerical pass. Both forecasts exceed budget. |
| 327093, 132f84 | GRM HB and SL regions | Archived covariance comparison passed. Both new R forms reached maxeval. No confirmation. |
| 3dff9e, 4b7305 | RSM MLE person intervals | Registered but blocked. No authorized conditional population, grid and mask. |
| 837e9f, 59921c | PCM | Two existing qualified scopes unchanged. Numerical controls only. |
| c17ff3 | Complete NRM score | Separate quadratic diagnostic only. No size, power or inference claim. |
| b113b4, cb3dc3 | GPCM link regions | Closed. No coverage rerun. |
| e58e42, e21526, 7c2e16, cde6ec, 3efcf1 | RSM MAP and EAPsum | Closed for the original conditional claim. |
| 63cfae, 163825, b725dc | NRM G² and masked score inference | Closed. Complete Fisher calculation does not validate partial score inference. |

### Additional GRM design

Stage 0 index 0 is a newly registered N500 J10 C4 synthetic example,
not the original user's matrix. The default solver control returned
40 estimates and zero eligible SEs. The separate precision profile
(ML, GH61, tolerance 1e-8, 1000 iterations) passed for 40/40 estimates
and full observed-information SEs. Independent maximum parameter gap
0.0001299, standardized covariance gap 0.0002977 or less. No Wald
coverage claim. The 3752.81 CPU-second projection exceeded the remaining
allowance at admission. Estimates, SEs and transformed SEs are in
[results.json](results.json), records / 0 / native, item-major a then b.

## Numerical results

Python 3.12.14, Python mirt 1.2.0. Fixed mirt 1.48 item evaluations in
R 4.6.1 use the native GH61 nodes and masks. Base R optimizes the same
physical objective independently. The GRM correction uses nloptr 2.2.1.
These are distinct comparisons. The fixed mirt evaluation estimates no
parameters. Maxima across the eight passing comparisons are below.

| Quantity | Maximum (rounded upward) |
|---|---:|
| mirt probability / log likelihood | 4.89e-15 / 9.10e-13 |
| Fixed chart Jacobian / standardized covariance | 7.95e-12 / 3.25e-11 |
| Independent physical coefficients / objective | 2.13e-4 / 1.69e-7 |
| Independent SE / standardized covariance | 7.37e-5 / 3.60e-4 |
| Masked GPCM EAP / posterior SD, 194 missing cells | 7.67e-15 / 5.33e-15 |
| Eight NRM expected-information quadratic forms | 2.23e-14 |
| Archived RSM standardized full covariance | 8.54e-7 |
| Archived GRM/GPCM HB and SL A,B / standardized covariance | 1.10e-9 / 1.28e-6 |

GRM X and Y returned status 5 after 5000 evaluations, despite small
physical gradients. X differed by 0.001393 in its weakest comparison.
The first R startup lacked numDeriv. The first GRM run stayed at the
neutral start, and the initial GPCM/NRM mapping overwrote a dimension.
See [retained.json](retained.json) and [the authorized supplement](REFERENCE_ADDENDUM.md).
The supplement initially encountered integer storage before entering
the GRM solver. Passing the same neutral endpoints as doubles resolved
that dispatch error. No Python fit, data or failed outcome was replaced.

## Interpretation and operation

* The new complete item SE path is response-aware. Use advanced ML
  controls at 61 nodes, tolerance 1e-8 and 1000 or 5000 iterations.
  Model, mask and per-fit checks apply. The two failed eight-item
  comparisons are never counted as valid reference points. The numerical
  extension relies on model-level parity and actual per-fit checks,
  not independent recalibration of every new dataset. Complete GPCM
  has no new route. Batch3 and P4-C1 retain their exact scopes.
* The masked fitting contract remains N500 J8 C4 with the 1000-iteration
  profile. Observed responses alone contribute, under ignorable
  missingness. Missing cells are not zeroes. Preserve all-blank rows
  without person scores. Analytic Louis information keeps every
  cross-item term. NRM category zero is fixed and slope reflection
  applies to both covariance axes. RSM uses a common sum-zero step
  vector and the log-scale derivative if estimated. Its last step
  is dependent, so positive definiteness is checked before expansion.
* Item ML SE describes curvature. Person EAP and EAPsum use different
  conditioning statistics. Posterior SD is conditional on the item
  estimates. Person ML (MLE), MAP and WLE retain their own uncertainty
  labels. No person interval follows from item-level agreement.
* A single Newton step is allowed only for SL with excessive residual
  gradient, a positive scale and stable positive Hessian. Require
  non-increasing objective and the original gradient, condition,
  derivative and covariance gates. Archived agreement tests the
  solver route. Deterministically perturbed archived centers exercise
  the correction explicitly. No claim about unavailable scratch trials.

## Evidence and reproducibility

The initial registration is ab712bb3, reference supplement c395fc80,
preflight fa4a1c2b and confirmation start babbd255. The original R run
is recorded in c395fc80. Later scripts consume its retained points.
The full raw data and person tables stay local. No exception, refusal
or timeout gets a replacement seed. The public matrices in
[covariances.json](covariances.json) are base64 of zlib-compressed
row-major little-endian binary64 arrays, dimension native.free.
The common and independent matrices are in the same physical coordinates.
Run `python -m pytest -q tests/test_poly_recovery.py` to check frozen
inputs, derivatives, full matrices, mappings and refusal behavior without
another calibration campaign. See [PROTOCOL.md](PROTOCOL.md) for seed and
mask derivation. The two stage-1 sets each passed 20/20 checks. The
retained likelihood, physical score, SE and covariance replay differences
were zero for both.

## Fixed-size study

[Confirmation](confirmation.json) includes all 5000 masked GRM attempts
at N500 J8 C4, stage 2, index 2. [Outcomes](outcomes.tsv) is in seed
order, zero-based line index, no header. Each row records disposition,
32 coverage indicators in field-major order, and CPU seconds. The first
eight indicators are slopes. The rest are item-by-item thresholds.
All 132 stationarity and 16 wall refusals enter as uncovered.
The 2.96% refusal rate exceeded the 1% limit.

| Block | Covered / planned | Rate | Cluster MCSE | Simultaneous band |
|---|---:|---:|---:|---:|
| Slopes | 36961 / 40000 | .924025 | .002511 | .91727–.93078 |
| Thresholds | 110698 / 120000 | .922483 | .002409 | .91600–.92896 |

Both fail the point error and simultaneous band criteria as well.
No new qualified scope, original-cell upgrade or interval activation.
An independent reaggregation test checks both blocks and the refusal
denominator. The raw local ledger digest is in confirmation.json.

The supervised scientific processes used 1811.172 CPU seconds in total,
including 1624.719 for confirmation (3486.406 s elapsed, 144.62 MiB peak).
Maximum measured process RSS across stages was 310.41 MiB. The supervisor
reserves the cap in advance and samples Windows process counters.
The budget covers scientific processes, excluding engineering tests,
CI and report formatting. No additional profile fit its prospective cost
limit after confirmation. No R=1000 substitution.

## Engineering checks

Local Chrome exercised complete and masked GRM. The latter switched
English to Turkish in-session. Both displayed 32 numerical SEs. A separate
masked GPCM browser fixture failed the joint optimizer gate and was
refused. The retained GPCM parity point passed direct public EAP replay,
including the GH121 check (7.11e-15 maximum difference). The two results
are on different data. One cannot substitute for the other.

The browser checks identified a stale missing-data advisory, a language
switch timing error in the initial harness and extra English evidence
columns in ZIP. Canonical filtering now precedes translation. Checked
the corrected package on retained downloads in both languages against
the standalone Excel and Word tables. The prior online transport source
is byte-identical to #319. The extra evidence is attached by the UI
manifest. Offline complete and online masked GRM replays of the browser
calls each matched all 32 SEs (maximum absolute difference zero). A
Windows redirected-output encoding failure in the isolated replay
prompted an explicit UTF-8 stdout setting for the generated standalone
script. Public deployment is outside this review.
