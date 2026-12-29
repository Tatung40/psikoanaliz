# Test linking and equating review

Parent e7b44f4cc72884464b358b310ea5e9f879b0d3b6. See [protocol](PROTOCOL.md),
[input contract](../../examples/equating/README.md) and [package comparisons](comparison.json).
This is numerical and workflow evidence only. All historical inventory decisions,
including failed and restricted routes, retain their original scope.

## Defects and controls

| Baseline reproduction | Replacement and adversarial check |
|---|---|
| Opening the page selected internal data. A method switch produced Haebara A=1.0934844653, B=0.2878248516 automatically. | Explicit source and execution. Session-local identity includes data and settings. Invalid or changed inputs invalidate the result and downloads. |
| A 3PL user saw a nominal-model warning. A generic theta heuristic sent curves to person output and repeated headings acquired numeric suffixes. | Route-specific model and method choices, named tables, curve axes, uncertainty and limitations. Legacy addresses remain usable. |
| Missing guessing parameter became zero and constant reference difficulties allowed a zero multiplier. | Refuse incomplete schemas, invalid categories, degenerate scales and incompatible anchors before reporting. |
| No fixed-parameter 4PL or rating-scale path. | Preserve both asymptotes. Use only attainable interior 4PL true scores. RSM has one shared step vector per form, first step zero and unit discrimination. |
| Word formatting suppressed homogeneous model metadata inconsistently. | Report the common model in the summary. Retain item-specific models for mixed tests. Compare actual Word cells and spreadsheet values. |

## Scope and direction

For X to Y, θY = A θX + B, aY = aX / A and bY = A bX + B.
Asymptotes are invariant. Users must defend scale comparability, anchors,
category order, dimensionality and design assumptions independently of ID checks.

| Input | Available routes and limits |
|---|---|
| 1PL/Rasch, PCM, RSM | A=1 location shift and restricted Haebara and Stocking–Lord. |
| 2PL, 3PL, 4PL, GRM, GPCM, mixed 3PL + GPCM | Mean/mean, mean/sigma, Haebara, Stocking–Lord. Geometric slope option for 2PL and 3PL. |
| Ordered fixed-parameter forms above | True and observed score conversion. D=1.7. Observed scores use conditional convolution and a common standard normal reference grid. Preserve endpoint conventions. |
| NRM | Experimental Haebara on category probabilities with D=1. No ordinal total or score conversion. |
| GRM, GPCM chains | X–Y–Z Stocking–Lord. |
| 1PL, 2PL, 3PL networks | Direct, chain, reverse, bisector and simultaneous mean, geometric, IRF and TRF routes as permitted by the scale. No likelihood or weighted synthesis without required covariance. |
| Independent ML packets | Separate D=1, GH30 contract with full covariance and cohort declaration. 1PL shift, 2PL, 3PL, PCM, GRM and GPCM per existing gates. Distinguish free-A PCM from unit-slope linking. Regions only on previously qualified designs. No item uncertainty inferred from point CSVs. |
| EG and SG | Mean, linear, circle-arc, equipercentile and supported smoothing. Original uncertainty gates apply. |
| CB | Mean and linear classical routes. No classical CB equipercentile. |
| NEAT | Registered frequency, chain, nominal, Tucker, Levine and Braun–Holland pairs only. Specify internal or external anchors. |
| Kernel | EG, SG, CB and NEAT CE/PSE as supported. Gaussian, logistic and uniform kernels. |

## Independent checks

R 4.6.1 on Windows. Run the three reference scripts in validation/equating
(reference.R, reference_gap.R, reference_final.R). Save the stdout lines
beginning with EQREF, removing the prefix and space. Pass the first file
to compare_ctt.py and compare_irt.py, the others to compare_gap.py and
compare_final.py respectively. Keep warnings, exclusions and failed rows.
Some package binaries reported a later R patch build. The plink nominal
data lookup warning was checked against the explicit data used for comparison.

| Matched R reference | Maximum absolute discrepancies |
|---|---|
| equate 2.0.9 | Basic 6.40e-14, gap 5.33e-14 |
| plink 1.5-1 | Constants 1.34e-6, conversions 1.14e-5, additional comparisons 1.20e-6, polytomous chain tables 4.81e-6 |
| equateIRT 2.5.2 | 2.99e-8 |
| kequate 1.6.4 | Scores 4.45e-7, bandwidth 1.21e-8 |
| equateMultiple 1.2.0 | 7.03e-8 on passing rows |
| Base R 4PL | Constants 3.97e-9, probability 2.84e-15, true 5.01e-9, observed 5.96e-9 |
| Base R RSM | Constants 4.05e-10, probability 1.23e-15, true 2.06e-9, observed 6.03e-9 |
| Base R Levine | Six internal/external comparisons within 1.07e-14 |
| Base R 1PL and PCM | Shift within 2.02e-9, scores within 1.16e-8 |
| Base R restricted 1PL networks | Eight cases, shifts within 1.81e-9, objective within 4.95e-17 |

The package run has 221 rows, 201 passing. Six missing circle-arc
references have separate gap checks. Five failures remain recorded.
Default EG loglinear differs by 2.52e-9 against 1e-9, with 4.98e-14 on
the separate high-precision comparison. Free-A plink conversions differ
from fixed-A 1PL by 0.152/0.119 and PCM by 0.111/0.103 (true/observed
upper bounds). Four nonconverged equateMultiple 1PL comparisons differ
by up to 0.00411. Three likelihood references lack covariance and two rows
are descriptive only (CB and nominal weights). Neither a different estimand
nor nonconvergence establishes an upstream defect. Separate base R checks
do not overwrite these rows. The first RSM reference could not invert
limiting endpoints numerically. Use their exact score limits 0 and 18.

Reproduce from the repository root with PYTHONPATH set to the checkout.
Run Rscript --vanilla on independent.R with a temporary output path, and on
levine.R and shifts.R as indicated in their sources. Compare with the
archived JSON and run verify.py and tests/test_linking_review.py. The
independent calculations use the inverse latent map, log-scale optimization,
conditional score polynomial products, and restricted objective checks.
No new coverage or global-optimality claim follows.

## Application and provenance

Run the app locally, set TEST_URL to its root URL and CHROME_BIN to Chrome,
and run browser.cjs with Playwright in an empty download directory. Run
downloads.py with that directory. Chrome tested Turkish desktop linking,
4PL upload after rejection of invalid input, method/model changes, repeated
ZIP identity, separate sessions and English 390 px 4PL equating. Downloaded
3PL and 4PL constants were (1.0983103714, 0.2847934629) and
(1.0678242415, 0.2477518048). Compared 6 tables / 110 rows and 9 tables /
86 rows, CSV and Excel at 1e-12, Word at display precision up to the marked
80-row limit, figures and six offline replay tables. This tests the branch
locally. The hosted URL redirected to authentication.

Examples use repository data, documented deterministic illustrations and
archived inputs reconstructed by packets.py. The 3PL archive is from
Actions run 48165692094, artifact 16217389237. Package comparisons use
external engines only as references. No vendored implementation or change
to licensing, historical evidence, scientific gates or G-theory sources.
Shared navigation, report naming and translation changes are scoped to
these analysis routes. Recheck shared files against main before integration.

## True-score inverse amendment

The previous bracket failed on two identical items with D=1.7 and
(a,b,c,d)=(0.1,0.021,0.1,0.500001). Even at θ=60, TCC−1 was −2.78416e−5.
The reflected case (0.1,−0.021,0.499999,0.9) had positive residual at −60.
Two unit-slope binary locations −960 and 1040 also returned −60 instead of
their midpoint 40 because both tails rounded away.

For finite θ the derivative is positive for each logistic component, for the
GRM sum of cumulative probabilities and for partial-credit scores (D a times
category variance). Thus each score strictly between the limits has one root.
Search in the direction of its residual sign change, doubling from zero until
bracketed or binary64 is exhausted. Retain Brent's tolerances and iteration
limit. Subtract the target before adding signed tail contributions. When
the base cancels, a common positive multiplier preserves the residual sign
even when both tails would underflow. Center near-uniform probabilities with
tanh or expm1. Refuse nonfinite calculations and failed X round trips at the
registered score-table tolerance. The legacy binary API uses the same inverse.
No extrapolation of 4PL endpoints or change to the 3PL proportional rule.

Run tests/test_true_score_inverse.py. Its independent 90-digit Decimal
reference evaluates b + log((s/J−c)/(d−s/J))/(D a) on the binary64 inputs
and a different target form. Roots were 75.89876368271389 and
−75.89876368304043. Both map 1 to 1. Across seven checks, max relative
θ discrepancy was 4.14e−16 or less (absolute 1.193e−7 at |θ|≈2.886e8),
target score discrepancy 2.78e−17 or less. No latent truncation, endpoint
imputation, optimizer retuning or coverage claim.
