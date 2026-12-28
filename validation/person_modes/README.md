# Person modes for GRM, PCM, GPCM and RSM, and RSM observed-form totals

Item parameters are treated as known. Nothing here is a confidence interval or evidence of coverage. The checks and the mask option are off by
default. The repair of false maxima described at the end is always on.

## Results

**PCM, GPCM, RSM.** log P(k) = a_j k theta - a_j sum_{s<=k} b_js - log(sum), so each is a nominal model with slopes a_j k. The MLE existence
classes, the cancellation-free score and the WLE check of `validation/nominal_modes` therefore apply unchanged. Items with fewer categories are
padded by splitting the top category into m equal copies with intercept b - log m. The total probability is the same, so the log-likelihood in
theta changes by a constant only. RSM uses slope 1 on its own free-sigma scale; the MLE and WLE do not depend on sigma.

**GRM existence.** For a_j > 0 and increasing thresholds, each category probability is a difference of logistic functions, and its log is strictly
concave. The lowest category decreases strictly to -inf as theta grows, the highest increases strictly to 0, and an interior category tends to -inf on
both sides. So the MLE is finite and unique unless all observed responses are lowest (supremum at -inf) or all are highest (+inf).

**GRM score.** With s the logistic function, d log P_k / d theta = a [s(-a(theta - b_k)) - s(a(theta - b_{k+1}))], the missing threshold
terms being zero. Each s(v) with v > 0 is written 1 - s(-v). The whole slopes are summed exactly, and the rest is a sum of a s(-|v|). At the root both
parts are equal, and the observed information is sum a^2 s(|v|) s(-|v|) >= (min a / 2) sum a s(-|v|). The error in theta is therefore of the order
of the relative rounding error divided by the smallest slope, however small the information is.

**WLE.** `certified_wle` takes the highest interior grid maximum, polishes it, and returns it only if `certify_wle` proves that it is the only
maximum inside the search domain. For GRM the registered objective is also log L + log(I)/2. `graded_wle` polishes the highest grid maximum, and the
existing curvature bound of `core/irt_wle_guard.py` (f'' >= -sum a^2/2 - 3 max a^2/4) shows that no point of the domain is higher by more than
1e-6. Uniqueness of the location is not claimed for GRM, and GRM items with unequal category counts stay unresolved.

**MAP.** log L is concave and the log prior is strictly concave, so the MAP exists, is finite and is unique for every row with a response. The same scores
are used with the term -theta/sigma^2; the SD is the inverse square root of the observed curvature.

**RSM observed-form EAPsum.** With theta = sigma z, z ~ N(0,1), the RSM is a GPCM with slope sigma and steps (delta_j + tau_s)/sigma. The
bounds and the mask theorem of `validation/masked_eapsum` apply, and the mean and SD are multiplied by sigma. The mask must be declared noninformative;
without the declaration the earlier refusal stays, and the archived profile keeps its own path.

## Agreement with base R

`reference.R` uses no package. The MLE score is an expectation over all outcome patterns with exact coefficients, positive and negative parts summed
separately. RSM totals are enumerated and integrated on the sigma scale.

| Quantity | Cases | Largest difference |
|---|---|---|
| MLE theta, information down to 1.2e-16 | 71 | 2.3e-15 |
| MLE SE (relative) | 71 | 4.0e-15 |
| WLE theta (PCM, GPCM, RSM) | 42 | 8.5e-15 |
| RSM observed-form EAPsum mean and SD, sigma 0.4, 1.7, 3 | 333 | 1.1e-14 |

All 14 lower local maxima of the weighted likelihood in the fixture were rejected.

## Finding: false maxima in the default scores (repaired)

Python mirt 1.2.0 replaces category probabilities below 1e-10 by 1e-10 in its person log-likelihood. A very improbable pattern could then have a false
maximum, and the audit used the same floored likelihood. Separately, the GRM WLE search could stop at a genuine but lower local maximum.
Stress test: five items at -4.5 and 4.5, all 1024 patterns. Counts before the repair, PCM:

| Method | Scored | Wrong by more than | Rows | Largest error | After: rows wrong | After: largest error |
|---|---|---|---|---|---|---|
| MLE | 1000 | 0.001 | 230 | 2.7 | 0 | 1.1e-6 |
| WLE | 1016 | 0.001 | 251 | 2.8 | 0 | 1.6e-7 |
| MAP | 1024 | 0.01 | 31 | 2.1 | 0 | 1.6e-6 |
| EAPsum | 1024 | 0.01 | 0 | 9e-9 | unchanged | |

EAP is withheld on this set by its own quadrature check.

**Repair.** A row is solved again when the library log-likelihood differs from the exact log-domain value by more than 1e-8 (the limit the RSM page
already used), or when a grid point has a higher exact WLE objective than the reported score. The model, prior, objective, bounds and gates are
the same. If no solution is verified inside the bounds, the score is withheld. Infinite MLEs stay refused. `patterns.R` gives the reference for PCM and
GRM. Binary models use the same library likelihood and were not examined here.

Reproduce: `Rscript reference.R FIXTURE.csv MODES.csv TOTALS.csv`, `Rscript patterns.R PATTERNS.csv`, then `pytest tests/test_person_modes.py tests/test_person_options_ui.py`.
