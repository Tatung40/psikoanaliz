# Linking and equating review

Parent e7b44f4cc72884464b358b310ea5e9f879b0d3b6. Prospective numerical checks only.
Keep the original Policy D evidence and failed comparisons. No new inference.
Run the existing reference, gap and final R scripts unchanged on their committed
inputs. Use their original comparison scripts and tolerances. Retain upstream
warnings, nonconvergence, endpoint conventions and exclusions.

For fixed 4PL and rating-scale parameters use an independent base R calculation.
X to Y uses theta_Y = A theta_X + B. Use D=1.7, the 41-point standard normal
grid on [-4,4], positive scale, unaltered lower and upper asymptotes. For the
rating scale use unit slopes, first step zero, a common step vector within
each form and only a location shift. Use all common identifiers. Check exact
affine and perturbed anchors, both directions of the curve objective, probability
invariance, moment constants and both conversions. Compare against independent
minimization on log A, conditional score polynomial products and continuized
percentile inversion. Require successful convergence, local positive curvature
and matching estimands. Apply existing 1e-5 constant and 1e-4 score limits,
1e-9 for probabilities. Reject invalid domains and unidentifiable criteria.
4PL true-score inversion is restricted to attainable expected scores. Never
infer population coverage or attach SEs from the point checks.

Exercise uploaded and explicitly selected example data, intent invalidation,
independent sessions, both languages, actual downloads and numerical replay.
No historical records or gates are amended.

Additional discrimination checks before running fixed-slope comparisons

The failed free-slope comparisons on 1PL and PCM remain recorded. Check
their actual A=1 paths directly with independent base R, for mean shift
and each one- and two-way curve criterion. Require 1e-5 for the intercept
and 1e-4 for true/observed conversions using the same endpoint convention.
For the four nonconverged equateMultiple 1PL examples check the restricted
IRF/TRF objectives by independently optimizing only the two shifts, with
normal Gauss–Hermite weights from Golub–Welsch. Compare both the original
a=1/D reference and the unit-slope UI design. Require positive curvature,
reference convergence and max shift error at most 1e-6. Keep those
comparisons separate from the package discrepancy, regardless of outcome.
