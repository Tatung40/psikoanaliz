Subject: equate 2.0.9: cblse returns a mis-scaled variance; cov.freqtab ignores nondefault margins

Dear Dr. Albano,

Two small issues in equate 2.0.9 (CRAN; also current talbano/equate HEAD), each with a one-line fix and checks against independent references (attached: fix.patch, regression_and_reference.R, RESULTS.txt).

1) cblse (R/linear.R). `sigmay` is the pooled Y variance, but the code uses `sigmay^2` and returns a variance without a square root, with N = n1 + n2 even for unequal groups.
For independent groups with identical bivariate-normal population moments, the CB moments are equal-weight averages and the delta method gives
SE = sqrt(sigmay * (1 - rho) * (z^2 * (1 + rho) + 2) / Neff), Neff = 4 / (1/n1 + 1/n2).
No order effects alone is insufficient, and this unequal-size correction is not intended for heterogeneous population moments.
Example (variance 4, rho 0, z 0, 50 + 50): current .32, corrected .2828427. The corrected form matches a numerical delta-method reference to 6e-17 over 96 parameter combinations.

2) cov.freqtab (R/descriptives.R). Inside the loop, `i` (the position) is used where `margin[i]` is meant, in both `margin(x, unique(c(i, j)))` and `mean(x, i)`.
Default margins are unaffected, but `cov.freqtab(x, 2)`, `c(2, 1)` or `c(3, 1)` return wrong values (errors of 5–9 on a 3-margin example). With `margin[i]`, all cases match `cov()` on the raw data exactly.

Issue #5 and commit 4ca8b12 corrected the equivalent-groups function eglse, rather than cblse. The attached regression script now uses stopifnot assertions.

Kind regards,
Mehmet Taha Eser
