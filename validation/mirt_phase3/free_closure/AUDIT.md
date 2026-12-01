# Phase 3 free-asymptote closure

## Bound audit
R mirt 1.48 defaults: g,u ∈ [0,1] (verified). Historical Phase 3 used [0,.5]/[.5,1].
Unidimensional evidence: R produced d=0.242 (item 22), outside u≥.5.
Mathematical requirement: 0 ≤ c < u ≤ 1. The .5 split is not required.
New free profiles: c ∈ [0, 0.999], u ∈ [0.001, 1]. Existing 10 tight-bound comparisons not re-run.

## Results
| Profile | R | max\|Δθ\| | max\|ΔP\| | \|ΔLL\| | Decision |
|---|---|---|---|---|---|
| Free-c 3PL 2D within | conv 435 | 1.68e-4 | 3.13e-5 | 2.0e-8 | PASS (numerical) |
| Free-c 3PL 3D between | conv 487 | 2.50e-5 | 2.25e-6 | 9.1e-10 | PASS (numerical) |
| Free-c 3PL 3D within | R in progress | — | — | — | INCOMPLETE |
| Free 4PL 2D within | conv 2866 | 1.64e-3 | 3.65e-4 | 4.6e-7 | FAIL |
| Free 4PL 3D between | not started | — | — | — | NOT RUN |
| Free 4PL 3D within | not started | — | — | — | NOT RUN |

Free 4PL 2D within root cause: both converged; LL agrees (4.6e-7). Parameter/probability thresholds fail. Python started from R still drifts 1.57e-3. Flat ridge / weak identification. Not promoted.

## References
Chalmers (2012) JSS 48(6) https://doi.org/10.18637/jss.v048.i06
Bock & Aitkin (1981) Psychometrika 46:443–459
Reckase (2009) Multidimensional Item Response Theory
R mirt 1.48 ?mirt
