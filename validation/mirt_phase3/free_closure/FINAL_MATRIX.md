# Phase 3 free-asymptote final matrix

## Bound audit
R mirt 1.48 defaults: g,u ∈ [0,1]. Historical Phase 3 used [0,.5]/[.5,1].
Unidimensional evidence: R d=0.242 (item 22). Mathematical requirement: 0 ≤ c < u ≤ 1.
New free profiles: c ∈ [0, 0.999], u ∈ [0.001, 1]. Existing 10 tight-bound comparisons not re-run.

## Free-4PL 2D within diagnostic
Common-objective |dLL| = 3.18e-12. Hessian condition ~16082 (positive definite, ill-conditioned).
14/43 active constraints. Projected gradient 0.0019. Parameter drift is flat-ridge / weak identification, not optimizer error. No justified correction. FAIL stands.

## Results
| Profile | R | max\|Δθ\| | max\|ΔP\| | \|ΔLL\| | Decision |
|---|---|---|---|---|---|
| Free-c 3PL 2D within | conv 435 | 1.68e-4 | 3.13e-5 | 2.0e-8 | PASS |
| Free-c 3PL 3D between | conv 487 | 2.50e-5 | 2.25e-6 | 9.1e-10 | PASS |
| Free-c 3PL 3D within | NOT conv 3000 | 2.13e-2 | 8.77e-4 | 2.0e-6 | FAIL |
| Free 4PL 2D within | conv 2866 | 1.64e-3 | 3.65e-4 | 4.6e-7 | FAIL (ridge) |
| Free 4PL 3D between | conv 1634 | 1.73e-3 | 5.40e-5 | 5.6e-8 | FAIL (ridge) |
| Free 4PL 3D within | R in progress | — | — | — | IN PROGRESS |

## Mixed asymptotes
No predeclared comparison. Not certified. No calibration launched.

## References
Chalmers (2012) JSS 48(6) https://doi.org/10.18637/jss.v048.i06
Bock & Aitkin (1981) Psychometrika 46:443–459
Reckase (2009) Multidimensional Item Response Theory
