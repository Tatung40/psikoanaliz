# Accurate integration in IRT calibration and multidimensional person scoring

> Later work: `validation/irt_audit_recovery` replaces the lattice agreement check of section 2 by a proved bound and repeats the base R calibrations of section 3 with
> convergence. The text and tables below record the state at that time.

Handoff for independent review. Nothing here changes a certification status, prior, threshold, frozen protocol or archived record. No confidence
interval or p-value is added.

**Dependency chain.** `main` 681a9094 (merge of #328) → 7eb4fb33 (exact 1PL–4PL person scores, `validation/binary_modes`) → this work, on the same branch.

## 1. Corrected defects

| # | Defect | Where | Effect before | After |
|---|---|---|---|---|
| 1 | Five 3PL ML fits refused because GH61 is too coarse for steep items | `core/irt_observed_binary.py` | No result | Optional trapezoidal rule with a proved error, separate label `observed-binary-newton-louis-v1+natural-space-1+trapezoid-1`. GH61 stays the default and still refuses |
| 2 | Multidimensional EAP and posterior SD depend on a fixed grid of 5 to 21 nodes per axis (default 9 in two dimensions) | `core/irt_multidim.py::report` | Table below | `core/irt_multidim_modes.py::refine`; the old table is kept as `EAP_fixed_grid` |
| 3 | GRM WLE withheld for items with different numbers of categories | `core/irt_person_modes.py::solver` | No score | Solved with the same proof limit (1e-6 in the objective) |
| 4 | English Word reports drew the array field names `dtype`, `bdata` instead of the data for line and scatter charts; a heatmap stopped the report | `ui/i18n.py::figure` | Wrong or missing chart in every English Word report with NumPy-based Plotly charts | Numbers decoded; heatmap picture identical to the Turkish one |
| 5 | A caption changed in 7eb4fb33 was shown as a warning box and failed `tests/test_presentation.py` in CI | `ui/irt_python_library_view.py` | CI failure | Original caption restored |

`tests/test_mirt_missing.py` now compares the archived R scores, which used the fixed grid, with `EAP_fixed_grid`. Its tolerance of 0.001 is unchanged.

## 2. Derivations

**Trapezoidal rule.** For P = c + (d−c)σ(a(θ−b)) and |Im θ| ≤ w = π/(2 max a), |P| ≤ c+d and |1−P| ≤ 2−c−d. By theorem 5.1 of Trefethen & Weideman (2014)
one pattern's marginal is wrong by at most 2 ∏max(c+d, 2−c−d) e^{w²/2}/(e^{2πw/h}−1), plus normal tails beyond 9. `Engine.quadrature_error` sums
−log(1−error/marginal) over persons. The step is halved from 1/16 until this is ≤ 1e-8. A neutral start and half the step must repeat the solution.

**Multidimensional posterior.** For 2PL, GRM, PCM, GPCM, NRM and bifactor models log L is concave, so with a normal prior the MAP is unique. With
θ = MAP + Au, AAᵀ = inverse curvature, the rule sums over hZ^q in |u| ≤ R. A second lattice shifted by h/2 is an independent rule; together they cancel the
leading error term. R grows until the density on the rim is below 1e-10, and h shrinks until both lattices agree within 1e-4 in every mean, SD and log
marginal. This check is numerical, not a proved bound. The real error against the references is about 1e-7 or less.

**GRM WLE.** An item with fewer categories is the limit of one whose extra thresholds go to infinity. The bound f'' ≥ −Σa²/2 − ¾max a² survives that limit, so
on a cell of width h the objective exceeds its larger end value by at most (bound)h²/8.

## 3. Before and after

Five calibrations. Base R (`calibration.R`) uses Gauss-Legendre panels, its own score and a cold start; see `CALIBRATION_R.csv`.

| Case | logL (Python = R) | Largest slope | c = 0 | Proved error | Interior score/N in R |
|---|---|---|---|---|---|
| 3pl_1000x10_5 | −4930.131152 | 7.98 | 4 | 3.7e-11 | 5.2e-11 |
| 3pl_500x15_4 | −3762.868414 | 9.26 | 6 | 6.3e-11 | 3.3e-10 |
| 3pl_500x15_5 | −3640.948839 | 5.95 | 4 | 6.2e-11 | 4.2e-10 |
| 3pl_500x15_7 | −3797.007188 | 5.42 | 7 | 5.7e-11 | 1.3e-11 |
| 3pl_500x15_8 | −3611.772582 | 4.98 | 2 | 8.6e-11 | 1.7e-14 |

All five have guessing values on the boundary c = 0 with a negative score there, so no covariance is given.

The cold start in R ends at the same log likelihood (within 1e-7) and within 0.0022 of every parameter in four cases. In 3pl_1000x10_5 it was still climbing when its
restart limit ended the run, at −4930.131998, 0.0008 lower, with one parameter 0.74 away. For that case the evidence is that the Python solution is stationary in R's own
likelihood and that two different Python starts reach it.

Fixed grid of the multidimensional page, 300 simulated persons, 2 dimensions (`fixed_grid.py`, `FIXED_GRID.csv`). The page default is 9 nodes.

| Data | Nodes per axis | Largest EAP error | Largest SD error | Persons with EAP error > 0.01 | Largest slope change against 38 nodes |
|---|---|---|---|---|---|
| 2PL, 20 items, mean slope 1.5 | 9 / 15 / 21 | 0.027 / 0.002 / 0.0002 | 0.040 / 0.003 / 0.0003 | 203 / 0 / 0 | 0.03 / 0.005 / 0.001 |
| 2PL, 40 items, mean slope 2.2 | 9 / 15 / 21 | 0.25 / 0.12 / 0.07 | 0.23 / 0.14 / 0.08 | 296 / 285 / 230 | 0.59 / 0.23 / 0.10 |
| GRM, 16 items, mean slope 1.8 | 9 / 15 / 21 | 0.18 / 0.05 / 0.02 | 0.19 / 0.07 / 0.02 | 297 / 216 / 16 | 0.22 / 0.06 / 0.04 |

MAP was already correct within 3e-8. The item fit uses the same grid, so its log likelihood at the same items was wrong by up to 12.5. The new step corrects the
person scores, **not the item estimates**. The page now shows the accurate log likelihood beside the fixed-grid one and offers 31 and 41 nodes for two dimensions. The
default of 9 nodes is unchanged; raising it changes default results and is a decision for the owner.

## 4. Independent agreement

| Output | Reference | Largest difference |
|---|---|---|
| EAP, posterior SD, log marginal: 2PL, GRM, GPCM, NRM; 36 adversarial rows | base R, product rule, step 0.05 | 4.6e-7 |
| EAP, posterior SD: 2PL, GRM | R mirt 1.48, 121 nodes per axis | 1.7e-7 |
| MAP | base R `optim` | 3.4e-7 |
| GRM WLE and SE, 60 rows with 2 to 5 categories mixed | base R grid and `optimize` | 3.1e-8 |

## 5. Audited, no change needed

- **Probability floor in calibration:** library and exact GH61 log likelihood agree to 2e-12 in four 4PL fits. The floor harms person scores, not these fits.
- **4PL MAP:** the existing optional Newton solution is stationary; accurate integration moves it by at most 7.5e-5 and its SDs by 0.014%. EM stops 0.002 away.
- **4PL ML:** refused in all three simulated sets. Two starts end at log likelihoods that differ by 3e-4 to 0.4, with up to 3 d values at 1 and 5 c values at 0, and the
  smallest interior curvature is −0.02 to 0.01 against 1e4 for the largest. The maximum is too flat to locate. The refusal stands and no c or d interval is offered.
- **M2:** GH61 is exact to six decimals for slopes up to 1.9 and wrong by 0.004 (54.829 for 54.825) at slope 5.
- **Haebara and Stocking-Lord:** 48 simulated linkings; two other starts never gave a lower criterion than the default start.
- **Item information:** library values agree with 50-digit arithmetic except GRM at slope 4 or more and |θ| = 6, where the true value is below 1e-10.
- **Multidimensional WLE:** remains limited to the two registered GPCM profiles. No general estimand was validated.
- **DIF:** read only; not changed.

## 6. The three steep 3PL cases stay refused

Profile log likelihood over the steepest slope, all other parameters re-estimated (`steep_profile.py`, `STEEP_PROFILE.csv`):

| Case | Slope 8 | Slope 20 | Slope 35 | Slope³ × derivative / 2 at slope 20 and 35 |
|---|---|---|---|---|
| 3pl_1000x10_3 | −4911.2308 | −4911.1661 | −4911.1568 | 5.4, 5.6 |
| 3pl_500x15_0 | −3649.3515 | −3649.2257 | −3649.2051 | 12.3, 12.1 |
| 3pl_500x15_1 | −3634.6020 | −3634.4956 | −3634.4782 | 10.0, 10.7 |

The profile rises at every slope reached. A logistic curve approaches a step function with an error of order 1/slope² in the marginal likelihood, so the profile should behave as
L∞ − C/slope² with C equal to the last column. That column is positive and nearly constant: the supremum lies at infinite slope along this path, and these data
probably have no finite 3PL estimate. This is numerical evidence up to slope 35 or 45, not a proof.

## 7. Limitations

- Accurate multidimensional scores: 2 dimensions up to 5,000 and 3 dimensions up to 1,000 distinct patterns. Otherwise the fixed grid stays and the page says so.
- 3PL and 4PL multidimensional models, the restricted and testlet engines and the high-precision bifactor route still use their fixed grids. Their log L is not concave or
  was not examined.
- On the multidimensional page, choosing WLE for a model outside the two registered profiles still removes the replay script (already so in 7eb4fb33).
- The new 3PL route needs the option for searching outside the library limits. It gives no interval and no linking.
- The archived R comparison of multidimensional EAP refers to `EAP_fixed_grid`.

## 8. Upstream candidates (nothing was reported)

- Python mirt 1.2.0: probabilities clipped at 1e-10 in the person log likelihood; fixed grids for multidimensional EAP without an accuracy check.
- R mirt 1.48: WLE can stop at a lower local maximum (`validation/binary_modes`).

## 9. Reproduce

```
python validation/exact_integration/multidim_fixture.py
Rscript validation/exact_integration/multidim.R MULTIDIM_ITEMS.csv MULTIDIM_ROWS.csv MULTIDIM_R.csv [R library with mirt 1.48]
Rscript validation/exact_integration/graded_wle.R GRM_UNEQUAL.csv GRM_UNEQUAL_R.csv
Rscript validation/exact_integration/calibration.R DATA.csv POINTS.csv 3pl_500x15_5 OUT.csv
python validation/exact_integration/fixed_grid.py 2PL 40 2.2
python validation/exact_integration/steep_profile.py 3pl_1000x10_3
pytest tests/test_exact_integration.py
```

`DATA.csv` is the response matrix of `validation.irt_recovery.natural.CASES[case][2]()` without header, missing written as -1.

## 10. Release readiness

Ready for scientific review, not for release. No merge, deployment or certification follows from this document.
