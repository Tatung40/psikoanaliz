# Recovery of the independent IRT audit of `a267328a`

Handoff for an independent re-audit. No certification status, prior, gate, tolerance, frozen protocol or archived record changes. No confidence
interval or p-value is added. Every audit counterexample was reproduced on `a267328a` before any code changed.

## 1. Result

| # | Finding | Status | Error before | Error after |
|---|---|---|---|---|
| 1 | Page EAP integrates a floored likelihood | Resolved for scores; item calibration keeps the floor (section 4) | 1.862 in EAP (3PL, 4PL, 9 items); 0.46 to 1.68 for PCM, GPCM, GRM, NRM | at most 3e-14 |
| 2 | Two shifted lattices can share their error | Resolved in two dimensions. In three dimensions resolved with refusals | 0.0230 EAP, 0.0091 SD, 0.0114 covariance, 0.0249 log mass | 1.0e-9, 5.1e-8, 1.0e-7, 5.0e-9 on the audit's 150 points |
| 3 | Weak nominal information read as a boundary or a wrong location | Resolved | 0.0042 on the page and 0.0276 in the solver (SE 5e6); 5.882 for 6.2745, called finite inside ±6 | 2.6e-9; 6.2745 reported as outside the bounds |
| 4 | 4PL refinement objective clipped, its derivative not | Resolved as an implementation defect. The c and d refusals stay | 14.04, 19.37, 23.03 in log likelihood at 9, 17, 31 items | 0 to 16 digits; score equals the 40-digit derivative to 2e-15 |
| 5 | GRM information in the tails | Resolved | 100% relative (up to 6e-10 absolute) | replaced values: at most 8e-15 relative; library values kept only within 1e-10 |
| 6 | Independent check of five 3PL calibrations incomplete | Resolved for these five | five of five base R runs ended with code 1; one parameter 0.74 away | five of five end with code 0; largest distance 1.8e-6 |
| 7 | Mask declaration ambiguous; diagnostic fields inconsistent | Resolved | "observed total" also describes a form chosen from the answers; a placeholder 0 as KKT residual | condition states the total of the same fixed form; the residual is computed; uniqueness claimed only when proved |
| 8 | One test compares a Windows path with slashes | Corrected; not run on Windows here | failure on Windows | `as_posix()`; checked with `PureWindowsPath` |

## 2. Root causes and corrections

**1. EAP.** Python mirt 1.2.0 replaces every category probability below 1e-10 by 1e-10. GH121, GH241 and GH481 integrate the same wrong function, so they agree
(3e-13) and the check cannot see it. `core/irt_exact_eap.py` sums phi(t) L(t) on h Z with log probabilities. With D_j the range of the category slopes,
|p_jk(t+iv)| <= p_jk(t) sec(D_j v/2)^m, m = 2 for GRM, else 1; it holds for 3PL and 4PL because c >= 0 and 1-d >= 0. The relative error of each moment is then at
most 2 exp(d^2/2) prod_j sec(D_j d/2)^m / (exp(2 pi d/h) - 1) plus a normal tail (Trefethen & Weideman 2014, theorem 5.1; `validation/masked_eapsum`).
A library value within 1e-6 of this posterior stays bit for bit. Any other value is replaced and labelled, and the page and the reports say for how many persons.
The registered GH121/241/481 check is unchanged. Where it refuses, the exact posterior is now shown for all eight models. Before, only 1PL to 4PL had such a route.

**2. Several dimensions.** By Poisson summation a lattice sum has one error term per dual vector k. Shifting by h/2 on every axis multiplies it by (-1)^(k1+k2): (1,1) keeps
its sign, so both lattices agree and are wrong together. `core/irt_multidim_modes.py` no longer uses agreement. For each k the contour moves along the axis with the
largest |k_i|: the term is at most exp(eta' S^-1 eta/2 + sum_j m_j log sec(D_j(eta)/2) - 2 pi c |k_i|/h_i). Spacings follow from this bound. log p is concave, so tangent planes on a
net of directions bound the mass outside the lattice. The reported check is a bound on the error, no longer a difference. Limit 1e-4 and node budget 60,000 are unchanged.
Rounding is not part of the bounds in 1 and 2; an allowance is added in 1.

**3. Weak information.** `|score| <= 1e-5` says nothing about location when the information is 4e-14. The root is now bracketed by a sign change of the score. A library MLE or MAP counts
as verified only if the exact score changes sign within the existing agreement limit of 1e-3 around it.

**4. 4PL refinement.** The value used max(P, 1e-12), the gradient did not, so L-BFGS-B received two different functions. Both now come from log P and log(1-P). A result also needs a projected
gradient of at most 1e-5 per person. This corrects the objective only. It is no evidence that c or d are identified: with known ability the smallest
eigenvalue of the item information falls from 0.8 to 1e-8 as d-c falls from 0.7 to 1e-4 and is 0 at d = c, and the 4PL ML refusals in
`validation/exact_integration` (section 5) stand.

**5. Information.** The library drops categories with P <= 1e-10; where one category has nearly all the probability, the dropped ones carry the information. Now
I = a^2 sum_k P_k (w_k + w_(k+1)), w = F(1-F), for GRM and I = sum_(c<d) P_c P_d (a_c-a_d)^2 for PCM, GPCM, NRM: nonnegative terms, no cancellation. A library value within 1e-10 relative stays bit for bit (its own
rounding reaches 1.2e-11). The same forms and the same rule serve the two- and three-dimensional GRM and NRM tables. `core/irt_multidim.py` is pinned by archived evidence and unchanged; the page step after it writes the tables.

**6. 3PL.** The earlier script gave `nlminb` no curvature and asked for tolerances below rounding. `calibration.R` starts cold, uses its own quadrature, score and curvature, and finishes in
curvature-scaled coordinates. All free scores are below 1e-8 per person, scores at c = 0 are negative and the scaled free curvature is positive definite.
In production the bound factor exp(-2 pi w/h) became 1/(exp(2 pi w/h) - 1), the exact one, and the solution on the finer rule passes the same curvature audit as the first.

**7. Declaration.** Condition: for every fixed set of items m, P(answered form = m | ability, total on m) is constant in ability. Counterexample to the old wording: of two equal items
only the larger answer is kept. Given the kept total the choice is certain, yet the score is wrong by more than 0.2.
GRM WLE now attempts a uniqueness proof with |f'''| <= sum a^3/(3 sqrt 3) + 26.25 max a^3; otherwise the row says that uniqueness was not proved.

## 3. Independent agreement

`REFERENCE.csv` holds 140 values from mpmath with 40 digits (60 for information). None of the three programs uses application code.

| Quantity | Base R 4.3.3 | R mirt 1.48 and 1.49 |
|---|---|---|
| EAP, SD: PCM, NRM (10, 31, 61 items), Rasch 100 | 4e-15 | 4e-15 |
| EAP, SD: 2PL, 3PL, 4PL, GRM, GPCM | 4e-15 | **wrong by 0.83 to 1.86** |
| EAP, SD in two dimensions | 1e-15 | 7e-12 |
| Information, relative | 8e-15 | 4e-6 (GRM), 4e-3 (NRM), 3e-6 (GPCM) in the tails |
| 4PL log likelihood on 61 nodes | 1e-15 relative | **wrong by 15.0** |

R mirt 1.48 and 1.49 have a probability floor of their own. Their agreement with an old result was therefore no proof, and their disagreement here is no counterevidence.
For finding 3 base R confirms the exact scores to 2e-11 (`weak.R`, `WEAK.csv`). Both versions return an infinite score for slopes (0, .001, .002) and .69 for 6.2745; 1.48 also
for slopes (0, -1, 1), which 1.49 solves. The 1.49 run used a separate library and is recorded separately.

`adversarial.py`, random items on one direction, exact reference by a one-dimensional integral:

| Dimensions | Cases | Withheld | Largest error | Largest bound | Error above bound |
|---|---|---|---|---|---|
| 2 | 839 | 0 | 1.0e-7 | 5.1e-6 | 0 |
| 3 | 675 | 63 (8 with every slope below 10) | 2.6e-6 | 4.4e-5 | 0 |

The previous rule reached errors of 0.055 and 0.067 in the same search and withheld more three-dimensional cases.

## 4. Found in addition, and limitations

- **Rasch, 61 nodes (new).** The Rasch page had no node check. Largest EAP error in 500 simulated persons: 3e-6 at 40 items, 1.2e-4 at 60, 0.0033 at 100, 0.034 at 200. Same correction and label.
- **Model comparison page (new).** Its EAP used the library's default of 49 nodes, off by up to 1.5e-4 for PCM in one simulated data set. In the shipped examples of the exact
  golden-master comparison, 24 (GRM), 248 (PCM) and 276 (GPCM) persons change by up to 2.7e-4; NRM and every other output are identical. Those rows are declared there as an intended
  change, and a test shows for each that the old value was off by more than 1e-6 and the new one matches Simpson's rule. Same correction. The browser check
  `validation/browser_e2e_polytomous_dif.py` used the same 49 nodes as its reference; it now uses 241, which agree with the exact posterior to 4e-14. Its limit of 1e-6 is unchanged.
- **3PL/4PL and RSM pages with several factors (new).** They scored on the calibration nodes. Same correction; the node values stay in the table `EAP_fixed_grid`.
- **Calibration still uses the library's floor.** The EM of Python mirt is unchanged. Archived 4PL fits agreed with the exact likelihood to 2e-12, but no general guarantee exists for sparse, steep items.
- Three-dimensional scores with steep items may be withheld. Above 5,000 (2-D) or 1,000 (3-D) patterns the fixed grid stays and is named.
- 4PL ML remains refused where c or d are not identified. The three steep 3PL data sets, the case refused at 161 nodes and all c and d intervals remain refused.
- Scores are conditional on known items. No coverage, sampling or model-fit claim. The mask condition cannot be tested with the data.
- The DIF engine is outside this work and unchanged.
- The replay script of a page covers Python. No R replay exists for the exact scores. Pages were run in Streamlit's test harness;
  the comparison page also in Chromium for GRM, PCM, GPCM and NRM.

## 5. Reproduce

```
cd validation/irt_audit_recovery
python cases.py                                   # ITEMS.csv
python reference.py                               # REFERENCE.csv, needs mpmath, about 3 minutes
Rscript check.R base BASE_R.csv
R_LIBS=<library with mirt 1.48> Rscript check.R mirt MIRT_1.48.csv
R_LIBS=<library with mirt 1.49> Rscript check.R mirt MIRT_1.49.csv
R_LIBS=<library with mirt 1.48> Rscript weak.R
Rscript calibration.R DATA.csv ../exact_integration/POINTS.csv 3pl_500x15_5 OUT.csv
cd ../.. && PYTHONPATH=. python validation/irt_audit_recovery/adversarial.py 2 101 50
pytest tests/test_audit_recovery.py
```

`DATA.csv`: the matrix of `validation.irt_recovery.natural.CASES[case][2]()` without header, missing as -1.
