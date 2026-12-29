# Numerical validation of the generalizability engine

`PROTOCOL.json` was committed before any result was evaluated; its tolerances are unchanged. `EVIDENCE.json` holds the comparison of all designs, `EVIDENCE_EXTRA.json` the multivariate, interval, cut-score and package comparisons. Each file records the software versions; `EVIDENCE.json` also records the hash of the engine.

| | Data sets | Comparisons | Above tolerance |
|---|---|---|---|
| Designs × estimators | 206 | 33343 | 1 (traced, below) |
| Multivariate, exact intervals, Φ(λ), packages | 24 + 32 limits + 36 cut scores + 4 | 1829 | 0 |

## Run

```
python validation/gtheory_rebuild/cases.py OUT/cases [PART PARTS]
Rscript validation/gtheory_rebuild/reference.R OUT/cases [PART PARTS]
python validation/gtheory_rebuild/compare.py OUT/cases validation/gtheory_rebuild/EVIDENCE.json
python validation/gtheory_rebuild/extra.py OUT/extra
Rscript validation/gtheory_rebuild/extra.R OUT/extra
python validation/gtheory_rebuild/extra.py --compare OUT/extra validation/gtheory_rebuild/EVIDENCE_EXTRA.json
```

`reml_checks.py` holds the tests that need R (REML, the downloaded R code and REML on the page). `pytest validation/gtheory_rebuild/reml_checks.py` fails where lme4 2.1-0 is missing; the G-theory workflow runs it.

Run from the repository root with `PYTHONPATH=.`. The output directories must be empty. VCA, gtheory and gtheoryr are used where installed.

## Data sets

Every design: balanced data with positive components; balanced data with a negative ANOVA component or a REML boundary; missing cells and unequal nesting (Henderson I and III); replicated observations; the regular data multiplied by 10⁶ and 10⁻⁶ and shifted by 10⁶. Designs that allow one: a fixed facet, balanced and unbalanced. Persons nested in a facet: within and across strata.

## References

The R code shares nothing with the engine. ANOVA: sums of squares and expectations from explicit projection matrices, `anova(lm())` and VCA 1.5.2. REML: a dense Newton solver in base R and a separate lme4 fit with another optimizer. Coefficients: the definition of universe score and error applied to each effect. Optimisation: enumeration of all candidates.

## Largest discrepancy, ANOVA

Relative to the natural scale given in the protocol.

| Design | SS, df, MS | EMS | Components, % | SE | CI | Errors, SEM, Eρ², Φ | Optimum |
|---|---|---|---|---|---|---|---|
| p x i | 2e-15 | 3e-15 | 2e-15 | 1e-14 | 1e-14 | 2e-15 | exact |
| p x r | 2e-15 | 2e-15 | 3e-12 | 1e-14 | 2e-14 | 1e-15 | exact |
| i:p | 1e-15 | 7e-16 | 4e-15 | 9e-15 | 6e-15 | 2e-15 | exact |
| p x i x r | 3e-15 | 4e-15 | 7e-15 | 8e-13 | 1e-12 | 1e-15 | exact |
| p x (r:i) | 3e-15 | 4e-15 | 2e-15 | 9e-14 | 1e-12 | 1e-15 | exact |
| p x (i:r) | 2e-15 | 5e-15 | 3e-15 | 5e-14 | 5e-14 | 9e-16 | exact |
| (r:p) x i | 3e-15 | 2e-15 | 8e-15 | 1e-13 | 2e-13 | 2e-15 | exact |
| (i:p) x r | 2e-15 | 2e-15 | 2e-15 | 7e-14 | 3e-13 | 1e-15 | exact |
| r:(p x i) | 2e-15 | 2e-15 | 2e-15 | 3e-14 | 1e-14 | 4e-15 | exact |
| r:i:p | 4e-15 | 1e-15 | 3e-15 | 8e-15 | 7e-15 | 1e-15 | exact |
| i:r:p | 3e-15 | 1e-15 | 2e-15 | 2e-14 | 1e-13 | 2e-15 | exact |
| (p:i) x r | 3e-15 | 3e-15 | 8e-15 | 3e-14 | 6e-14 | 8e-16 | exact |
| (p:r) x i | 2e-15 | 3e-15 | 2e-15 | 4e-14 | 3e-14 | 1e-15 | exact |
| p:i:r | 2e-15 | 2e-15 | 2e-15 | 2e-14 | 9e-15 | 2e-15 | exact |
| p:r:i | 3e-15 | 5e-15 | 4e-15 | 3e-14 | 2e-14 | 2e-15 | exact |
| p:(i x r) | 2e-15 | 4e-15 | 6e-15 | 1e-14 | 5e-14 | 2e-15 | exact |
| p x i x r x o | 2e-15 | 2e-14 | 2e-15 | 6e-13 | 1e-11 | 4e-15 | exact |
| p x (r:i) x o | 4e-15 | 1e-14 | 8e-15 | 2e-12 | 9e-12 | 5e-15 | exact |
| p x (i:r) x o | 4e-15 | 1e-14 | 2e-15 | 2e-12 | 2e-11 | 4e-15 | exact |
| p x (r:(i x o)) | 4e-15 | 1e-14 | 2e-15 | 4e-13 | 2e-12 | 3e-15 | exact |
| p x (r:i:o) | 2e-15 | 6e-15 | 3e-15 | 3e-14 | 6e-13 | 3e-15 | exact |

## Largest discrepancy, REML

| Design | Components, % | Components vs lme4 | REML = ANOVA | SE | Mean, log-lik. | Errors, SEM, Eρ², Φ | Optimum |
|---|---|---|---|---|---|---|---|
| p x i | 8e-08 | 3e-06 | 8e-08 | 3e-07 | 1e-07 | 2e-15 | exact |
| p x r | 2e-08 | 5e-06 | 2e-08 | 1e-07 | 3e-08 | 1e-15 | exact |
| i:p | 5e-08 | 1e-05 | 7e-09 | 6e-08 | 6e-08 | 2e-15 | exact |
| p x i x r | 6e-07 | 1e-05 | 6e-07 | 2e-06 | 2e-06 | 2e-15 | exact |
| p x (r:i) | 2e-07 | 4e-05 | 2e-07 | 4e-07 | 1e-07 | 1e-15 | exact |
| p x (i:r) | 2e-07 | 8e-06 | 7e-08 | 4e-07 | 2e-07 | 1e-15 | exact |
| (r:p) x i | 7e-07 | 4e-05 | 7e-07 | 1e-06 | 8e-07 | 2e-15 | exact |
| (i:p) x r | 2e-07 | 6e-06 | 2e-07 | 4e-07 | 2e-07 | 1e-15 | exact |
| r:(p x i) | 5e-08 | 1e-05 | 5e-08 | 9e-08 | 7e-08 | 3e-15 | exact |
| r:i:p | 5e-08 | 6e-06 | 5e-08 | 1e-07 | 1e-07 | 2e-15 | exact |
| i:r:p | 5e-08 | 2e-05 | 3e-08 | 6e-08 | 7e-08 | 2e-15 | exact |
| (p:i) x r | 2e-07 | 2e-06 | 2e-07 | 6e-07 | 3e-07 | 1e-15 | exact |
| (p:r) x i | 1e-07 | 9e-06 | 1e-07 | 7e-07 | 6e-07 | 7e-16 | exact |
| p:i:r | 6e-08 | 4e-06 | 4e-08 | 2e-07 | 2e-07 | 1e-15 | exact |
| p:r:i | 8e-08 | 3e-06 | 8e-08 | 3e-07 | 3e-07 | 2e-15 | exact |
| p:(i x r) | 5e-08 | 4e-06 | 5e-08 | 3e-07 | 2e-07 | 2e-15 | exact |
| p x i x r x o | 1e-06 | 2e-04 (1 traced) | 7e-07 | 2e-05 | 3e-06 | 2e-15 | exact |
| p x (r:i) x o | 5e-07 | 1e-05 | 5e-07 | 2e-06 | 1e-06 | 5e-15 | exact |
| p x (i:r) x o | 1e-06 | 1e-05 | 2e-07 | 4e-06 | 3e-06 | 6e-15 | exact |
| p x (r:(i x o)) | 7e-07 | 4e-05 | 7e-07 | 3e-06 | 2e-06 | 6e-15 | exact |
| p x (r:i:o) | 5e-07 | 2e-05 | 2e-07 | 2e-06 | 1e-06 | 5e-15 | exact |

The reported coefficients, errors and SEM of an estimator are compared at that estimator's components, so their discrepancy excludes the difference of the components.

## Other comparisons

| Output | Comparisons | Largest discrepancy |
|---|---|---|
| Multivariate covariance components (12 designs, linked and independent facets) | 620 | 8e-14 |
| Mean products | 384 | 1e-13 |
| Universe, relative and absolute error matrices | 348 | 8e-14 |
| Universe-score correlations | 116 | 3e-13 |
| Composite variances and coefficients | 115 | 5e-14 |
| Composite against a univariate analysis of the composite score | 14 | 3e-14 |
| Exact F limits of Eρ² | 32 | 4e-15 |
| Φ(λ) | 36 | 1e-15 |
| R gtheory 0.1.2, components and coefficients (REML) | 21 | 3e-05 |
| R gtheoryr 0.2.0, components and coefficients | 18 | 9e-16 |
| GeneralizIT 0.1.2, components | 15 | 4e-13 |
| GeneralizIT 0.1.2, coefficients (printed with four decimals) | 6 | 4e-05 |

## Traced disagreements

- **Case 152** (p×i×r×o, replicated, REML). The separate lme4 fit gives σ²(o) = 9.72624, the engine 9.72899, a difference of 1.7e-4 of the total variance against a tolerance of 1e-4. The log-likelihood of that lme4 fit (−558.8454707630) is below the engine's (−558.8454707274), and the base R Newton solver gives 9.72898. The likelihood is nearly flat in this direction: σ²(o) has two levels and a standard error of 14. The comparison stays counted as a failure.
- The same case exposed a defect of the engine during validation: the lme4 optimizer had stopped short of the maximum and the result was refused. Fisher scoring now continues from the lme4 solution, under the unchanged acceptance rule.
- **R gtheory with a facet column named i.** The package finds the divisors of a D study by searching the facet name inside the source name, so `i` also matches `Residual` and the residual is divided twice. For the p×i data the package gives Eρ² = 0.950 where 0.827 is correct (R gtheoryr and the formula of the coefficient agree with 0.827). With names that do not occur in that word the results agree.

## Not claimed

Agreement of numbers is not evidence for the coverage of intervals or for non-normal data. Missing cells are treated as ignorable. Covariance-only REML for p×i (`core/multivariate_reml.py`) keeps its earlier experimental status and evidence.
