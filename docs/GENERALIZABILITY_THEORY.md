# Generalizability Theory module

Engine `core/gtheory.py`; tables, figures, Word report and R code `reports/gtheory_outputs.py`; page `ui/gtheory_view.py`; REML bridge `scripts/gtheory_reml.R` (R lme4 2.1-0). Numerical evidence: `validation/gtheory_rebuild/`.

## Model

An observed score is a sum of independent effects. The effects of a design are the sets of facets that are closed under nesting: if r is nested in i, every effect with r also has i. The highest-order effect is confounded with error unless the cells have replicated observations. The same rules give the effects, degrees of freedom, expected mean squares and error roles of all designs, so no design has its own formulas.

Designs offered by name: p×i, p×r, i:p, p×i×r, p×(r:i), p×(i:r), (r:p)×i, (i:p)×r, r:(p×i), r:i:p, i:r:p, (p:i)×r, (p:r)×i, p:i:r, p:r:i, p:(i×r), p×i×r×o, p×(r:i)×o, p×(i:r)×o, p×(r:(i×o)), p×(r:i:o). A custom design may have up to four facets besides persons with any acyclic nesting. Each may have replicated observations and, where identifiable, fixed facets.

## Estimators

| Estimator | Data | Method |
|---|---|---|
| ANOVA, balanced | complete, equal numbers of levels | sums of squares solved against their expected mean squares |
| ANOVA, Henderson I | unbalanced, random facets only | uncorrected sums of squares of the cell totals with exact expectations |
| ANOVA, Henderson III | unbalanced, random or mixed | sequential reductions in sums of squares, fixed effects first |
| REML | any identifiable data | R lme4; accepted only after a separate evaluation of the restricted score and information |

The page computes ANOVA and REML side by side and labels every result with its estimator. When one of them cannot be computed, its reason is shown; the other never takes its place. In a D study the user chooses which set of components is used.

REML acceptance: at the returned point the Newton decrement must be at most 0.01 standard error, zero components must have a non-positive score, and the observed information of the positive components must be positive definite. When the lme4 optimizer stops short of the maximum, Fisher scoring on the same restricted likelihood continues from its solution. The number of steps is reported and the same acceptance rule applies. Data with more than the documented number of random-effect columns cannot be checked this way; there, lme4's own convergence diagnostics must be clean.

## Reported quantities

- G study: SS, df, MS, EMS (with exact coefficients for unbalanced data), raw components including negative ANOVA estimates, the values used in coefficients (negative values set to zero), percentages.
- Uncertainty: standard errors from the quadratic-form variance (ANOVA; for balanced data the unbiased 2MS²/(df + 2) of each mean square) or the expected information (REML); Satterthwaite intervals, with the exact χ² interval for the residual of balanced or sequential ANOVA; an F interval for Eρ² where one mean-square ratio gives it exactly; optional profile-likelihood intervals for REML.
- Errors and coefficients: universe-score variance, relative and absolute error variance and SEM, Eρ², Φ, and Φ(λ) for a cut score.
- D study: all combinations of facet sizes, required number of levels, componentwise minimal designs, and the cheapest design or the best design within a budget. The search is exhaustive over the listed candidate sizes. Nested levels are counted in every parent, so r:i with 3 items and 2 raters needs 6 raters.
- Multivariate: variance and covariance components for linked and independent facets from expected mean products, universe-score correlations, and composite coefficients. A matrix that is not positive semidefinite is reported and gives no composite. REML covariances for p×i with missing cells remain an experimental, covariance-only method.

## Fixed facets and strata

A fixed facet is averaged over its observed levels. Its interaction with persons, divided by the number of levels, belongs to the universe score. If this interaction is confounded with error (p×i with i fixed and one observation per cell), no coefficient is given. When persons are nested in a facet, the user chooses between comparisons within strata and across strata.

## Limits

- Intervals and standard errors assume normal effects. Satterthwaite intervals can depart from nominal coverage with few levels. Numerical agreement with R says nothing about coverage.
- Missing cells are treated as ignorable.
- Coefficients from unbalanced data refer to a balanced design with the harmonic mean number of levels per person.
- No F tests or p-values of variance components are reported.
- Φ(λ) needs designs in which persons are not nested and all facets are random.
