# Scientific contributions and boundaries
EserPsychometrics integrates existing psychometric software and implements additional validation, mathematical routines, input/identification checks, transparent withholding, reports and reproducibility. Distinguish scientific methods from their implementations.

- Univariate G-theory: external GeneralizIT/lme4 estimation; project-specific design mapping, input validation, coefficient and decision-study layer. Credit the original methods and engine.
- The G-theory page now computes ANOVA and Henderson components, expected mean squares and D studies in `core/gtheory.py`, a project implementation of the published equations; REML remains an lme4 estimate. The methods belong to their authors (Cronbach et al., 1972; Brennan, 2001; Henderson, 1953; Searle, Casella & McCulloch, 1992).
- MIRT and DIF: existing R/Python engines and project calculations; cite each actual engine and formula. Independent R comparison is numerical evidence, not a transfer of authorship.
- Multivariate G-theory work in PR #297 is separate pending integration; review its provenance, existing mixed-model equations and performance scope before claiming any novelty.
- Validation protocols, exact-estimand checks, numerical comparisons and reporting may be project contributions, subject to full provenance audit and literature review.

No claim that established REML, IRT, DIF, G-theory, PRMSE, VAR or optimization algorithms were invented by the project. No universal certification or novel-method claim follows from this document. Preserve all 699 original scientific statuses and historical failures.
