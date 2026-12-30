# Code provenance register — initial reviewed scope
Baseline: 8d12ff5271dcd248951933308128af29fb05dc7d. Classification describes observed code or documentation, not a complete originality finding.

| Path | Observed origin / role | Remaining verification |
|---|---|---|
| core/generalizability.py | GeneralizIT adapter; centering/scaling, input preparation, output contracts | Compare copied/adapted fragments against exact upstream |
| scripts/gtheory_reml.R | lme4::lmer API bridge; existing file states no facet implementation copied | Validate source history and external fragments |
| core/generalizability_advanced.py | G/D calculations, REML bridge and matrix MoM | Trace formulas, citations and source similarity |
| core/gtheory.py | Linear model for all designs: ANOVA, Henderson I and III, D study, matrix MoM; REML through scripts/gtheory_reml.R (lme4) with a likelihood check and Fisher scoring. Written from the published equations (Brennan, 2001; Searle, Casella & McCulloch, 1992); no upstream source used | Trace formulas, citations and source similarity |
| core/local_fit_statistics.py | Q3, LD-X2, LD-G2 and S-X2 for models with two or more categories, written from the cited articles; the order of the pooling steps is adapted from R mirt 1.48 (Chalmers, GPL >= 3), notice in the file | Confirm the notice for the adapted pooling rule |
| core/local_fit_models.py, core/local_fit_polytomous.py, ui/local_fit_view.py | Marginal ML for GRM, PCM, GPCM, RSM and NRM, tables and page; written from the cited model definitions, no upstream source used | Trace formulas, citations and source similarity |
| core/local_fit_sx2_reference.py | Weighted chi-square limit of S-X2 for the PCM and the RSM, own derivation (validation/polytomous_local_fit/SX2_NULL_DISTRIBUTION.md) from the cited articles; no upstream source used | Trace formulas, citations and source similarity |
| core/local_fit_sx2_conditional.py | Conditional Monte Carlo test of S-X2 for the PCM and the RSM, own derivation (validation/polytomous_local_fit/SX2_CONDITIONAL_TEST.md) from the cited articles; no upstream source used | Trace formulas, citations and source similarity |
| core/mfrm.py, scripts/mfrm_tam.R | TAM backend adapter | File-level review and R package notices |
| core/mirt_r_backend.py and R backend script | R mirt external process | File-level review and R package notices |
| Python mirt wrappers | External package API plus project analysis logic | Audit all adaptations against tagged source |
| core/rater_reliability.py | Includes direct krippendorff import | GPL review, precise dependency trace |
| validation/performance/batched_4pl_candidate.py | Declares adaptation from archived ChatGPT prototype, uses SciPy and mirt internals | Compare origin, copied fragments and license; do not infer originality from comments |
| validation/four_pl_java/PROTOCOL.json | External Java benchmark; document says no source copied | Verify actual CI payloads and conflicting license notices |
| scripts/real_lsat6_ctt_pilot.py | Fetches external psych::lsat6, claims no respondent rows stored | Verify dataset-specific rights and all retained artifacts |
| core/reproducible.py | Bundles project core/report sources and selected assets | Audit every redistributed file, add scoped notices |

## Required expansion
For every tracked code, test, audit patch, notebook, dataset, font, image and archive: record path, immutable origin, author/rightsholder, source license, kind (original implementation, API use, adaptation, verbatim, unknown), modifications, notice obligation and verification evidence. Review all branches intended for distribution and relevant history, including AI-assisted code and upstream audit patches. Unknown origin remains UNKNOWN; do not retrospectively invent attribution or remove notices. No claim of a whole-repository similarity scan or clearance is made.
