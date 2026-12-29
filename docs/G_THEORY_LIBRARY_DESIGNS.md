# Library-first G-theory designs

The structured univariate API reuses the existing R lme42.1-0 REML subprocess, optimizer and diagnostics. GeneralizIT/legacy ANOVA and the optimized multivariate REML implementation remain unchanged. New design scopes are EXPERIMENTAL and nonadditive to the original699 statuses.

R gtheory0.1.2 was evaluated first: gstudy's univariate method delegates to lmer; dstudy's unbalanced-data update uses median facet counts, which is not an exact arbitrary-design reliability calculation. Its multivariate method fits separate strata and cannot replace the existing joint multivariate estimator. No GPL implementation was copied. glmmTMB is validation-only, not a new runtime dependency.

Use ga.analyze(data, spec, columns, score, engine="REML"), where spec declares facets, parents, fixed facets and explicit replication. Colon notation is child:parent. The presets p:i:r and p:r:i are fully nested; (p:i) x r and (p:r) x i cross the indicated nested pair with the remaining facet. These require replicated observations to separate person-level and residual variance where otherwise confounded.

The mapper forms ancestor-closed random-intercept terms. Pure fixed terms enter the full fixed-effect design. Identification is tested AFTER projection through that full design, using the existing1e10 normalized kernel condition limit. Missing cells are allowed; NA identities/scores are rejected. Nested IDs must be globally unique within their facet. Repeated cells require explicit replication. Fixed children with random ancestors are refused because the proposed fixed cell means confound those ancestor variance components.

G/Phi/SEM/D refer to a NEW balanced, uniformly averaged target, conditional on declared fixed facets. When p is nested, comparisons are within its parent strata; there is no pooled cross-stratum coefficient claim. Fixed facets and object strata cannot be extrapolated by D studies. Person-by-fixed components contribute to universe variance after finite fixed-facet averaging. Resampled random components contribute to error; the subset involving persons contributes to relative error. Residual sampling is separate when replication is declared.

An identifiable variance model can still lack an identified person-vs-error decomposition: show variance/diagnostics and withhold coefficients. Generic singular/boundary solutions remain withheld pending their own independent KKT reference; existing qualified boundary records stay intact. No clipping, jitter, pseudoinverse, silent variance-component omission or inference promotion.

Current generic resource envelope:2–5 facets,4–500 observations,2–100 levels/facet. This is not a claim of unrestricted designs or all sample sizes. Existing legacy limits and behavior are unchanged.

The existing UI, cached results, academic text, CSV/XLSX/ZIP exports and standalone Python/R replay are reused. Language changes affect presentation only. Runtime R/package availability is explicit; no estimator fallback or package auto-installation.

See validation/gtheory_designs/PROTOCOL.json for the prospective minimum comparison cases, independent exact-R and glmmTMB gates, and withheld combinations. Actual coverage and discrepancies are determined by CI artifacts, not by the presence of a formula mapping.

## Canonical production routing (superseded)

The page now uses `core/gtheory.py`, which reports ANOVA and REML separately; see GENERALIZABILITY_THEORY.md. The text below describes the earlier page and the recorded evidence of `core/generalizability_advanced.py`, which are kept unchanged.

The application has one estimator per analysis: univariate calls always use R lme4 REML (including balanced data); multivariate calls always use core.multivariate_reml. There is no UI estimator selector, automatic ANOVA switch, ML fallback or multivariate MoM option. Missing R causes explicit refusal. The existing multivariate covariance-only admission limits remain; switching estimators cannot bypass them.

Historical core.generalizability and GeneralizIT results, low-level legacy APIs, archived sources and certificates remain available for exact reproducibility. They are not alternatives in the production UI. Existing historical auto/ANOVA call semantics are retained; new production code always passes engine="REML" explicitly.

Source integrity: new design amendments must be reversed in sequence, since later replacements can overwrite earlier anchors. The R bridge is registered explicitly and checked against the original immutable R source hash. Both R and Python reject unregistered edits; no evidence hashes are replaced. UI-wiring fixtures are labelled non-numerical evidence; eight actual R design comparisons and the real mixed-design UI/Word/replay case remain mandatory.
