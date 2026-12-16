# PR298 canonical production checkpoint

Parent:b1e4515f9e0442f4eb538db6d5f2367380a9eb28.
Observed once:49449593442/job152219454737 failed six source checks,16 passed; R cases were skipped.49449593312/job152219453177 failed three corresponding source checks,44 passed. Existing MV integration49449593355 passed. Other running workflows preserved; no polling/reruns.

Root cause: source_view required every intermediate replacement before undoing later replacements. Fix ordered inverse rewriting; register the amended R script in the historical source manifest. Original evidence hashes remain immutable. Additional strict R tampering and intermediate-source hash assertions added.

Production UI explicitly routes univariate designs to lme4 REML, multivariate designs to the existing MV-REML engine. Historical APIs and estimators remain byte-identical. No ANOVA/ML/MoM UI substitute. Structured design panel is reachable independently of legacy design admission. Locale switches retain cached actual results.

UI unit fixtures test routing/staleness without claiming R numerical evidence. The registered mixed case executes its one actual R fit through the UI, switches TR/EN using the actual control, verifies Word, shares that fit with independent R comparisons and fresh replay. All eight numerical cases remain mandatory; none has passed yet.

New CI pending on push. No merge; no original699 changes, no inference/scope promotion or estimator changes.
