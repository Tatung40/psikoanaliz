# Prospective runtime compatibility amendment — zero calibrations

Initial run46638613618 at0ca28bb executed9 no-fit tests, then R mirt setup failed with `supplied seed is not a valid integer` before any model calibration. Native Python/R calibration counts were both0; failure retained in FAILED_PRECHECK_1.json and original Actions artifacts.

Python DGP seeds20261201011/12/13 and every generated response/latent trait remain unchanged. Only the R runtime RNG seed is represented as as.integer(DGP_seed %% .Machine$integer.max), before any successful R preflight or independent fit. Starts remain completely deterministic and matched; likelihood, bounds, estimands, quadrature, convergence criteria and all scientific tolerances are unchanged. This corrects an R integer-range execution error, not a scientific failure or a new fixture selection.
