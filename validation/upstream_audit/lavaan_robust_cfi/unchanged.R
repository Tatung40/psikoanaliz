## All fit measures identical between unpatched and patched unless a scaling factor is exactly 1.
## Usage: Rscript unchanged.R <unpatched_lib> <patched_lib>
a <- commandArgs(TRUE)
run <- function(lib) { library(lavaan, lib.loc = lib); on.exit(detach("package:lavaan", unload = TRUE))
  hs <- " visual =~ x1 + x2 + x3 \n textual =~ x4 + x5 + x6 \n speed =~ x7 + x8 + x9 "
  list(ml   = fitMeasures(cfa(hs, HolzingerSwineford1939)),
       mlr  = fitMeasures(cfa(hs, HolzingerSwineford1939, estimator = "MLR")),
       mlmv = fitMeasures(cfa(hs, HolzingerSwineford1939, estimator = "MLMV")),
       fiml = fitMeasures(cfa(hs, HolzingerSwineford1939[-(1:5), ], estimator = "MLR", missing = "ml")),
       sat  = fitMeasures(cfa("f =~ x1 + x2 + x3", HolzingerSwineford1939, estimator = "MLR"))) }
u <- run(a[1]); p <- run(a[2]); print(sapply(names(u), function(n) identical(u[[n]], p[[n]])))
stopifnot(identical(u, p)); cat("identical: TRUE\n")
