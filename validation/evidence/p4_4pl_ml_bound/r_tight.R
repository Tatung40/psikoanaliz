# Tight-convergence R mirt 1.48 4PL MML; same data (scored 0/1), 61 rectangular nodes on [-6,6] (mirt default), g,u in [0,1].
suppressMessages({library(mirt); library(jsonlite)})
x <- read.csv("/tmp/irt/scored_py.csv"); t0 <- Sys.time()
f <- mirt(x, 1, itemtype = "4PL", SE = FALSE, verbose = FALSE, quadpts = 61, TOL = 1e-8, technical = list(NCYCLES = 20000))
cf <- coef(f, IRTpars = TRUE, simplify = TRUE)$items
write_json(list(converged = extract.mirt(f, "converged"), iterations = extract.mirt(f, "iterations"), logLik = extract.mirt(f, "logLik"),
  a = unname(cf[, "a"]), b = unname(cf[, "b"]), g = unname(cf[, "g"]), u = unname(cf[, "u"]), quadpts = f@Options$quadpts,
  theta_lim = f@Options$theta_lim, TOL = f@Options$TOL, mirt = as.character(packageVersion("mirt")), seconds = as.numeric(Sys.time() - t0, units = "secs")),
  "/tmp/irt/p4/r_tight.json", digits = NA, auto_unbox = TRUE)
