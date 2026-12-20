# Protocol v3 RSM: exact R mirt 1.48 itemtype 'rsm' (gpcmIRT: a=1, common b1..b(K-1) across items, item c, first item c=0).
suppressPackageStartupMessages({library(mirt); library(jsonlite)})
stopifnot(as.character(packageVersion("mirt")) == "1.48", as.character(getRversion()) == "4.6.1")
args <- commandArgs(TRUE); src <- args[1]; out_dir <- args[2]
specs <- fromJSON(file.path(out_dir, "rsm_python.json"), simplifyVector = FALSE)
d <- read.csv(file.path(src, "data_ordinal.csv"), check.names = FALSE); items <- setdiff(names(d), "G3")
lev <- c(R = "reference", F0 = "F0", F1 = "F1"); res <- list()
for (s in specs) {
  scope <- unlist(s$scope); free <- unlist(s$free); g <- unname(lev[d$G3]); keep <- g %in% scope
  y <- d[keep, items]; grp <- factor(g[keep], levels = scope)
  inv <- c(setdiff(items, free), "free_means", "free_var")
  sv <- multipleGroup(y, 1, group = grp, itemtype = "rsm", invariance = inv, pars = "values")
  r1 <- sv$group == scope[1] & sv$name == "COV_11"; sv$value[r1] <- 1; sv$est[r1] <- FALSE   # identical estimand: reference N(0,1)
  # mirt applies the rsm common-step links within the first group only; tie the studied items' steps in the other
  # groups to the same primary parameter (first item, first group), which is also the primary of mirt's own links.
  cons <- list()
  for (v in 1:3) {
    prim <- sv$parnum[sv$group == scope[1] & sv$item == items[1] & sv$name == paste0("b", v)]
    for (gname in scope[-1]) for (it in free) {
      pn <- sv$parnum[sv$group == gname & sv$item == it & sv$name == paste0("b", v) & sv$est]
      if (length(pn)) cons[[length(cons) + 1]] <- c(prim, pn)
    }
  }
  t0 <- proc.time()[["elapsed"]]
  rec <- tryCatch({
    m <- multipleGroup(y, 1, group = grp, itemtype = "rsm", invariance = inv, pars = sv, constrain = cons, quadpts = 61, TOL = 1e-11,
                       technical = list(NCYCLES = 100000), verbose = FALSE)
    cf <- coef(m, simplify = TRUE)
    list(row = s$row, loglik = extract.mirt(m, "logLik"), parameters = extract.mirt(m, "nest"), converged = extract.mirt(m, "converged"),
         iterations = extract.mirt(m, "iterations"), seconds = proc.time()[["elapsed"]] - t0,
         coefficients = lapply(setNames(scope, scope), function(n) list(mean = unname(cf[[n]]$means[1]), var = unname(cf[[n]]$cov[1, 1]),
           items = lapply(items, function(i) as.list(coef(m)[[n]][[i]][1, ])))))
  }, error = function(e) list(row = s$row, error = conditionMessage(e)))
  res[[length(res) + 1]] <- rec
  cat(s$row, paste(scope, collapse = "|"), paste(free, collapse = ","), if (is.null(rec$error)) sprintf("ll=%.6f np=%d it=%d", rec$loglik, rec$parameters, rec$iterations) else rec$error, "\n")
}
writeLines(toJSON(res, auto_unbox = TRUE, digits = NA), file.path(out_dir, "r_v3_RSM.json"))
