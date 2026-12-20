# RECOVERY_PROTOCOL_V3. Default R starts only. No retry and no Python coefficients.
suppressPackageStartupMessages({library(mirt); library(jsonlite); library(nloptr)})
stopifnot(as.character(packageVersion("mirt")) == "1.48", getRversion() == "4.6.1",
          as.character(packageVersion("nloptr")) == "2.2.1")
args <- commandArgs(TRUE)
source_dir <- args[[1]]; output_dir <- args[[2]]; model <- args[[3]]
dir.create(output_dir, FALSE, TRUE)
full <- read.csv(file.path(source_dir, "python_fits.csv"), stringsAsFactors=FALSE,
                 colClasses=c(Free_slopes="character", Free_intercepts="character"))
full$py <- seq_len(nrow(full)) - 1L
spec <- full[full$Model == model, , drop=FALSE]
if (model == "NRM") spec <- spec[order(match(spec$py, c(193, 194), nomatch=1000L), spec$py), , drop=FALSE]
split <- function(s) if (is.na(s) || !nzchar(s)) character() else strsplit(s, ",", fixed=TRUE)[[1]]
expand <- function(p, optim_args) {
  v <- optim_args$longpars; ix <- which(optim_args$est); v[ix] <- p
  M <- matrix(0, length(v), length(p)); M[cbind(ix, seq_along(p))] <- 1
  for (link in optim_args$constrain) {
    v[link[-1]] <- v[link[1]]
    M[link[-1], ] <- matrix(rep(M[link[1], ], each=length(link) - 1L), nrow=length(link) - 1L)
  }
  list(v=v, M=M)
}
# mirt 1.48 passes nloptr lb/ub only from nloptr_args, not from pars$lbound.
# Finite table bounds (the physical a/g/u box and COV_11 >= 1e-4) must be inequalities.
box_ineq <- function(p, optim_args) {
  ix <- which(optim_args$est)
  lo <- optim_args$LBOUND[ix]; hi <- optim_args$UBOUND[ix]
  il <- which(is.finite(lo)); iu <- which(is.finite(hi)); E <- diag(length(p))
  list(c=c(lo[il] - p[il], p[iu] - hi[iu]),
       j=rbind(-E[il, , drop=FALSE], E[iu, , drop=FALSE]))
}
out <- list()
for (k in seq_len(nrow(spec))) {
  s <- spec[k, ]; row <- s$py
  d <- read.csv(file.path(source_dir, paste0("data_", s$Fixture, ".csv")), check.names=FALSE)
  scope <- strsplit(s$Groups, " | ", fixed=TRUE)[[1]]
  lev <- c(R="reference", F0="F0", F1="F1"); g <- unname(lev[d$G3]); keep <- g %in% scope
  y <- d[keep, setdiff(names(d), "G3")]; grp <- factor(g[keep], levels=scope)
  it <- if (model == "NRM") "nominal" else model
  fs <- split(s$Free_slopes); fi <- split(s$Free_intercepts)
  full_items <- setdiff(names(y), union(fs, fi))
  sv <- multipleGroup(y, 1, group=grp, itemtype=it, invariance=c(full_items, "free_means", "free_var"), pars="values")
  est <- sv[sv$item %in% names(y) & sv$est, ]
  cons <- list()
  for (item in setdiff(names(y), full_items)) for (nm in unique(est$name[est$item == item])) {
    slope <- nm == "a1" || grepl("^ak", nm); inter <- grepl("^d", nm)
    shared <- if (slope) !(item %in% fs) else if (inter) !(item %in% fi) else TRUE
    pn <- est$parnum[est$item == item & est$name == nm]
    if (shared && length(pn) > 1) cons[[length(cons) + 1]] <- pn
  }
  pairs <- list()
  if (model == "NRM") {
    for (item in names(y)) for (gname in scope) {
      a <- sv$parnum[sv$group == gname & sv$item == item & sv$name == "a1"]
      aks <- sv[sv$group == gname & sv$item == item & grepl("^ak", sv$name), ]
      aks <- aks[as.integer(sub("ak", "", aks$name)) > 0, ]
      for (j in seq_len(nrow(aks))) pairs[[length(pairs) + 1]] <- c(a, aks$parnum[j])
    }
    callback <- function(p, optim_args) {
      e <- expand(p, optim_args); rows <- numeric(); jac <- NULL
      for (pair in pairs) {
        slope <- e$v[pair[1]] * e$v[pair[2]]
        grad <- e$v[pair[2]] * e$M[pair[1], ] + e$v[pair[1]] * e$M[pair[2], ]
        rows <- c(rows, slope - 5, -5 - slope); jac <- rbind(jac, grad, -grad)
      }
      ds <- sv$parnum[sv$item %in% names(y) & grepl("^d[1-9]", sv$name)]
      rows <- c(rows, e$v[ds] - 6, -6 - e$v[ds])
      jac <- rbind(jac, e$M[ds, , drop=FALSE], -e$M[ds, , drop=FALSE])
      b <- box_ineq(p, optim_args)
      list(constraints=c(rows, b$c), jacobian=rbind(jac, b$j))
    }
  } else {
    sv$lbound[sv$name == "a1"] <- 0.1; sv$ubound[sv$name == "a1"] <- 5
    sv$lbound[sv$name == "g"] <- 0; sv$ubound[sv$name == "g"] <- 0.5
    if (model == "4PL") { sv$lbound[sv$name == "u"] <- 0.5; sv$ubound[sv$name == "u"] <- 1 }
    ad <- lapply(scope, function(gname) lapply(names(y), function(item) c(
      sv$parnum[sv$group == gname & sv$item == item & sv$name == "a1"],
      sv$parnum[sv$group == gname & sv$item == item & sv$name == "d"])))
    ad <- do.call(rbind, unlist(ad, FALSE))
    callback <- function(p, optim_args) {
      e <- expand(p, optim_args)
      # Protocol: d - 6a <= 0 and -d - 6a <= 0. Not (d-6a) and its negation.
      hi <- e$v[ad[, 2]] - 6 * e$v[ad[, 1]]
      lo <- -e$v[ad[, 2]] - 6 * e$v[ad[, 1]]
      gh <- e$M[ad[, 2], , drop=FALSE] - 6 * e$M[ad[, 1], , drop=FALSE]
      gl <- -e$M[ad[, 2], , drop=FALSE] - 6 * e$M[ad[, 1], , drop=FALSE]
      b <- box_ineq(p, optim_args)
      list(constraints=c(hi, lo, b$c), jacobian=rbind(gh, gl, b$j))
    }
  }
  started <- proc.time()[["elapsed"]]
  record <- tryCatch({
    m <- multipleGroup(y, 1, group=grp, itemtype=it, invariance=c(full_items, "free_means", "free_var"),
                       constrain=cons, pars=sv, optimizer="nloptr",
                       nloptr_args=list(eval_g_ineq=callback,
                         opts=list(algorithm="NLOPT_LD_SLSQP", xtol_rel=1e-12, maxeval=2000)),
                       quadpts=61, TOL=1e-10, technical=list(NCYCLES=50000), verbose=FALSE)
    cf <- coef(m, simplify=TRUE)
    coefs <- lapply(setNames(scope, scope), function(gname) list(
      mean=unname(cf[[gname]]$means[1]), var=unname(cf[[gname]]$cov[1, 1]),
      items=lapply(names(y), function(i) as.list(coef(m)[[gname]][[i]][1, ]))))
    list(row=row, model=model, start="R default", converged=extract.mirt(m, "converged"),
         iterations=extract.mirt(m, "iterations"), loglik=extract.mirt(m, "logLik"),
         parameters=extract.mirt(m, "nest"), seconds=unname(proc.time()[["elapsed"]] - started),
         coefficients=coefs)
  }, error=function(e) list(row=row, model=model, error=conditionMessage(e),
                            seconds=unname(proc.time()[["elapsed"]] - started)))
  out[[length(out) + 1]] <- record
  writeLines(toJSON(out, auto_unbox=TRUE, digits=NA), file.path(output_dir, paste0(model, "_cold.json")))
}
writeLines(c(R.version.string, paste("mirt", packageVersion("mirt")), paste("nloptr", packageVersion("nloptr"))),
           file.path(output_dir, "versions.txt"))
