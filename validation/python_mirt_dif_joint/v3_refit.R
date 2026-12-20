# Protocol v3: independent R default-start refits under the exact Python physical box. No Python/archived starts.
suppressPackageStartupMessages({library(mirt); library(jsonlite); library(nloptr)})
stopifnot(as.character(packageVersion("mirt")) == "1.48", as.character(getRversion()) == "4.6.1")
args <- commandArgs(TRUE); src <- args[1]; out_dir <- args[2]; models <- strsplit(args[3], ",")[[1]]
V3 <- fromJSON("validation/python_mirt_dif_joint/RECOVERY_PROTOCOL_V3.json")
spec <- read.csv(file.path(src, "python_fits.csv"), stringsAsFactors = FALSE, colClasses = c(Free_slopes = "character", Free_intercepts = "character"))
split <- function(s) if (is.na(s) || !nzchar(s)) character() else strsplit(s, ",", fixed = TRUE)[[1]]
rows <- which(spec$Model %in% models) - 1L
if ("NRM" %in% models) rows <- c(intersect(c(193L, 194L), rows), setdiff(rows, c(193L, 194L)))   # 193/194 first
res <- list()
for (k in rows) {
  s <- spec[k + 1, ]; d <- read.csv(file.path(src, paste0("data_", s$Fixture, ".csv")), check.names = FALSE)
  scope <- strsplit(s$Groups, " | ", fixed = TRUE)[[1]]
  g <- unname(c(R = "reference", F0 = "F0", F1 = "F1")[d$G3]); keep <- g %in% scope
  y <- d[keep, setdiff(names(d), "G3")]; grp <- factor(g[keep], levels = scope); items <- names(y)
  model <- s$Model; it <- c("3PL" = "3PL", "4PL" = "4PL", NRM = "nominal")[[model]]
  fs <- split(s$Free_slopes); fi <- split(s$Free_intercepts); full <- setdiff(items, union(fs, fi))
  inv <- c(full, "free_means", "free_var")
  q <- if (model == "4PL") 201L else 61L
  sv <- multipleGroup(y, 1, group = grp, itemtype = it, invariance = inv, pars = "values", quadpts = q)
  cons <- list()
  for (item in setdiff(items, full)) for (nm in unique(sv$name[sv$item == item & sv$est])) {
    slope <- nm == "a1" || grepl("^ak", nm); inter <- grepl("^d", nm)
    shared <- if (slope) !(item %in% fs) else if (inter) !(item %in% fi) else TRUE
    pn <- sv$parnum[sv$item == item & sv$name == nm & sv$est]
    if (shared && length(pn) > 1) cons[[length(cons) + 1]] <- pn
  }
  box <- if (model == "NRM") list(d = c(-6, 6)) else list(a1 = c(.1, 5), g = c(0, .5), u = c(.5, 1))
  for (nm in names(box)) { ix <- sv$item %in% items & (sv$name == nm | (nm == "d" & grepl("^d[1-9]", sv$name)))
    sv$lbound[ix] <- box[[nm]][1]; sv$ubound[ix] <- box[[nm]][2] }
  start_ok <- all(sv$value[sv$est] >= sv$lbound[sv$est] - 1e-12 & sv$value[sv$est] <= sv$ubound[sv$est] + 1e-12)
  pn_of <- function(nm) sv$parnum[sv$item %in% items & sv$name == nm]
  inequalities <- function(p, optim_args) {
    v <- optim_args$longpars; ix <- which(optim_args$est); v[ix] <- p
    M <- matrix(0, length(v), length(p)); M[cbind(ix, seq_along(p))] <- 1
    for (link in optim_args$constrain) { v[link[-1]] <- v[link[1]]
      M[link[-1], ] <- matrix(rep(M[link[1], ], each = length(link) - 1), nrow = length(link) - 1) }
    lo <- optim_args$LBOUND[ix]; hi <- optim_args$UBOUND[ix]; il <- which(is.finite(lo)); iu <- which(is.finite(hi)); E <- diag(length(p))
    if (model == "NRM") {
      cs <- list(); js <- list()
      for (item in items) {
        a <- sv$parnum[sv$item == item & sv$name == "a1"]
        for (akn in grep("^ak", unique(sv$name[sv$item == item]), value = TRUE)) {
          ak <- sv$parnum[sv$item == item & sv$name == akn]
          for (gi in seq_along(a)) { sc <- v[a[gi]] * v[ak[gi]]; J <- v[ak[gi]] * M[a[gi], ] + v[a[gi]] * M[ak[gi], ]
            cs[[length(cs) + 1]] <- c(sc - 5, -sc - 5); js[[length(js) + 1]] <- rbind(J, -J) }
        }
      }
      list(constraints = c(unlist(cs), lo[il] - p[il], p[iu] - hi[iu]), jacobian = rbind(do.call(rbind, js), -E[il, , drop = FALSE], E[iu, , drop = FALSE]))
    } else {
      ai <- pn_of("a1"); di <- pn_of("d")
      list(constraints = c(v[di] - 6 * v[ai], -v[di] - 6 * v[ai], lo[il] - p[il], p[iu] - hi[iu]),
           jacobian = rbind(M[di, , drop = FALSE] - 6 * M[ai, , drop = FALSE], -M[di, , drop = FALSE] - 6 * M[ai, , drop = FALSE], -E[il, , drop = FALSE], E[iu, , drop = FALSE]))
    }
  }
  t0 <- proc.time()[["elapsed"]]
  rec <- tryCatch({
    m <- multipleGroup(y, 1, group = grp, itemtype = it, invariance = inv, constrain = cons, pars = sv,
                       optimizer = "nloptr", nloptr_args = list(eval_g_ineq = inequalities, opts = list(algorithm = "NLOPT_LD_SLSQP", xtol_rel = 1e-12, maxeval = 2000)),
                       quadpts = q, TOL = 1e-11, technical = list(NCYCLES = 100000), verbose = FALSE)
    cf <- coef(m, simplify = TRUE)
    list(row = k, model = model, start = "R default (independent)", start_feasible = start_ok, quadpts = q,
         loglik = extract.mirt(m, "logLik"), parameters = extract.mirt(m, "nest"), converged = extract.mirt(m, "converged"),
         iterations = extract.mirt(m, "iterations"), seconds = proc.time()[["elapsed"]] - t0,
         coefficients = lapply(setNames(scope, scope), function(n) list(mean = unname(cf[[n]]$means[1]), var = unname(cf[[n]]$cov[1, 1]),
           items = lapply(items, function(i) as.list(coef(m)[[n]][[i]][1, ])))))
  }, error = function(e) list(row = k, model = model, error = conditionMessage(e), seconds = proc.time()[["elapsed"]] - t0))
  res[[length(res) + 1]] <- rec
  writeLines(toJSON(res, auto_unbox = TRUE, digits = NA), file.path(out_dir, paste0("r_v3_", paste(models, collapse = "_"), ".json")))
  cat(k, model, if (is.null(rec$error)) sprintf("ll=%.6f it=%d conv=%s %.1fs", rec$loglik, rec$iterations, rec$converged, rec$seconds) else rec$error, "\n")
}
writeLines(c(R.version.string, paste("mirt", packageVersion("mirt")), paste("nloptr", packageVersion("nloptr"))), file.path(out_dir, "r_v3_versions.txt"))
