# RECOVERY_PROTOCOL_V4 R engine: mode fit (cold start, optional fixed g=0 items, optional start grid id) or eval (fixed values, TOL=NaN).
suppressPackageStartupMessages({library(mirt); library(jsonlite); library(nloptr)})
stopifnot(as.character(packageVersion("mirt")) == "1.48", as.character(getRversion()) == "4.6.1", as.character(packageVersion("nloptr")) == "2.2.1")
a <- fromJSON(commandArgs(TRUE)[1], simplifyVector = FALSE)   # job: src, out, row, mode, quadpts, fixed_g, start, values
V4 <- fromJSON("validation/python_mirt_dif_joint/RECOVERY_PROTOCOL_V4.json", simplifyVector = FALSE)
spec <- read.csv(file.path(a$src, "python_fits.csv"), stringsAsFactors = FALSE, colClasses = c(Free_slopes = "character", Free_intercepts = "character"))
split <- function(s) if (is.na(s) || !nzchar(s)) character() else strsplit(s, ",", fixed = TRUE)[[1]]
s <- spec[a$row + 1, ]; d <- read.csv(file.path(a$src, paste0("data_", s$Fixture, ".csv")), check.names = FALSE)
scope <- strsplit(s$Groups, " | ", fixed = TRUE)[[1]]
g <- unname(c(R = "reference", F0 = "F0", F1 = "F1")[d$G3]); keep <- g %in% scope
y <- d[keep, setdiff(names(d), "G3")]; grp <- factor(g[keep], levels = scope); items <- names(y)
model <- s$Model; it <- model; q <- as.integer(a$quadpts)
fs <- split(s$Free_slopes); fi <- split(s$Free_intercepts); full <- setdiff(items, union(fs, fi))
fixed <- unlist(a$fixed_g)
inv <- c(setdiff(full, fixed), "free_means", "free_var")   # fully shared items with a fixed g are linked explicitly below
sv <- multipleGroup(y, 1, group = grp, itemtype = it, invariance = inv, pars = "values", quadpts = q)
cons <- list()
for (item in setdiff(items, setdiff(full, fixed))) for (nm in setdiff(unique(sv$name[sv$item == item & sv$est]), if (item %in% fixed) "g")) {
  slope <- nm == "a1"; inter <- nm == "d"; shared <- if (slope) !(item %in% fs) else if (inter) !(item %in% fi) else TRUE
  pn <- sv$parnum[sv$item == item & sv$name == nm & sv$est]
  if (shared && length(pn) > 1) cons[[length(cons) + 1]] <- pn
}
box <- list(a1 = c(.1, 5), g = c(0, .5), u = c(.5, 1))
for (nm in names(box)) { ix <- sv$item %in% items & sv$name == nm; sv$lbound[ix] <- box[[nm]][1]; sv$ubound[ix] <- box[[nm]][2] }
ii <- function(nm) sv$item %in% items & sv$name == nm
if (!is.null(a$start) && a$start$id != "S0") {                       # preregistered start grid (Phase B)
  for (nm in c("a1", "g", "u")) if (!is.null(a$start[[nm]])) { ix <- ii(nm) & sv$est; sv$value[ix] <- a$start[[nm]] }
  for (gr in unique(sv$group)) for (item in items) {
    ia <- sv$group == gr & sv$item == item & sv$name == "a1"; id <- sv$group == gr & sv$item == item & sv$name == "d"
    lim <- 6 * sv$value[ia] - 1e-6; sv$value[id] <- pmin(pmax(sv$value[id], -lim), lim) }
}
for (item in unlist(a$fixed_g)) { ix <- ii("g") & sv$item == item; sv$value[ix] <- 0; sv$est[ix] <- FALSE }   # Phase A active set
if (a$mode == "eval") {                                               # fixed values, likelihood only (V6 corrected path)
  # V6: mirt 1.48 (R/03-estimation.R:469-483) overwrites every estimated MEAN_ start with a total-score heuristic when
  # invariance contains 'free_means'; with TOL=NaN no M-step follows, so supplied latent means were silently replaced.
  # Evaluate with group parameters fixed (est=FALSE) and without free_means/free_var; verify every value after construction.
  v <- a$values
  for (gr in scope) { cg <- v[[gr]]
    for (j in seq_along(items)) for (nm in names(cg$items[[j]])) { ix <- sv$group == gr & sv$item == items[j] & sv$name == nm; sv$value[ix] <- cg$items[[j]][[nm]] }
    sv$value[sv$group == gr & sv$name == "MEAN_1"] <- cg$mean; sv$value[sv$group == gr & sv$name == "COV_11"] <- cg$var }
  sv$lbound[sv$item %in% items] <- -Inf; sv$ubound[sv$item %in% items] <- Inf
  sv$est[sv$class == "GroupPars"] <- FALSE
  m <- multipleGroup(y, 1, group = grp, itemtype = it, invariance = setdiff(inv, c("free_means", "free_var")), constrain = cons, pars = sv,
                     quadpts = q, TOL = NaN, verbose = FALSE)
  mv <- mod2values(m); key <- paste(sv$group, sv$item, sv$name); mk <- paste(mv$group, mv$item, mv$name)
  vdiff <- max(abs(mv$value[match(key, mk)] - sv$value))
  if (!is.finite(vdiff) || vdiff > 1e-10) stop(sprintf("evaluate-only: constructed values differ from intended values (%g)", vdiff))
  writeLines(toJSON(list(row = a$row, loglik = extract.mirt(m, "logLik"), max_value_diff = vdiff), auto_unbox = TRUE, digits = NA), a$out); quit(save = "no")
}
start_feasible <- all(sv$value[sv$est] >= sv$lbound[sv$est] - 1e-12 & sv$value[sv$est] <= sv$ubound[sv$est] + 1e-12)
pn_of <- function(nm) sv$parnum[sv$item %in% items & sv$name == nm]
inequalities <- function(p, optim_args) {
  v <- optim_args$longpars; ix <- which(optim_args$est); v[ix] <- p
  M <- matrix(0, length(v), length(p)); M[cbind(ix, seq_along(p))] <- 1
  for (link in optim_args$constrain) { v[link[-1]] <- v[link[1]]
    M[link[-1], ] <- matrix(rep(M[link[1], ], each = length(link) - 1), nrow = length(link) - 1) }
  lo <- optim_args$LBOUND[ix]; hi <- optim_args$UBOUND[ix]; il <- which(is.finite(lo)); iu <- which(is.finite(hi)); E <- diag(length(p))
  ai <- pn_of("a1"); di <- pn_of("d")
  list(constraints = c(v[di] - 6 * v[ai], -v[di] - 6 * v[ai], lo[il] - p[il], p[iu] - hi[iu]),
       jacobian = rbind(M[di, , drop = FALSE] - 6 * M[ai, , drop = FALSE], -M[di, , drop = FALSE] - 6 * M[ai, , drop = FALSE], -E[il, , drop = FALSE], E[iu, , drop = FALSE]))
}
t0 <- proc.time()[["elapsed"]]
rec <- tryCatch({
  m <- multipleGroup(y, 1, group = grp, itemtype = it, invariance = inv, constrain = cons, pars = sv,
                     optimizer = "nloptr", nloptr_args = list(eval_g_ineq = inequalities, opts = list(algorithm = "NLOPT_LD_SLSQP", xtol_rel = 1e-12, maxeval = 2000)),
                     quadpts = q, TOL = 1e-11, technical = list(NCYCLES = 100000), verbose = FALSE)
  cf <- coef(m, simplify = TRUE)
  list(row = a$row, start = if (is.null(a$start)) "R default" else a$start$id, fixed_g = unlist(a$fixed_g), start_feasible = start_feasible, quadpts = q,
       loglik = extract.mirt(m, "logLik"), parameters = extract.mirt(m, "nest"), converged = extract.mirt(m, "converged"),
       iterations = extract.mirt(m, "iterations"), seconds = proc.time()[["elapsed"]] - t0,
       coefficients = lapply(setNames(scope, scope), function(n) list(mean = unname(cf[[n]]$means[1]), var = unname(cf[[n]]$cov[1, 1]),
         items = lapply(items, function(i) as.list(coef(m)[[n]][[i]][1, ])))))
}, error = function(e) list(row = a$row, start = if (is.null(a$start)) "R default" else a$start$id, error = conditionMessage(e), seconds = proc.time()[["elapsed"]] - t0))
writeLines(toJSON(rec, auto_unbox = TRUE, digits = NA), a$out)
