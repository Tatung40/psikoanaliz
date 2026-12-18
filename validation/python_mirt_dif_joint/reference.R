# Independent R mirt refit of every archived joint-DIF fit specification (constraints only, no Python estimates).
suppressPackageStartupMessages({library(mirt); library(jsonlite)})
stopifnot(as.character(packageVersion("mirt")) == "1.48")
args <- commandArgs(TRUE); dir <- if (length(args)) args[1] else "joint_out"
P <- fromJSON("validation/python_mirt_dif_joint/PROTOCOL.json")
spec <- read.csv(file.path(dir, "python_fits.csv"), stringsAsFactors = FALSE, colClasses = c(Free_slopes = "character", Free_intercepts = "character"))
itype <- c("1PL" = "Rasch", Rasch = "Rasch", PCM = "Rasch", "2PL" = "2PL", "3PL" = "3PL", "4PL" = "4PL", GRM = "graded", GPCM = "gpcm", NRM = "nominal")
split <- function(s) if (is.na(s) || !nzchar(s)) character() else strsplit(s, ",", fixed = TRUE)[[1]]
out <- vector("list", nrow(spec)); coefs <- vector("list", nrow(spec))
for (k in seq_len(nrow(spec))) {
  s <- spec[k, ]; d <- read.csv(file.path(dir, paste0("data_", s$Fixture, ".csv")), check.names = FALSE)
  scope <- strsplit(s$Groups, " | ", fixed = TRUE)[[1]]
  lev <- c(R = "reference", F0 = "F0", F1 = "F1"); g <- unname(lev[d$G3]); keep <- g %in% scope
  y <- d[keep, setdiff(names(d), "G3")]; grp <- factor(g[keep], levels = scope)   # first scope level = N(0,1) reference
  it <- itype[[s$Model]]; fs <- split(s$Free_slopes); fi <- split(s$Free_intercepts)
  full <- setdiff(names(y), union(fs, fi))   # items shared in every family: declared via invariance (mirt identification check)
  inv <- c(full, "free_means", "free_var")
  sv <- multipleGroup(y, 1, group = grp, itemtype = it, invariance = inv, pars = "values")
  sv <- sv[sv$item %in% names(y) & sv$est, ]
  if (it == "Rasch") {   # identical estimand: Python 1PL/PCM fixes a = 1 AND the reference variance at 1
    vv <- multipleGroup(y, 1, group = grp, itemtype = it, invariance = inv, pars = "values")
    r1 <- vv$group == scope[1] & vv$name == "COV_11"; vv$value[r1] <- 1; vv$est[r1] <- FALSE
  } else vv <- "values"
  cons <- list()
  for (item in setdiff(names(y), full)) for (nm in unique(sv$name[sv$item == item])) {
    slope <- nm == "a1" || grepl("^ak", nm); inter <- grepl("^d", nm)
    shared <- if (slope) !(item %in% fs) else if (inter) !(item %in% fi) else TRUE
    pn <- sv$parnum[sv$item == item & sv$name == nm]
    if (shared && length(pn) > 1) cons[[length(cons) + 1]] <- pn
  }
  m <- multipleGroup(y, 1, group = grp, itemtype = it, invariance = inv, constrain = cons, pars = if (is.data.frame(vv)) vv else NULL,
                     quadpts = P$solver$n_quadpts, TOL = P$solver$tol, technical = list(NCYCLES = P$solver$max_iter), verbose = FALSE)
  cf <- coef(m, simplify = TRUE)
  lat <- lapply(scope, function(n) list(Group = n, Mean = unname(cf[[n]]$means[1]), Variance = unname(cf[[n]]$cov[1, 1])))
  coefs[[k]] <- lapply(setNames(scope, scope), function(n) list(mean = unname(cf[[n]]$means[1]), var = unname(cf[[n]]$cov[1, 1]),
    items = lapply(names(y), function(i) as.list(coef(m)[[n]][[i]][1, ]))))
  out[[k]] <- data.frame(row = k - 1, LogLik = extract.mirt(m, "logLik"), Parameters = extract.mirt(m, "nest"),
                         Converged = extract.mirt(m, "converged"), Iterations = extract.mirt(m, "iterations"),
                         Latent = as.character(toJSON(lat, auto_unbox = TRUE, digits = NA)))
}
r <- do.call(rbind, out); write.csv(r, file.path(dir, "r_fits.csv"), row.names = FALSE)
writeLines(toJSON(coefs, auto_unbox = TRUE, digits = NA), file.path(dir, "r_coefficients.json"))
py <- read.csv(file.path(dir, "python_dif.csv"))
py$Holm_R_of_python_p <- NA_real_
for (key in unique(paste(py$Model, py$Contrast, py$Family))) {
  i <- paste(py$Model, py$Contrast, py$Family) == key; py$Holm_R_of_python_p[i] <- p.adjust(py$p_uncertified[i], "holm")
}
write.csv(py[, c("Model", "Contrast", "Groups", "Family", "Item", "Holm_R_of_python_p")], file.path(dir, "r_holm.csv"), row.names = FALSE)
writeLines(c(R.version.string, paste("mirt", packageVersion("mirt"))), file.path(dir, "r_versions.txt"))
