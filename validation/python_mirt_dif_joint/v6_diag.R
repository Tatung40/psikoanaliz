# RECOVERY_PROTOCOL_V6 diagnostics of the evaluate-only path on archived row-80 coefficients (no fitting).
suppressPackageStartupMessages({library(mirt); library(jsonlite)})
stopifnot(as.character(packageVersion("mirt")) == "1.48", as.character(getRversion()) == "4.6.1")
src <- "validation/evidence/python_mirt_dif_joint_305/baseline"; ev <- "validation/evidence/recovery_v5/recovery"
row <- 80L; q <- 201L
spec <- read.csv(file.path(src, "python_fits.csv"), stringsAsFactors = FALSE, colClasses = c(Free_slopes = "character", Free_intercepts = "character"))
split <- function(s) if (is.na(s) || !nzchar(s)) character() else strsplit(s, ",", fixed = TRUE)[[1]]
s <- spec[row + 1, ]; d <- read.csv(file.path(src, paste0("data_", s$Fixture, ".csv")), check.names = FALSE)
scope <- strsplit(s$Groups, " | ", fixed = TRUE)[[1]]
g <- unname(c(R = "reference", F0 = "F0", F1 = "F1")[d$G3]); keep <- g %in% scope
y <- d[keep, setdiff(names(d), "G3")]; grp <- factor(g[keep], levels = scope); items <- names(y)
fs <- split(s$Free_slopes); fi <- split(s$Free_intercepts); full <- setdiff(items, union(fs, fi))
inv <- c(full, "free_means", "free_var")
base_sv <- function() multipleGroup(y, 1, group = grp, itemtype = "4PL", invariance = inv, pars = "values", quadpts = q)
sv0 <- base_sv()
cons <- list()
for (item in setdiff(items, full)) for (nm in unique(sv0$name[sv0$item == item & sv0$est])) {
  shared <- if (nm == "a1") !(item %in% fs) else if (nm == "d") !(item %in% fi) else TRUE
  pn <- sv0$parnum[sv0$item == item & sv0$name == nm & sv0$est]; if (shared && length(pn) > 1) cons[[length(cons) + 1]] <- pn }
set_values <- function(sv, v) {
  for (gr in scope) { cg <- v[[gr]]
    for (j in seq_along(items)) for (nm in names(cg$items[[j]])) sv$value[sv$group == gr & sv$item == items[j] & sv$name == nm] <- cg$items[[j]][[nm]]
    sv$value[sv$group == gr & sv$name == "MEAN_1"] <- cg$mean; sv$value[sv$group == gr & sv$name == "COV_11"] <- cg$var }
  sv }
intended <- function(v) do.call(rbind, lapply(scope, function(gr) { cg <- v[[gr]]
  rbind(do.call(rbind, lapply(seq_along(items), function(j) data.frame(group = gr, item = items[j], name = names(cg$items[[j]]), value = unlist(cg$items[[j]])))),
        data.frame(group = gr, item = "GROUP", name = c("MEAN_1", "COV_11"), value = c(cg$mean, cg$var))) }))
manual_ll <- function(v) {                                   # independent R marginal log-likelihood on mirt's 201-node grid
  th <- seq(-6, 6, length.out = q); tot <- 0
  for (gr in scope) { cg <- v[[gr]]; Y <- as.matrix(y[grp == gr, ]); w <- dnorm(th, cg$mean, sqrt(cg$var)); w <- w / sum(w)
    LL <- matrix(0, nrow(Y), q)
    for (j in seq_along(items)) { p <- cg$items[[j]]; P1 <- p$g + (p$u - p$g) / (1 + exp(-(p$a1 * th + p$d)))
      LL <- LL + outer(Y[, j], log(P1)) + outer(1 - Y[, j], log(1 - P1)) }
    tot <- tot + sum(log(exp(LL) %*% w)) }
  tot }
variants <- list(
  V1_old = function(sv) { sv$lbound[sv$item %in% items] <- -Inf; sv$ubound[sv$item %in% items] <- Inf
    multipleGroup(y, 1, group = grp, itemtype = "4PL", invariance = inv, constrain = cons, pars = sv, quadpts = q, TOL = NaN, verbose = FALSE) },
  V2_allfixed_noconstraints = function(sv) { sv$est <- FALSE
    multipleGroup(y, 1, group = grp, itemtype = "4PL", pars = sv, quadpts = q, TOL = NaN, verbose = FALSE) },
  V3_allfixed_constraints = function(sv) { sv$est <- FALSE
    multipleGroup(y, 1, group = grp, itemtype = "4PL", invariance = inv, constrain = cons, pars = sv, quadpts = q, TOL = NaN, verbose = FALSE) },
  V4_old_bounds_kept = function(sv) multipleGroup(y, 1, group = grp, itemtype = "4PL", invariance = inv, constrain = cons, pars = sv, quadpts = q, TOL = NaN, verbose = FALSE))
rows <- fromJSON(gsub("\\bNaN\\b", "null", paste(readLines(file.path(ev, "rows.json"), warn = FALSE), collapse = "")), simplifyVector = FALSE)[[1]]   # Python JSON NaN -> null
st <- function(id) Filter(function(z) z$start == id, rows$starts)[[1]]
sets <- list(EM_S3 = list(v = fromJSON(file.path(ev, "80_S3.json"), simplifyVector = FALSE)$coefficients, target = -12701.3053604531),
             POL_S3 = list(v = st("S3")$coefficients, target = st("S3")$native_loglik),
             POL_S5 = list(v = st("S5")$coefficients, target = st("S5")$native_loglik))
out <- list()
for (sn in names(sets)) { v <- sets[[sn]]$v; it <- intended(v); man <- manual_ll(v)
  for (vn in names(variants)) {
    r <- tryCatch({
      m <- variants[[vn]](set_values(base_sv(), v)); mv <- mod2values(m)
      key <- paste(it$group, it$item, it$name); mk <- paste(mv$group, ifelse(mv$class == "GroupPars", "GROUP", mv$item), mv$name)
      dv <- abs(mv$value[match(key, mk)] - it$value); worst <- it[which.max(dv), ]
      linked <- if (length(cons)) max(sapply(cons, function(p) diff(range(mv$value[match(p, mv$parnum)])))) else 0
      th <- matrix(seq(-4, 4, length.out = 9)); pd <- 0
      for (gr in scope) for (j in seq_along(items)) { p <- v[[gr]]$items[[j]]
        pr <- probtrace(extract.item(m, j, group = gr), th)[, 2]; pd <- max(pd, abs(pr - (p$g + (p$u - p$g) / (1 + exp(-(p$a1 * th + p$d)))))) }
      list(loglik = extract.mirt(m, "logLik"), d_target = extract.mirt(m, "logLik") - sets[[sn]]$target, manual = man, d_manual_target = man - sets[[sn]]$target,
           max_value_diff = max(dv, na.rm = TRUE), worst = paste(worst$group, worst$item, worst$name, worst$value, mv$value[match(paste(worst$group, worst$item, worst$name), mk)]),
           unmatched = sum(is.na(match(key, mk))), linked_spread = linked, max_prob_diff = pd)
    }, error = function(e) list(error = conditionMessage(e)))
    out[[paste(sn, vn)]] <- r; cat(sn, vn, toJSON(r, auto_unbox = TRUE, digits = 10), "\n") } }
dir.create("v6_out", showWarnings = FALSE); writeLines(toJSON(out, auto_unbox = TRUE, digits = NA), "v6_out/diag.json")
