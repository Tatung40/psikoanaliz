# Independent R reference for EserPsychometrics test equating & linking (deterministic fixtures, no simulation).
# Emits one line per block: EQREF <name> <json>. Failures are recorded (API unsupported vs execution error).
suppressPackageStartupMessages(library(jsonlite))
F <- "validation/equating/fixtures/"
emit <- function(name, value) cat("EQREF", name, toJSON(value, auto_unbox = TRUE, digits = NA, na = "null"), "\n")
safe <- function(name, expr) tryCatch(emit(name, expr), error = function(e) emit(name, list(error = conditionMessage(e))))
ver <- function(p) tryCatch(as.character(packageVersion(p)), error = function(e) NA)
emit("versions", list(R = R.version.string, equate = ver("equate"), plink = ver("plink"), equateIRT = ver("equateIRT")))
th <- seq(-4, 4, length.out = 41); w <- dnorm(th); w <- w / sum(w)

# ---------------- CTT: equate ----------------
if (requireNamespace("equate", quietly = TRUE)) {
  library(equate)
  eg <- read.csv(paste0(F, "ctt_eg.csv"))
  fx <- freqtab(eg$score[eg$form == "X"], scales = 0:20); fy <- freqtab(eg$score[eg$form == "Y"], scales = 0:25)
  for (type in c("mean", "linear", "equipercentile", "circle-arc"))
    safe(paste0("ctt_eg_", type), { e <- equate(fx, fy, type = type); list(yx = e$concordance$yx, coef = unname(e$coefficients)) })
  safe("ctt_eg_equipercentile_loglinear3", {
    e <- equate(fx, fy, type = "equipercentile", smoothmethod = "loglinear", degrees = 3)
    list(yx = e$concordance$yx, sx = as.numeric(presmoothing(fx, smoothmethod = "loglinear", degrees = 3)),
         sy = as.numeric(presmoothing(fy, smoothmethod = "loglinear", degrees = 3))) })
  sg <- read.csv(paste0(F, "ctt_sg.csv"))
  fxy <- freqtab(sg[, c("x", "y")], scales = list(0:20, 0:20))
  for (type in c("mean", "linear", "equipercentile")) {
    safe(paste0("ctt_sg_", type), { e <- equate(fxy, type = type); list(yx = e$concordance$yx, design = e$design) })
    safe(paste0("ctt_sgmargins_", type), { e <- equate(margin(fxy, 1), margin(fxy, 2), type = type); list(yx = e$concordance$yx) })
  }
  ne <- read.csv(paste0(F, "ctt_neat.csv"))
  nx <- freqtab(ne[ne$group == "P", c("total", "anchor")], scales = list(0:20, 0:8))
  ny <- freqtab(ne[ne$group == "Q", c("total", "anchor")], scales = list(0:20, 0:8))
  combos <- list(c("mean", "nominal weights"), c("mean", "tucker"), c("mean", "levine"), c("mean", "chained"),
                 c("linear", "nominal weights"), c("linear", "tucker"), c("linear", "levine"), c("linear", "braun/holland"),
                 c("linear", "chained"), c("equipercentile", "frequency estimation"), c("equipercentile", "chained"))
  for (cm in combos) for (ws in c(-1, 0.5)) {
    nm <- paste0("ctt_neat_", cm[1], "_", gsub("[ /]", "", cm[2]), if (ws < 0) "" else "_ws05")
    safe(nm, { e <- if (ws < 0) equate(nx, ny, type = cm[1], method = cm[2]) else equate(nx, ny, type = cm[1], method = cm[2], ws = ws)
      list(yx = e$concordance$yx, ws = e$ws, coef = unname(e$coefficients), internal = isTRUE(e$internal)) })
  }
  safe("ctt_neat_linear_levine_lts", { e <- equate(nx, ny, type = "linear", method = "levine", lts = TRUE); list(yx = e$concordance$yx) })
  safe("ctt_neat_linear_tucker_internal", { e <- equate(nx, ny, type = "linear", method = "tucker", internal = TRUE); list(yx = e$concordance$yx) })
  safe("ctt_src_freqest", paste(deparse(equate:::freqest), collapse = "\n"))
  safe("ctt_src_equipercentile", paste(deparse(equate:::equipercentile), collapse = "\n"))
  safe("ctt_src_linear", paste(deparse(equate:::linear), collapse = "\n"))
  safe("ctt_src_loglinear", paste(deparse(equate:::loglinear), collapse = "\n"))
  safe("ctt_eg_equate_formals", names(formals(equate:::equate.freqtab)))
} else emit("ctt_unavailable", list(error = "equate not installed"))

# ---------------- IRT: plink ----------------
if (!requireNamespace("plink", quietly = TRUE)) emit("plink_unavailable", list(error = "plink not installed")) else {
  library(plink)
  d <- read.csv(paste0(F, "irt_dich.csv")); x <- d[d$form == "X", ]; y <- d[d$form == "Y", ]
  common <- cbind(match(paste0("C", 1:8), x$item), match(paste0("C", 1:8), y$item))
  wt <- as.weight(theta = th, weight = w)
  for (variant in c("3PL", "2PL", "1PL")) {
    px <- as.matrix(x[, c("a", "b", "c")]); py <- as.matrix(y[, c("a", "b", "c")])
    if (variant != "3PL") { px[, 3] <- 0; py[, 3] <- 0 }
    if (variant == "1PL") { px[, 1] <- 1; py[, 1] <- 1 }
    pm <- as.poly.mod(nrow(px))
    pars <- as.irt.pars(list(X = px, Y = py), common = common, cat = list(rep(2, nrow(px)), rep(2, nrow(py))),
                        poly.mod = list(pm, pm), grp.names = c("X", "Y"))
    for (sym in c(FALSE, TRUE)) safe(paste0("plink_dich_", variant, if (sym) "_sym" else ""), {
      out <- plink(pars, base.grp = 2, D = 1.7, weights.t = wt, weights.f = wt, symmetric = sym)
      lc <- link.con(out); list(constants = lapply(lc, function(z) as.list(z)), raw = capture.output(print(lc))) })
    safe(paste0("plink_dich_", variant, "_equate"), {
      out <- plink(pars, base.grp = 2, D = 1.7, weights.t = wt, weights.f = wt, rescale = "SL")
      tse <- equate(out, method = "TSE", D = 1.7)
      ose <- equate(out, method = "OSE", weights1 = wt, weights2 = wt, syn.weights = c(.5, .5), D = 1.7)
      list(tse = tse, ose = ose) })
  }
  safe("plink_dich_1PL_equate_MM", {
    px <- as.matrix(x[, c("a", "b", "c")]); py <- as.matrix(y[, c("a", "b", "c")]); px[, 3] <- 0; py[, 3] <- 0; px[, 1] <- 1; py[, 1] <- 1
    pm <- as.poly.mod(nrow(px)); pars <- as.irt.pars(list(X = px, Y = py), common = common, cat = list(rep(2, nrow(px)), rep(2, nrow(py))), poly.mod = list(pm, pm), grp.names = c("X", "Y"))
    out <- plink(pars, base.grp = 2, D = 1.7, weights.t = wt, weights.f = wt, rescale = "MM")
    list(tse = equate(out, method = "TSE", D = 1.7), ose = equate(out, method = "OSE", weights1 = wt, weights2 = wt, syn.weights = c(.5, .5), D = 1.7)) })
  safe("plink_dich_prob", list(p = mixed(as.irt.pars(as.matrix(x[, c("a", "b", "c")]), cat = rep(2, nrow(x)),
       poly.mod = as.poly.mod(nrow(x))), theta = c(-2, 0, 1.5), D = 1.7)$prob))
  pp <- read.csv(paste0(F, "irt_poly.csv"))
  mats <- function(z, model) {
    k <- max(z$ncat)
    if (model == "NRM") return(as.matrix(cbind(z[, paste0("a", 0:(k - 1))], z[, paste0("c", 0:(k - 1))])))
    as.matrix(z[, c("a", paste0("b", 1:(k - 1)))]) }
  for (model in c("GRM", "GPCM", "PCM", "NRM")) {
    zx <- pp[pp$model == model & pp$form == "X", ]; zy <- pp[pp$model == model & pp$form == "Y", ]
    rm <- c(GRM = "grm", GPCM = "gpcm", PCM = "gpcm", NRM = "nrm")[[model]]
    cm <- cbind(match(paste0("C", 1:5), zx$item), match(paste0("C", 1:5), zy$item))
    mk <- function(z) as.poly.mod(nrow(z), rm, list(seq_len(nrow(z))))
    safe(paste0("plink_poly_", model, "_prob"), list(p = mixed(as.irt.pars(mats(zx, model), cat = zx$ncat, poly.mod = mk(zx)),
        theta = c(-2, 0, 1.5), D = 1.7)$prob))
    pars <- tryCatch(as.irt.pars(list(X = mats(zx, model), Y = mats(zy, model)), common = cm, cat = list(zx$ncat, zy$ncat),
                     poly.mod = list(mk(zx), mk(zy)), grp.names = c("X", "Y")), error = function(e) e)
    if (inherits(pars, "error")) { emit(paste0("plink_poly_", model), list(error = conditionMessage(pars))); next }
    for (sym in c(FALSE, TRUE)) safe(paste0("plink_poly_", model, if (sym) "_sym" else ""), {
      out <- plink(pars, base.grp = 2, D = 1.7, weights.t = wt, weights.f = wt, symmetric = sym)
      list(constants = lapply(link.con(out), function(z) as.list(z))) })
    if (model == "PCM") safe("plink_poly_PCM_equate_MM", {
      out <- plink(pars, base.grp = 2, D = 1.7, weights.t = wt, weights.f = wt, rescale = "MM")
      list(tse = equate(out, method = "TSE", D = 1.7),
           ose = equate(out, method = "OSE", weights1 = wt, weights2 = wt, syn.weights = c(.5, .5), D = 1.7)) })
    if (model != "NRM") safe(paste0("plink_poly_", model, "_equate"), {
      out <- plink(pars, base.grp = 2, D = 1.7, weights.t = wt, weights.f = wt, rescale = "SL")
      list(tse = equate(out, method = "TSE", D = 1.7),
           ose = equate(out, method = "OSE", weights1 = wt, weights2 = wt, syn.weights = c(.5, .5), D = 1.7)) })
  }
  # Mixed format: dichotomous 3PL + GPCM items; anchors C1..C8 (3PL) and C1..C5 (GPCM).
  safe("plink_mixed", {
    gx <- pp[pp$model == "GPCM" & pp$form == "X", ]; gy <- pp[pp$model == "GPCM" & pp$form == "Y", ]
    kx <- max(gx$ncat)
    bind <- function(dd, g) { m1 <- as.matrix(dd[, c("a", "b", "c")]); m2 <- mats(g, "GPCM")
      out <- matrix(NA, nrow(m1) + nrow(m2), max(3, ncol(m2))); out[seq_len(nrow(m1)), 1:3] <- m1
      out[nrow(m1) + seq_len(nrow(m2)), seq_len(ncol(m2))] <- m2; out }
    mx <- bind(x, gx); my <- bind(y, gy)
    pmx <- as.poly.mod(nrow(mx), c("drm", "gpcm"), list(1:nrow(x), nrow(x) + 1:nrow(gx)))
    pmy <- as.poly.mod(nrow(my), c("drm", "gpcm"), list(1:nrow(y), nrow(y) + 1:nrow(gy)))
    cm <- rbind(common, cbind(nrow(x) + match(paste0("C", 1:5), gx$item), nrow(y) + match(paste0("C", 1:5), gy$item)))
    pars <- as.irt.pars(list(X = mx, Y = my), common = cm, cat = list(c(rep(2, nrow(x)), gx$ncat), c(rep(2, nrow(y)), gy$ncat)),
                        poly.mod = list(pmx, pmy), grp.names = c("X", "Y"))
    out <- plink(pars, base.grp = 2, D = 1.7, weights.t = wt, weights.f = wt, rescale = "SL")
    list(constants = lapply(link.con(out), function(z) as.list(z)), tse = equate(out, method = "TSE", D = 1.7),
         ose = equate(out, method = "OSE", weights1 = wt, weights2 = wt, syn.weights = c(.5, .5), D = 1.7)) })
}

# ---------------- IRT: equateIRT (second dichotomous reference; grid-free methods) ----------------
if (requireNamespace("equateIRT", quietly = TRUE)) {
  library(equateIRT)
  d <- read.csv(paste0(F, "irt_dich.csv"))
  co <- lapply(c("X", "Y"), function(f) { z <- d[d$form == f, ]
    m <- cbind(Gussng = z$c, Dffclt = z$b, Dscrmn = 1.7 * z$a); rownames(m) <- z$item; m })
  safe("equateIRT_dich_3PL", {
    mods <- modIRT(coef = co, names = c("X", "Y"), ltparam = FALSE, lparam = FALSE, display = FALSE)
    res <- lapply(c("mean-mean", "mean-sigma", "Haebara", "Stocking-Lord"), function(m) {
      r <- direc(mods = mods, which = c("X", "Y"), method = m); list(method = m, A = r$A, B = r$B) })
    list(res = res) })
  safe("equateIRT_formals", list(direc = names(formals(direc)), modIRT = names(formals(modIRT))))
} else emit("equateIRT_unavailable", list(error = "equateIRT not installed"))
