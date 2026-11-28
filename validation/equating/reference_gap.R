# Gap-closure independent R reference (separate from reference.R, whose archived runs stay unchanged).
suppressPackageStartupMessages({library(jsonlite); library(equate); library(plink); library(equateIRT)})
EQ <- equate::equate  # plink masks equate(); always use the equate package explicitly
F <- "validation/equating/fixtures/"
emit <- function(name, value) cat("EQREF", name, toJSON(value, auto_unbox = TRUE, digits = NA, na = "null"), "\n")
safe <- function(name, expr) tryCatch(emit(name, expr), error = function(e) emit(name, list(error = conditionMessage(e))))
emit("versions", list(R = R.version.string, equate = as.character(packageVersion("equate")),
     plink = as.character(packageVersion("plink")), equateIRT = as.character(packageVersion("equateIRT"))))
th <- seq(-4, 4, length.out = 41); w <- dnorm(th); w <- w / sum(w); wt <- as.weight(theta = th, weight = w)

# ---- CTT
eg <- read.csv(paste0(F, "ctt_eg.csv"))
fx <- freqtab(eg$score[eg$form == "X"], scales = 0:20); fy <- freqtab(eg$score[eg$form == "Y"], scales = 0:25)
hp <- function(f) { d <- as.data.frame(f); s <- equate:::sf(d, 3)
  m <- glm(data.frame(f = d[, 2], s), family = poisson, control = glm.control(epsilon = 1e-12, maxit = 1000))
  as.freqtab(cbind(d[, 1], fitted(m))) }
safe("ctt_eg_loglinear3_hp_eps1e-12", { sx <- hp(fx); sy <- hp(fy)
  list(yx = EQ(sx, sy, type = "equipercentile")$concordance$yx, sx = as.numeric(sx), sy = as.numeric(sy)) })
eu <- read.csv(paste0(F, "ctt_eg_unequal.csv"))
ux <- freqtab(eu$score[eu$form == "X"], scales = 0:20); uy <- freqtab(eu$score[eu$form == "Y"], scales = 0:20)
for (type in c("mean", "linear", "equipercentile", "circle-arc"))
  safe(paste0("ctt_egu_", type), list(yx = EQ(ux, uy, type = type)$concordance$yx))
sg <- read.csv(paste0(F, "ctt_sg.csv")); fxy <- freqtab(sg[, c("x", "y")], scales = list(0:20, 0:20))
safe("ctt_sg_circle-arc", list(yx = EQ(fxy, type = "circle-arc")$concordance$yx))
ne <- read.csv(paste0(F, "ctt_neat.csv"))
nx <- freqtab(ne[ne$group == "P", c("total", "anchor")], scales = list(0:20, 0:8))
ny <- freqtab(ne[ne$group == "Q", c("total", "anchor")], scales = list(0:20, 0:8))
for (m in c("tucker", "chained", "levine", "nominal weights", "braun/holland"))
  safe(paste0("ctt_neat_circle-arc_", gsub("[ /]", "", m)), list(yx = EQ(nx, ny, type = "circle-arc", method = m, ws = .5)$concordance$yx))
for (type in c("mean", "linear")) safe(paste0("ctt_neat_", type, "_levine_external"),
  list(yx = EQ(nx, ny, type = type, method = "levine", internal = FALSE, ws = .5)$concordance$yx))
safe("ctt_neat_linear_levine_lts_external", list(yx = EQ(nx, ny, type = "linear", method = "levine", internal = FALSE, lts = TRUE)$concordance$yx))
cb <- read.csv(paste0(F, "ctt_cb.csv"))
c1 <- freqtab(cb[cb$group == 1, c("x", "y")], scales = list(0:20, 0:20), design = "cb")
c2 <- freqtab(cb[cb$group == 2, c("x", "y")], scales = list(0:20, 0:20), design = "cb")
for (type in c("mean", "linear", "equipercentile")) safe(paste0("ctt_cb_", type), {
  e <- EQ(c1, c2, type = type); list(yx = e$concordance$yx, design = e$design) })

# ---- Multiple forms: equateIRT (dichotomous; D = 1 with a scaled by 1.7)
d <- read.csv(paste0(F, "irt_multi.csv"))
co3 <- lapply(c("A", "B", "C"), function(f) { z <- d[d$form == f, ]
  m <- cbind(Gussng = z$c, Dffclt = z$b, Dscrmn = 1.7 * z$a); rownames(m) <- z$item; m })
co1 <- lapply(c("A", "B", "C"), function(f) { z <- d[d$form == f, ]; m <- cbind(Dffclt = z$b); rownames(m) <- z$item; m })
for (v in c("3PL", "1PL")) {
  mods <- tryCatch(modIRT(coef = if (v == "3PL") co3 else co1, names = c("A", "B", "C"), ltparam = FALSE, lparam = FALSE, display = FALSE), error = function(e) e)
  # bisectorec dereferences covariance matrices even when unweighted; unweighted A/B do not depend on them.
  # Supply an explicit diagonal covariance (API requirement only; SE/weighted bisector are WITHHELD).
  if (!inherits(mods, "error")) mods <- tryCatch({ vv <- lapply(mods, function(m) { n <- names(m$coefficients); matrix(diag(1e-4, length(n)), length(n), dimnames = list(n, n)) })
    modIRT(coef = if (v == "3PL") co3 else co1, var = vv, names = c("A", "B", "C"), ltparam = FALSE, lparam = FALSE, display = FALSE) }, error = function(e) e)
  if (inherits(mods, "error")) { emit(paste0("eirt_", v), list(error = conditionMessage(mods))); next }
  for (m in c("mean-mean", "mean-gmean", "mean-sigma", "Haebara", "Stocking-Lord")) {
    safe(paste0("eirt_", v, "_direct_", m), {
      al <- alldirec(mods = mods, method = m, quadrature = TRUE, nq = 30)
      lapply(al, function(z) list(A = z$A, B = z$B, ni = z$ni)) })
    safe(paste0("eirt_", v, "_chain_bisector_", m), {
      al <- alldirec(mods = mods, method = m, quadrature = TRUE, nq = 30)
      ch <- chainec(direclist = al, pths = matrix(c("A", "B", "C"), 1))
      chr <- chainec(direclist = al, pths = matrix(c("C", "B", "A"), 1))
      e <- function(z) tryCatch({ q <- eqc(z); if (is.data.frame(q)) q else as.data.frame(q) }, error = function(err) conditionMessage(err))
      bis <- tryCatch(e(bisectorec(ecall = c(ch, al["A.C"]), weighted = FALSE, unweighted = TRUE)), error = function(err) conditionMessage(err))
      tse <- tryCatch(score(ch[[1]], method = "TSE", D = 1, se = FALSE), error = function(err) conditionMessage(err))
      ose <- tryCatch(score(ch[[1]], method = "OSE", D = 1, se = FALSE), error = function(err) conditionMessage(err))
      list(chain = e(ch), chain_raw = capture.output(print(ch)), chain_reverse = e(chr), bisector = bis, tse = tse, ose = ose) })
  }
}
safe("eirt_gauss_quad", { g <- statmod::gauss.quad.prob(30, dist = "normal"); list(nodes = g$nodes, weights = g$weights) })

# ---- Multiple groups: plink chain (dichotomous 3PL and GRM)
safe("plink_multi_3PL", {
  ms <- lapply(c("A", "B", "C"), function(f) as.matrix(d[d$form == f, c("a", "b", "c")]))
  it <- lapply(c("A", "B", "C"), function(f) d$item[d$form == f])
  cm <- function(i, j) { s <- intersect(it[[i]], it[[j]]); cbind(match(s, it[[i]]), match(s, it[[j]])) }
  pars <- as.irt.pars(ms, common = list(cm(1, 2), cm(2, 3)), cat = lapply(ms, function(m) rep(2, nrow(m))),
                      poly.mod = lapply(ms, function(m) as.poly.mod(nrow(m))), grp.names = c("A", "B", "C"))
  out <- plink(pars, base.grp = 1, D = 1.7, weights.t = wt, weights.f = wt)
  lc <- link.con(out); list(constants = lapply(lc, function(z) lapply(as.data.frame(z), as.list)), raw = capture.output(print(lc))) })
safe("plink_multi_GRM", {
  g <- read.csv(paste0(F, "irt_grm3.csv"))
  ms <- lapply(c("X", "Y", "Z"), function(f) as.matrix(g[g$form == f, c("a", "b1", "b2", "b3")]))
  it <- lapply(c("X", "Y", "Z"), function(f) g$item[g$form == f])
  cm <- function(i, j) { s <- intersect(it[[i]], it[[j]]); cbind(match(s, it[[i]]), match(s, it[[j]])) }
  pars <- as.irt.pars(ms, common = list(cm(1, 2), cm(2, 3)), cat = lapply(ms, function(m) rep(4, nrow(m))),
                      poly.mod = lapply(ms, function(m) as.poly.mod(nrow(m), "grm", list(seq_len(nrow(m))))), grp.names = c("X", "Y", "Z"))
  out <- plink(pars, base.grp = 1, D = 1.7, weights.t = wt, weights.f = wt)
  lc <- link.con(out); list(raw = capture.output(print(lc))) })

# ---- NRM: plink's documented act.nrm example (its own data and API)
data(act.nrm, package = "plink")
pm <- as.poly.mod(60, "nrm", 1:60)
p1 <- as.irt.pars(act.nrm$yr97, cat = rep(5, 60), poly.mod = pm)
p2 <- sep.pars(act.nrm$yr98, cat = rep(5, 60), poly.mod = pm)
safe("nrm_doc_example", { out <- plink(list(p1, p2), matrix(1:60, 60, 2)); out1 <- plink(list(p1, p2), matrix(1:60, 60, 2), symmetric = TRUE)
  list(nonsym = capture.output(print(link.con(out))), sym = capture.output(print(link.con(out1)))) })
safe("nrm_explicit_grid", { pp <- as.irt.pars(list(act.nrm$yr97, act.nrm$yr98), common = matrix(1:60, 60, 2), cat = list(rep(5, 60), rep(5, 60)), poly.mod = list(pm, pm))
  out <- plink(pp, base.grp = 2, weights.t = wt, weights.f = wt); out1 <- plink(pp, base.grp = 2, weights.t = wt, weights.f = wt, symmetric = TRUE)
  list(nonsym = capture.output(print(link.con(out))), sym = capture.output(print(link.con(out1)))) })
safe("nrm_prob", { pr <- mixed(p1, theta = c(-2, 0, 1.5)); list(prob = as.matrix(pr@prob[1:3, 1:12])) })
