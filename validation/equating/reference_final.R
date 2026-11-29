# Final-cycle independent R reference (frozen scope): equateMultiple, kequate, plink multi-group score equating.
suppressPackageStartupMessages({library(jsonlite); library(equateIRT); library(equateMultiple); library(kequate); library(plink)})
F <- "validation/equating/fixtures/"
emit <- function(name, value) cat("EQREF", name, toJSON(value, auto_unbox = TRUE, digits = NA, na = "null"), "\n")
safe <- function(name, expr) tryCatch(emit(name, expr), error = function(e) emit(name, list(error = conditionMessage(e))))
emit("versions", list(R = R.version.string, equateIRT = as.character(packageVersion("equateIRT")),
     equateMultiple = as.character(packageVersion("equateMultiple")), kequate = as.character(packageVersion("kequate")),
     plink = as.character(packageVersion("plink"))))

# ---- 1. Simultaneous multiple-form linking: equateMultiple::multiec (dichotomous; D = 1, a scaled by 1.7)
d <- read.csv(paste0(F, "irt_multi.csv"))
co <- function(v) lapply(c("A", "B", "C"), function(f) { z <- d[d$form == f, ]
  m <- switch(v, "3PL" = cbind(Gussng = z$c, Dffclt = z$b, Dscrmn = 1.7 * z$a), "2PL" = cbind(Dffclt = z$b, Dscrmn = 1.7 * z$a), "1PL" = cbind(Dffclt = z$b))
  rownames(m) <- z$item; m })
for (v in c("3PL", "2PL", "1PL")) {
  mods <- modIRT(coef = co(v), names = c("A", "B", "C"), ltparam = FALSE, lparam = FALSE, display = FALSE)
  for (m in c("mean-mean", "mean-gmean", "irf", "trf")) for (base in c(1, 2))
    safe(paste0("multi_", v, "_", m, "_base", base), {
      e <- multiec(mods = mods, base = base, method = m, se = FALSE, nq = 30, trace = FALSE)
      list(A = as.list(e$A), B = as.list(e$B), convergence = e$convergence, itmp = e$itmp) })
  safe(paste0("multi_", v, "_lik_without_covariance"), {
    e <- multiec(mods = mods, base = 1, method = "lik", se = FALSE, trace = FALSE); list(A = as.list(e$A), B = as.list(e$B)) })
}

# ---- 2. Kernel equating: kequate (smoothed = FALSE: score probabilities supplied directly)
eu <- read.csv(paste0(F, "ctt_eg_unequal.csv"))
rx <- tabulate(eu$score[eu$form == "X"] + 1, 21); ry <- tabulate(eu$score[eu$form == "Y"] + 1, 21)
sg <- read.csv(paste0(F, "ctt_sg.csv")); P <- table(factor(sg$x, 0:20), factor(sg$y, 0:20))
cb <- read.csv(paste0(F, "ctt_cb.csv"))
P12 <- table(factor(cb$x[cb$group == 1], 0:20), factor(cb$y[cb$group == 1], 0:20))
P21 <- table(factor(cb$x[cb$group == 2], 0:20), factor(cb$y[cb$group == 2], 0:20))
ne <- read.csv(paste0(F, "ctt_neat.csv")); p <- ne[ne$group == "P", ]; q <- ne[ne$group == "Q", ]
PP <- table(factor(p$total, 0:20), factor(p$anchor, 0:8)); QQ <- table(factor(q$total, 0:20), factor(q$anchor, 0:8))
pr <- function(t) { m <- unclass(t) / sum(t); matrix(as.numeric(m), nrow(m)) }
kout <- function(k) { e <- getEquating(k); list(eqYx = e$eqYx, h = as.list(getH(k))) }
for (kern in c("gaussian", "logistic", "uniform")) {
  safe(paste0("ke_EG_", kern), kout(kequate("EG", 0:20, 0:20, rx / sum(rx), ry / sum(ry), N = sum(rx), M = sum(ry), smoothed = FALSE, kernel = kern)))
  safe(paste0("ke_SG_", kern), kout(kequate("SG", 0:20, 0:20, pr(P), N = nrow(sg), smoothed = FALSE, kernel = kern)))
  safe(paste0("ke_CB_", kern), kout(kequate("CB", 0:20, 0:20, pr(P12), pr(P21), N = sum(cb$group == 1), M = sum(cb$group == 2), smoothed = FALSE, kernel = kern)))
  safe(paste0("ke_NEAT_PSE_", kern), kout(kequate("NEAT_PSE", 0:20, 0:20, pr(PP), pr(QQ), N = nrow(p), M = nrow(q), w = 0.5, smoothed = FALSE, kernel = kern)))
  safe(paste0("ke_NEAT_CE_", kern), kout(kequate("NEAT_CE", 0:20, 0:20, 0:8, pr(PP), pr(QQ), N = nrow(p), M = nrow(q), smoothed = FALSE, kernel = kern)))
}
safe("ke_src_cdfce", paste(deparse(kequate:::cdfce), collapse = "\n"))
safe("ke_src_NEAT_CE_unsmoothed", paste(deparse(kequate:::kequateNEAT_CE), collapse = "\n"))
safe("ke_src_NEAT_PSE_unsmoothed", paste(deparse(kequate:::kequateNEAT_PSE), collapse = "\n"))

# ---- 3. Polytomous multi-group (chain) score equating: plink
th <- seq(-4, 4, length.out = 41); w <- dnorm(th); w <- w / sum(w); wt <- as.weight(theta = th, weight = w)
for (model in c("GRM", "GPCM")) safe(paste0("plink_chain_", model), {
  g <- read.csv(paste0(F, if (model == "GRM") "irt_grm3.csv" else "irt_gpcm3.csv"))
  fs <- c("X", "Y", "Z"); bc <- if (model == "GRM") c("b1", "b2", "b3") else c("b1", "b2", "b3", "b4")
  ms <- lapply(fs, function(f) as.matrix(g[g$form == f, c("a", bc)]))
  cats <- lapply(fs, function(f) if (model == "GRM") rep(4, sum(g$form == f)) else g$ncat[g$form == f])
  it <- lapply(fs, function(f) g$item[g$form == f])
  cm <- function(i, j) { s <- intersect(it[[i]], it[[j]]); cbind(match(s, it[[i]]), match(s, it[[j]])) }
  rm <- if (model == "GRM") "grm" else "gpcm"
  pars <- as.irt.pars(ms, common = list(cm(1, 2), cm(2, 3)), cat = cats,
                      poly.mod = lapply(ms, function(m) as.poly.mod(nrow(m), rm, list(seq_len(nrow(m))))), grp.names = fs)
  out <- plink(pars, rescale = "SL", base.grp = 1, D = 1.7, weights.t = wt, weights.f = wt)
  list(constants = capture.output(print(link.con(out))),
       tse = equate(out, method = "TSE", base.grp = 1, D = 1.7),
       ose = equate(out, method = "OSE", base.grp = 1, weights1 = wt, syn.weights = c(.5, .5), D = 1.7)) })
