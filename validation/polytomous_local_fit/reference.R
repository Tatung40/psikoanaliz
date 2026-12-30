# R reference for the local dependence and item fit statistics of polytomous models.
# Usage: Rscript reference.R MIRT_LIBRARY CASE.json OUTPUT.json   (extra libraries through R_LIBS)
#
# base   : own calculation in base R from the exported slopes and intercepts, without mirt
# fixed  : mirt with the same item parameters held fixed
# free   : mirt calibrated by itself on the same responses
args <- commandArgs(TRUE)
.libPaths(c(args[1], .libPaths()))
suppressPackageStartupMessages({library(mirt); library(jsonlite)})
f <- fromJSON(args[2])
x <- f$data; J <- ncol(x); colnames(x) <- paste0("i", 1:J)
K <- f$K; first <- cumsum(c(1, K))[1:J]
s <- lapply(1:J, function(j) f$slope[first[j] + 0:(K[j] - 1)])
d <- lapply(1:J, function(j) f$intercept[first[j] + 0:(K[j] - 1)])
z <- seq(-6, 6, length.out = f$nodes); w <- dnorm(z); w <- w / sum(w)
ordered <- f$model != "NRM"

# ---------------------------------------------------------------- base R
prob <- function(j, t) {
  if (f$model == "GRM") {
    cum <- cbind(1, sapply(2:K[j], function(k) plogis(s[[j]][k] * t + d[[j]][k])), 0)
    cum <- matrix(cum, length(t)); p <- cum[, 1:K[j], drop = FALSE] - cum[, 2:(K[j] + 1), drop = FALSE]
  } else {
    p <- exp(outer(t, s[[j]]) + rep(d[[j]], each = length(t))); p <- p / rowSums(p)
  }
  p
}
P <- lapply(1:J, prob, t = z)
like <- matrix(1, nrow(x), length(z))
for (j in 1:J) { seen <- !is.na(x[, j]); like[seen, ] <- like[seen, ] * t(P[[j]])[x[seen, j] + 1, ] }
eap <- as.vector((like %*% (w * z)) / (like %*% w))
q3 <- function(t) {
  r <- sapply(1:J, function(j) x[, j] - as.vector(prob(j, t) %*% (0:(K[j] - 1))))
  cor(r, use = "pairwise.complete.obs")
}
wle <- function(row) {                                   # Warm (1989): numerical derivatives of the category probabilities
  use <- which(!is.na(row)); h <- 1e-4
  g <- function(t) { a <- b <- i <- 0
    for (j in use) { p <- prob(j, c(t - h, t, t + h)); p1 <- (p[3, ] - p[1, ]) / (2 * h); p2 <- (p[3, ] - 2 * p[2, ] + p[1, ]) / h^2
      a <- a + p1[row[j] + 1] / p[2, row[j] + 1]; i <- i + sum(p1^2 / p[2, ]); b <- b + sum(p1 * p2 / p[2, ]) }
    a + b / (2 * i) }
  uniroot(g, c(-7, 7), tol = 1e-10, extendInt = "downX")$root
}
pairs <- list()
for (i in 1:(J - 1)) for (j in (i + 1):J) {
  O <- table(factor(x[, i], 0:(K[i] - 1)), factor(x[, j], 0:(K[j] - 1)))
  E <- sum(O) * t(P[[i]]) %*% (P[[j]] * w)
  X2 <- sum((O - E)^2 / E); G2 <- 2 * sum(ifelse(O > 0, O * log(O / E), 0)); df <- (K[i] - 1) * (K[j] - 1)
  pairs[[length(pairs) + 1]] <- c(i, j, X2, G2, df, pchisq(X2, df, lower.tail = FALSE), sqrt(X2 / sum(O) / (min(K[i], K[j]) - 1)), min(E))
}
base <- list(eap = eap, pairs = do.call(rbind, pairs))
if (ordered) {
  base$q3_eap <- q3(eap)
  some <- which(!is.na(unlist(lapply(f$wle, function(v) if (is.null(v)) NA else v))))[1:25]
  base$wle_rows <- some; base$wle <- sapply(some, function(r) wle(x[r, ]))
  whole <- x[!apply(is.na(x), 1, any), , drop = FALSE]
  dist <- function(items) { L <- matrix(1, 1, length(z))
    for (j in items) { M <- matrix(0, nrow(L) + K[j] - 1, length(z))
      for (k in 1:K[j]) M[k:(k + nrow(L) - 1), ] <- M[k:(k + nrow(L) - 1), ] + sweep(L, 2, P[[j]][, k], "*"); L <- M }
    L }
  total <- dist(1:J) %*% w; N <- tabulate(rowSums(whole) + 1, length(total))
  base$expected <- lapply(1:J, function(i) { rest <- dist((1:J)[-i]); E <- matrix(0, length(total), K[i])
    for (k in 1:K[i]) E[k:(k + nrow(rest) - 1), k] <- rest %*% (w * P[[i]][, k])
    E / as.vector(total) * N })
}

# ---------------------------------------------------------------- mirt
type <- c(GRM = "graded", PCM = "Rasch", GPCM = "gpcm", RSM = "rsm", NRM = "nominal")[f$model]
lim <- c(-6, 6) * f$sd                                   # mirt works in the metric theta = sd * z
tables <- function(m, dat) {
  out <- list()
  suppressMessages({
    ld <- residuals(m, type = "LD", df.p = TRUE, verbose = FALSE, theta_lim = lim, quadpts = f$nodes)
    g2 <- residuals(m, type = "LDG2", df.p = TRUE, verbose = FALSE, theta_lim = lim, quadpts = f$nodes)
    out$LD <- unclass(ld$LD); out$LD_df <- unclass(ld$df.p); out$LDG2 <- unclass(g2$LDG2); out$LDG2_df <- unclass(g2$df.p)
    th <- fscores(m, method = "EAP", full.scores = TRUE, theta_lim = lim, quadpts = f$nodes)
    out$eap <- as.vector(th) / f$sd
    out$Q3 <- unclass(residuals(m, type = "Q3", Theta = matrix(th), verbose = FALSE))
  })
  out
}
sx2 <- function(m) {
  fit <- itemfit(m, "S_X2", theta_lim = lim, quadpts = f$nodes)
  tab <- itemfit(m, "S_X2", theta_lim = lim, quadpts = f$nodes, return.tables = TRUE)
  list(stat = fit$S_X2, df = fit$df.S_X2, p = fit$p.S_X2, rmsea = fit$RMSEA.S_X2, O = unname(tab$O), E = unname(tab$E))
}
values <- function(dat, sv) {
  for (j in 1:J) {
    put <- function(n, v) sv$value[sv$item == colnames(dat)[j] & sv$name == n] <<- v
    if (K[j] == 2) {                                     # one slope and one intercept, called d or d1
      if (f$model != "PCM") put("a1", s[[j]][2] - s[[j]][1]); for (n in c("d", "d1")) put(n, d[[j]][2] - d[[j]][1]); next
    }
    if (f$model == "GRM") { put("a1", s[[j]][2]); for (k in 2:K[j]) put(paste0("d", k - 1), d[[j]][k]) }
    if (f$model == "GPCM") { put("a1", s[[j]][2]); for (k in 2:K[j]) put(paste0("d", k - 1), d[[j]][k]) }
    if (f$model == "PCM") for (k in 2:K[j]) put(paste0("d", k - 1), d[[j]][k])
    if (f$model == "NRM") { put("a1", 1); for (k in 1:K[j]) { put(paste0("ak", k - 1), s[[j]][k]); put(paste0("d", k - 1), d[[j]][k]) } }
    if (f$model == "RSM") { b <- -diff(d[[1]]); for (k in seq_along(b)) put(paste0("b", k), b[k]); put("c", (d[[j]][2] - d[[1]][2])) }
  }
  if (f$model %in% c("PCM", "RSM")) sv$value[sv$name == "COV_11"] <- f$sd^2
  sv
}
fixed <- function(dat) {
  sv <- values(dat, mirt(dat, 1, type, pars = "values", verbose = FALSE))
  mirt(dat, 1, type, pars = sv, TOL = NaN, verbose = FALSE, quadpts = f$nodes, technical = list(theta_lim = lim))
}
m <- fixed(x); ref <- tables(m, x); ref$loglik <- extract.mirt(m, "logLik")
free <- tryCatch({
  m1 <- mirt(x, 1, type, TOL = 1e-9, verbose = FALSE, quadpts = f$nodes, technical = list(NCYCLES = 20000, theta_lim = lim))
  c(tables(m1, x), loglik = extract.mirt(m1, "logLik"), converged = extract.mirt(m1, "converged"),
    if (!anyNA(x)) list(sx2 = sx2(m1)))
}, error = function(e) list(error = conditionMessage(e)))
if (!anyNA(x)) ref$sx2 <- sx2(m)
if (anyNA(x) && ordered) ref$sx2 <- sx2(fixed(whole))
if (!ordered && !anyNA(x)) {                             # recode the categories of the nominal model: the fit is the same
  y <- x; for (j in 1:J) y[, j] <- K[j] - 1 - x[, j]
  s0 <- s; d0 <- d; s <- lapply(s, rev); d <- lapply(d, rev)
  m2 <- fixed(y); ref$recoded <- list(LD = unclass(suppressMessages(residuals(m2, type = "LD", verbose = FALSE, theta_lim = lim, quadpts = f$nodes))),
                                      loglik = extract.mirt(m2, "logLik"), sx2 = sx2(m2)$stat)
  for (j in 1:J) if (K[j] > 2) { at <- c(2, 1, 3:K[j]); y[, j] <- match(x[, j] + 1, at) - 1; s[[j]] <- s0[[j]][at]; d[[j]] <- d0[[j]][at] } else { y[, j] <- x[, j]; s[[j]] <- s0[[j]]; d[[j]] <- d0[[j]] }
  m3 <- fixed(y); ref$swapped <- list(LD = unclass(suppressMessages(residuals(m3, type = "LD", verbose = FALSE, theta_lim = lim, quadpts = f$nodes))),
                                      loglik = extract.mirt(m3, "logLik"), sx2 = sx2(m3)$stat)
}
write(toJSON(list(name = f$name, mirt = as.character(packageVersion("mirt")), R = R.version.string, base = base, fixed = ref, free = free),
             digits = I(17), na = "null", null = "null", auto_unbox = TRUE, matrix = "rowmajor"), args[3])
