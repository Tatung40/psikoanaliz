# Marginal maximum likelihood of the nominal response model (NRM; Bock, 1972) in equivalent, identified parameterizations. Base R;
# mirt only for its own calibration. Usage: Rscript nrm_calibration.R [MIRT_LIBRARY]
#
# P(x = k | t) is proportional to exp(a_k t + c_k), t ~ N(0, 1). Adding a constant to all a_k or to all c_k changes nothing, so every
# item has K - 1 free slopes and K - 1 free intercepts. The forms below are linear maps of each other and have the same maximum:
#   first : a_0 = c_0 = 0            last  : a_{K-1} = c_{K-1} = 0            sum : sum a_k = sum c_k = 0
# The form a_k = a1 * s_k with s_0 = 0 and s_{K-1} = K - 1 (used by mirt) covers the same models only if a_{K-1} differs from a_0.
# Data: expected frequencies of all response patterns, rounded to whole numbers. No random numbers.
K <- 3; J <- 4; N <- 1000
z <- seq(-6, 6, length.out = 61); w <- dnorm(z); w <- w / sum(w)
pattern <- as.matrix(expand.grid(rep(list(0:(K - 1)), J)))
cases <- list(
  separated   = rbind(c(0, .6, 1.4), c(0, .9, 1.8), c(0, .4, 1.2), c(0, .8, 1.6)),       # last slope well above the first
  nearly_equal = rbind(c(0, 1.2, .02), c(0, .9, 1.8), c(0, 1.4, -.02), c(0, .8, 1.6)))   # items 1 and 3: last slope close to the first
icpt <- rbind(c(0, .5, -.2), c(0, .3, .1), c(0, -.2, .2), c(0, .4, -.3))
prob <- function(a, c) { e <- outer(z, a) + rep(c, each = length(z)); e <- exp(e - apply(e, 1, max)); e / rowSums(e) }
like <- function(A, C) { L <- matrix(1, nrow(pattern), length(z)); for (j in 1:J) L <- L * t(prob(A[j, ], C[j, ]))[pattern[, j] + 1, ]; L }
basis <- list(first = rbind(0, diag(K - 1)), last = rbind(diag(K - 1), 0), sum = contr.sum(K))
fit <- function(n, B, start) {
  A <- function(v) matrix(v[1:(J * (K - 1))], J) %*% t(B); C <- function(v) matrix(v[-(1:(J * (K - 1)))], J) %*% t(B)
  f <- function(v) -sum(n * log(like(A(v), C(v)) %*% w))
  g <- function(v) { L <- like(A(v), C(v)); post <- sweep(L, 2, w, "*") * as.vector(n / (L %*% w)); ga <- gc <- matrix(0, J, K)
    for (j in 1:J) { r <- t(rowsum(post, factor(pattern[, j], 0:(K - 1)))); e <- r - rowSums(r) * prob(A(v)[j, ], C(v)[j, ])
      ga[j, ] <- colSums(z * e); gc[j, ] <- colSums(e) }
    -c(ga %*% B, gc %*% B) }
  o <- optim(start, f, g, method = "BFGS", control = list(maxit = 3000, reltol = 1e-15)); v <- o$par
  for (i in 1:5) v <- v - solve(optimHess(v, f, g), g(v))
  H <- eigen(optimHess(v, f, g), symmetric = TRUE, only.values = TRUE)$values
  a <- A(v) - A(v)[, 1]                                                            # t and -t are equivalent: item 2 gets a positive last slope
  list(loglik = -f(v), gradient = max(abs(g(v))), curvature = min(H), A = a * sign(a[2, K]), C = C(v) - C(v)[, 1])
}
lib <- commandArgs(TRUE)
if (length(lib)) { .libPaths(c(lib[1], .libPaths())); suppressPackageStartupMessages(library(mirt)); cat("mirt", as.character(packageVersion("mirt")), "\n") }
for (name in names(cases)) {
  n <- round(N * as.vector(like(cases[[name]], icpt) %*% w)); cat("\n", name, ": ", sum(n), " persons\n", sep = "")
  row <- function(label, l, g, e = NA) cat(sprintf("  %-46s log-likelihood %.9f  largest gradient %.1e  smallest curvature %s\n", label, l, g, ifelse(is.na(e), "-", sprintf("%.3f", e))))
  fits <- lapply(names(basis), function(b) fit(n, basis[[b]], as.vector(rbind(matrix(seq(.2, .8, length.out = J * (K - 1)), J), matrix(0, J, K - 1)))))
  for (i in seq_along(fits)) row(paste("base R,", names(basis)[i]), fits[[i]]$loglik, fits[[i]]$gradient, fits[[i]]$curvature)
  best <- fits[[1]]; cat("  largest difference of the slopes and intercepts between the forms:", sprintf("%.1e", max(sapply(fits[-1], function(f) max(abs(f$A - best$A), abs(f$C - best$C))))), "\n")
  set.seed(1); more <- sapply(1:10, function(i) fit(n, basis$first, rnorm(2 * J * (K - 1)))$loglik); cat("  ten random starting points, log-likelihood from", sprintf("%.9f to %.9f", min(more), max(more)), "\n")
  a1 <- best$A[, K] / (K - 1); cat("  the same maximum in the form a1 * s_k: a1 =", sprintf("%.4f", a1), "  s_1 =", sprintf("%.2f", best$A[, 2] / a1), "\n")
  if (!length(lib)) next
  x <- pattern[rep(seq_along(n), n), ]; colnames(x) <- paste0("i", 1:J); lim <- c(-6, 6)
  value <- function(m) { A <- C <- matrix(0, J, K)                                # the log-likelihood of mirt's estimates, computed here
    for (j in 1:J) { q <- coef(m, digits = 12)[[j]][1, ]; A[j, ] <- q["a1"] * q[paste0("ak", 0:(K - 1))]; C[j, ] <- q[paste0("d", 0:(K - 1))] }
    L <- like(A, C); post <- sweep(L, 2, w, "*") * as.vector(n / (L %*% w)); g <- sapply(1:J, function(j) { r <- t(rowsum(post, factor(pattern[, j], 0:(K - 1))))
      e <- r - rowSums(r) * prob(A[j, ], C[j, ]); max(abs(colSums(z * e)), abs(colSums(e))) }); list(l = sum(n * log(L %*% w)), g = max(g)) }
  for (set in list(list("default", 1e-4, 500), list("TOL 1e-9, 20000 cycles", 1e-9, 20000))) {
    m <- suppressMessages(suppressWarnings(mirt(x, 1, "nominal", TOL = set[[2]], verbose = FALSE, quadpts = 61, technical = list(NCYCLES = set[[3]], theta_lim = lim))))
    v <- value(m); row(paste("mirt's estimates,", set[[1]]), v$l, v$g)
    cat("    mirt's own log-likelihood", sprintf("%.9f", extract.mirt(m, "logLik")), " converged", extract.mirt(m, "converged"), " minus base R", sprintf("%.6f", extract.mirt(m, "logLik") - best$loglik), "\n") }
  sv <- mirt(x, 1, "nominal", pars = "values", verbose = FALSE)
  for (j in 1:J) { put <- function(p, u) sv$value[sv$item == paste0("i", j) & sv$name == p] <<- u; put("a1", 1); for (k in 1:K) { put(paste0("ak", k - 1), best$A[j, k]); put(paste0("d", k - 1), best$C[j, k]) } }
  m <- mirt(x, 1, "nominal", pars = sv, TOL = NaN, verbose = FALSE, quadpts = 61, technical = list(theta_lim = lim))
  cat("  mirt's log-likelihood at the base R estimates ", sprintf("%.9f", extract.mirt(m, "logLik")), "\n")
}
