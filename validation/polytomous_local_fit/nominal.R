# Nominal response model: marginal maximum likelihood in base R from a neutral start, then LD-X2 and LD-G2 at that solution.
# R mirt writes the category slopes as a1 * ak with ak = 0 for the first and K - 1 for the last category. That form has no finite
# solution when the first and last slopes are nearly equal, and its EM does not converge in some of the cases. The softmax form
# used here has no such restriction. Usage: Rscript nominal.R CASES OUTPUT.json   (needs jsonlite only)
args <- commandArgs(TRUE); suppressPackageStartupMessages(library(jsonlite))
one <- function(file) {
  f <- fromJSON(file, simplifyVector = FALSE); K <- unlist(f$K); J <- length(K)
  x <- t(sapply(f$data, function(r) sapply(r, function(v) if (is.null(v) || identical(v, "NA")) NA else as.numeric(v))))
  z <- seq(-6, 6, length.out = f$nodes); w <- dnorm(z); w <- w / sum(w)
  ind <- lapply(1:J, function(j) sapply(1:K[j], function(k) as.numeric(!is.na(x[, j]) & x[, j] == k - 1)))
  F <- sum(K - 1); at <- split(1:F, rep(1:J, K - 1))
  prob <- function(v) lapply(1:J, function(j) { e <- cbind(0, outer(z, v[at[[j]]]) + rep(v[F + at[[j]]], each = length(z)))
    e <- exp(e - apply(e, 1, max)); e / rowSums(e) })
  value <- function(v) { L <- 0; for (j in 1:J) L <- L + ind[[j]] %*% t(log(prob(v)[[j]])); L <- sweep(L, 2, log(w), "+")
    m <- apply(L, 1, max); list(l = sum(m + log(rowSums(exp(L - m)))), post = exp(L - m) / rowSums(exp(L - m))) }
  slope <- function(v) { W <- value(v)$post; P <- prob(v); g <- numeric(2 * F)
    for (j in 1:J) { r <- crossprod(W, ind[[j]]); e <- (r - rowSums(r) * P[[j]])[, -1, drop = FALSE]
      g[at[[j]]] <- colSums(z * e); g[F + at[[j]]] <- colSums(e) }
    g }
  start <- c(unlist(lapply(K, function(k) seq_len(k - 1) / (k - 1))),
             unlist(lapply(ind, function(m) log(colSums(m)[-1] / colSums(m)[1]))))
  o <- list(par = start)
  for (n in 1:6) o <- optim(o$par, function(v) -value(v)$l, function(v) -slope(v), method = "BFGS", control = list(maxit = 2000, reltol = 1e-15))
  for (n in 1:3) { H <- optimHess(o$par, function(v) -value(v)$l, function(v) -slope(v)); o$par <- o$par + solve(H, slope(o$par)) }
  P <- prob(o$par); ld <- NULL
  for (i in 1:(J - 1)) for (j in (i + 1):J) { O <- crossprod(ind[[i]], ind[[j]]); E <- sum(O) * crossprod(P[[i]], w * P[[j]])
    ld <- rbind(ld, c(sum((O - E)^2 / E), 2 * sum(ifelse(O > 0, O * log(O / E), 0)))) }
  list(loglik = value(o$par)$l, gradient = max(abs(slope(o$par))), ld = ld)
}
files <- list.files(args[1], "^NRM_.*json$", full.names = TRUE)
write(toJSON(setNames(lapply(files, one), sub(".json", "", basename(files))), digits = I(17), auto_unbox = TRUE, matrix = "rowmajor"), args[2])
