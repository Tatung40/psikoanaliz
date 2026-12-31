# LD-X2, LD-G2 and signed V of the binary models at given a, b, c, d: base R and R mirt.
# Usage: Rscript binary.R LIBRARY CASES.json OUTPUT.json
args <- commandArgs(TRUE); .libPaths(c(args[1], .libPaths())); suppressPackageStartupMessages({library(mirt); library(jsonlite)})
out <- lapply(fromJSON(args[2], simplifyVector = TRUE), function(f) {
  x <- f$data; J <- ncol(x); colnames(x) <- paste0("I", 1:J); z <- seq(-6, 6, length.out = 61); w <- dnorm(z); w <- w / sum(w)
  P <- sapply(1:J, function(j) f$c[j] + (f$d[j] - f$c[j]) * plogis(f$a[j] * (z - f$b[j]))); base <- NULL
  for (i in 1:(J - 1)) for (j in (i + 1):J) {
    s <- !is.na(x[, i]) & !is.na(x[, j]); O <- table(factor(x[s, i], 0:1), factor(x[s, j], 0:1))
    p11 <- sum(w * P[, i] * P[, j]); p1 <- sum(w * P[, i]); p2 <- sum(w * P[, j])
    E <- sum(s) * matrix(c(1 - p1 - p2 + p11, p1 - p11, p2 - p11, p11), 2); X <- sum((O - E)^2 / E)
    base <- rbind(base, c(X, 2 * sum(O * log(O / E)), pchisq(X, 1, lower.tail = FALSE)))
  }
  sv <- mirt(x, 1, "4PL", pars = "values", verbose = FALSE)
  for (j in 1:J) for (n in c("a1", "d", "g", "u")) sv$value[sv$item == colnames(x)[j] & sv$name == n] <-
    c(a1 = f$a[j], d = -f$a[j] * f$b[j], g = f$c[j], u = f$d[j])[[n]]
  m <- mirt(x, 1, "4PL", pars = sv, TOL = NaN, verbose = FALSE, quadpts = 61, technical = list(theta_lim = c(-6, 6)))
  r <- function(t) suppressMessages(residuals(m, type = t, verbose = FALSE, df.p = TRUE, theta_lim = c(-6, 6), quadpts = 61))
  ld <- r("LD"); up <- upper.tri(ld$LD); order <- function(M) t(M)[lower.tri(M)]; L <- unclass(ld$LD); G <- unclass(r("LDG2")$LDG2)
  list(base = base, X2 = order(t(L)), V = order(L), G2 = order(t(G)))
})
write(toJSON(list(mirt = as.character(packageVersion("mirt")), cases = out), digits = I(17), matrix = "rowmajor", auto_unbox = TRUE), args[3])
