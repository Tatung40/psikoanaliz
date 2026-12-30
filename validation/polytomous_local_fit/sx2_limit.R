# Independent check in base R of the null distribution of S-X2 for the PCM and the RSM (SX2_NULL_DISTRIBUTION.md).
# No code of the application is used: own marginal maximum likelihood, enumeration of all response patterns, numerical
# derivatives, Imhof (1961) integral. Only responses, pooled cells and the results to compare are read.
# Usage: Rscript sx2_limit.R FOLDER compare        (after sx2_limit_cases.py FOLDER)
#        Rscript sx2_limit.R FOLDER simulate SEED SAMPLES
arg <- commandArgs(TRUE); folder <- arg[1]
z <- seq(-9, 9, length.out = 181); w <- dnorm(z); w <- w / sum(w)

setup <- function(model, K) {
  J <- length(K); X <- as.matrix(expand.grid(lapply(K, function(k) 0:(k - 1)))); S <- rowSums(X)
  steps <- function(v) {                                       # cumulative intercepts, item by item
    v <- v[-1]
    if (model == "PCM") split(v, rep(seq_len(J), K - 1))
    else { shared <- v[-seq_len(J)]; lapply(seq_len(J), function(j) (1:(K[1] - 1)) * v[j] + c(shared, -sum(shared))) }
  }                                                            # RSM: locations and K - 2 shared values, not the form of the application
  pattern <- function(v) {
    th <- exp(v[1]) * z; d <- steps(v); L <- matrix(1, nrow(X), length(z))
    for (j in seq_len(J)) {
      e <- exp(outer(0:(K[j] - 1), th) + c(0, d[[j]])); p <- t(t(e) / colSums(e)); L <- L * p[X[, j] + 1, ]
    }
    as.vector(L %*% w)
  }
  list(X = X, S = S, K = K, J = J, model = model, pattern = pattern, size = if (model == "PCM") 1 + sum(K - 1) else 1 + J + K[1] - 2)
}
index <- function(x, K) as.vector(x %*% c(1, cumprod(K)[-length(K)])) + 1
estimate <- function(m, n) {
  f <- function(v) -sum(n[n > 0] * log(m$pattern(v)[n > 0])) / sum(n)
  o <- nlminb(rep(0, m$size), f, control = list(rel.tol = 1e-14, x.tol = 1e-12, eval.max = 5000, iter.max = 5000))
  v <- o$par
  for (r in 1:2) { D <- slopes(m, v); P <- m$pattern(v); g <- crossprod(D, n / P); H <- crossprod(D * sqrt(sum(n) / P)); v <- as.vector(v + solve(H, g)) }
  if (max(abs(crossprod(slopes(m, v), n / m$pattern(v)))) / sum(n) > 1e-7) stop("no maximum")
  v
}
slopes <- function(m, v, h = 1e-3) sapply(seq_along(v), function(a) {
  e <- replace(numeric(length(v)), a, h); q <- function(t) m$pattern(v + t * e)
  (8 * (q(1) - q(-1)) - (q(2) - q(-2))) / (12 * h) })
imhof <- function(x, a) {                                      # P(sum a chi-square(1) > x)
  f <- function(u) sapply(u, function(t) sin(.5 * sum(atan(a * t)) - .5 * x * t) / (t * prod((1 + a^2 * t^2)^.25)))
  g <- function(s) f(s / (1 - s)) / (1 - s)^2
  .5 + integrate(g, 0, 1, rel.tol = 1e-11, abs.tol = 1e-11, subdivisions = 5000)$value / pi
}
limit <- function(m, v, n, item, cells) {                      # cells: list of matrices (score, category)
  P <- m$pattern(v); D <- slopes(m, v); s <- factor(m$S); N <- as.vector(tapply(n, s, sum)); total <- sum(n)
  Ps <- as.vector(tapply(P, s, sum)); Ds <- rowsum(D, m$S); at <- as.integer(s)
  U <- D / P - (Ds / Ps)[at, ]                                 # score of a pattern given its total
  info <- crossprod(U * sqrt(N[at] * P / Ps[at])) + total * crossprod(Ds / sqrt(Ps))
  k <- m$X[, item]
  M <- matrix(0, length(cells), length(P))
  for (c in seq_along(cells)) for (r in seq_len(nrow(cells[[c]]))) M[c, m$S == cells[[c]][r, 1] & k == cells[[c]][r, 2]] <- 1
  q <- N[at] * P / Ps[at]                                      # expected frequency of a pattern given the totals
  E <- as.vector(M %*% q); O <- as.vector(M %*% n)
  B <- t(rowsum(t(M) * (P / Ps[at]), m$S))                     # share of the cell within every total score
  V <- diag(E, length(E)) - B %*% (N * t(B)); L <- M %*% (q * U)
  C <- (V - L %*% solve(info, t(L))) / sqrt(outer(E, E)); a <- eigen((C + t(C)) / 2, TRUE, TRUE)$values
  list(stat = sum((O - E)^2 / E), weights = sort(a[a > 1e-9]), E = E)
}

if (arg[2] == "compare") {
  for (name in c("rsm", "pcm", "mixed")) {
    x <- as.matrix(read.csv(file.path(folder, paste0(name, "_x.csv")), header = FALSE)); K <- apply(x, 2, max) + 1
    m <- setup(if (name == "rsm") "RSM" else "PCM", K); n <- tabulate(index(x, K), nrow(m$X)); v <- estimate(m, n)
    cells <- read.csv(file.path(folder, paste0(name, "_cells.csv"))); app <- read.csv(file.path(folder, paste0(name, "_result.csv")))
    worst <- c(loglik = abs(sum(n[n > 0] * log(m$pattern(v)[n > 0])) - app$value[1]), stat = 0, weight = 0, p = 0); show <- NULL
    for (i in seq_len(m$J)) {
      one <- cells[cells$item == i, ]; r <- limit(m, v, n, i, lapply(split(one[, 3:4], one$cell), as.matrix))
      mine <- function(q) app$value[app$item == i & app$quantity == q]
      if (length(mine("weight")) != length(r$weights)) stop("different rank")
      p <- imhof(r$stat, r$weights); show <- c(show, sprintf("%.4f/%d/%.4f/%.4f", r$stat, length(r$weights), sum(r$weights), p))
      worst <- pmax(worst, c(0, abs(r$stat - mine("stat")), max(abs(r$weights - sort(mine("weight")))), abs(p - mine("p"))))
    }
    cat(name, "| S-X2/weights/mean/p in R:", show, "\n  largest difference from the application:", paste(names(worst), sprintf("%.1e", worst)), "\n")
  }
} else {
  set.seed(as.integer(arg[3])); K <- rep(3, 4); m <- setup("RSM", K); truth <- c(0, 1, -.4, .5, -.9, .4); P <- m$pattern(truth); hit <- hit3 <- low <- NULL
  for (r in seq_len(as.integer(arg[4]))) {
    n <- as.vector(rmultinom(1, 5000, P)); v <- estimate(m, n)
    one <- lapply(1:4, function(i) { g <- unique(cbind(m$S, m$X[, i])); g <- g[g[, 1] > 0 & g[, 1] < 8, ]
      a <- limit(m, v, n, i, lapply(seq_len(nrow(g)), function(c) g[c, , drop = FALSE])); f <- nrow(g) - 7
      c(imhof(a$stat, a$weights) < .05, pchisq(a$stat, f - 1:4, lower.tail = FALSE) < .05, min(a$E), f - sum(a$weights)) })
    hit <- rbind(hit, rowMeans(do.call(cbind, one)))
  }
  se <- apply(hit, 2, sd) / sqrt(nrow(hit)); mean <- colMeans(hit)
  cat(sprintf("RSM, 4 items, 3 categories, N = 5000, %d samples, seed %s, no pooling, mean of the smallest expected frequencies %.1f, used %.2f\n", nrow(hit), arg[3], mean[6], mean[7]))
  cat(sprintf("%-18s %.4f (95%% interval %.4f to %.4f)\n", c("limit", "m = 1", "m = 2 (K - 1)", "m = 3 (K)", "m = 4 (K + 1)"), mean[1:5], mean[1:5] - 1.96 * se[1:5], mean[1:5] + 1.96 * se[1:5]), sep = "")
}
