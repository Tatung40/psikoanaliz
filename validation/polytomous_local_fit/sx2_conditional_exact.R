# Exact conditional distribution of S-X2 for a small table by complete enumeration, base R only (SX2_CONDITIONAL_TEST.md).
# Twelve persons, three items, three categories; all tables with the sufficient statistics of the observed one are counted.
# Every table is weighted by its number of arrangements of persons. Their probability under two very different parameter sets
# and latent distributions must be proportional to these numbers; with unequal slopes it must not be.
x <- rbind(c(0,1,0), c(1,0,0), c(0,1,1), c(1,1,0), c(2,0,0), c(1,1,1), c(0,2,1), c(2,1,1), c(2,1,2), c(1,2,2), c(0,0,2), c(1,0,1))
J <- 3; K <- 3; patterns <- as.matrix(expand.grid(0:2, 0:2, 0:2)); total <- rowSums(patterns); score <- rowSums(x)
levels <- sort(unique(score)); N <- table(factor(score, levels))
margins <- function(n) sapply(1:J, function(j) sapply(0:2, function(k) sum(n[patterns[, j] == k])))
observed <- apply(patterns, 1, function(p) sum(colSums(t(x) == p) == J))
compositions <- function(n, k) if (k == 1) matrix(n, 1, 1) else do.call(rbind, lapply(0:n, function(a) cbind(a, compositions(n - a, k - 1))))
expected <- outer(0:6, 0:2, function(s, k) .6 + .15 * s + .3 * k)          # any constants serve as expected frequencies
statistic <- function(n, i) sum(sapply(1:5, function(s) sapply(0:2, function(k) {
  if (s - k < 0 || s - k > 4) 0 else (sum(n[total == s & patterns[, i] == k]) - expected[s + 1, k + 1])^2 / expected[s + 1, k + 1] })))
states <- list(list(n = numeric(27), w = 1))
target <- margins(observed)
for (s in levels) {                                           # score by score; partial tables that exceed the margins are dropped
  at <- which(total == s); choice <- compositions(N[as.character(s)], length(at)); new <- list()
  for (state in states) for (r in seq_len(nrow(choice))) {
    n <- state$n; n[at] <- choice[r, ]; m <- margins(n)
    if (all(colSums(m * 0:2) <= colSums(target * 0:2)) && all(rowSums(m) <= rowSums(target)))
      new[[length(new) + 1]] <- list(n = n, w = state$w * factorial(sum(choice[r, ])) / prod(factorial(choice[r, ])))
  }
  states <- new
}
probability <- function(n, d, z, w, slope = c(1, 1, 1)) {     # cumulative intercepts d, latent distribution (z, w); slope 1: PCM
  p <- 1
  for (j in 1:J) { e <- exp(slope[j] * outer(0:2, z) + c(0, d[, j])); e <- t(t(e) / colSums(e)); p <- p * e[patterns[, j] + 1, ] }
  exp(sum(n * log(p %*% w)))
}
for (model in c("PCM", "RSM")) {
  keep <- Filter(function(q) { m <- margins(q$n)
    if (model == "PCM") all(m == target) else all(m > 0) && all(colSums(m * 0:2) == colSums(target * 0:2)) && all(rowSums(m) == rowSums(target)) }, states)
  weight <- sapply(keep, `[[`, "w"); shared <- c(.7, 0)
  d1 <- if (model == "PCM") cbind(c(.5, -1), c(-.3, .2), c(1.1, .4)) else sapply(c(.4, -.6, .1), function(c) c * 1:2 + shared)
  d2 <- if (model == "PCM") cbind(c(-2, 1), c(.8, 1.5), c(0, -2)) else sapply(c(-1, .9, 2), function(c) c * 1:2 - 2 * shared)
  ratio <- sapply(keep, function(q) probability(q$n, d1, c(-1, 0, 1.5), c(.2, .5, .3)) / probability(q$n, d2, c(-3, 2), c(.6, .4)))
  control <- sapply(keep, function(q) probability(q$n, d1, c(-1, 0, 1.5), c(.2, .5, .3), c(2, 1, 1)) / probability(q$n, d1, c(-1, 0, 1.5), c(.2, .5, .3)))
  p <- sapply(1:J, function(i) { v <- sapply(keep, function(q) statistic(q$n, i)); sum(weight[v >= statistic(observed, i) - 1e-9]) / sum(weight) })
  cat(sprintf("%s: %d frequency tables, %.0f response tables; exact p of the items %s; largest relative variation of the probability ratio %.1e (control with one slope of 2: %.1f)\n",
              model, length(keep), sum(weight), paste(sprintf("%.6f", p), collapse = " "), diff(range(ratio)) / mean(ratio), diff(range(control)) / mean(control)))
}
