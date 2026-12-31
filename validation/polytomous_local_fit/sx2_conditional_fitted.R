# Exact conditional test of S-X2 with fitted expected frequencies and pooled cells, base R only (SX2_CONDITIONAL_TEST.md, section 12).
# Own marginal maximum likelihood (from the response patterns, several starts), own expected frequencies (sums over all patterns),
# own pooling and a complete enumeration of the tables with the same sufficient statistics. Nothing is read from the application.
# Last step: the counterexample of two unconnected tables, exact as well.
J <- 3; K <- 3; X <- as.matrix(expand.grid(0:2, 0:2, 0:2)); S <- rowSums(X); z <- seq(-8, 8, length.out = 321); w <- dnorm(z); w <- w / sum(w)
index <- function(x) as.vector(x %*% c(1, 3, 9)) + 1
intercepts <- function(v, model) if (model == "PCM") rbind(0, matrix(v[-1], 2)) else outer(0:2, v[2:4]) + c(0, v[5], 0)
patterns <- function(v, model) { d <- intercepts(v, model); p <- matrix(1, 27, length(z))
  for (j in 1:J) { e <- exp(outer(0:2, exp(v[1]) * z) + d[, j]); p <- p * sweep(e, 2, colSums(e), "/")[X[, j] + 1, ] }
  as.vector(p %*% w) }
estimate <- function(n, model) { f <- function(v) -sum(n * log(patterns(v, model))); size <- if (model == "PCM") 7 else 5
  runs <- lapply(1:4, function(r) { set.seed(r); v <- c(0, rnorm(size - 1, 0, .7))
    for (h in 1:4) v <- optim(v, f, method = "BFGS", control = list(maxit = 2000, reltol = 1e-15, ndeps = rep(1e-4, size)))$par; v })
  value <- sapply(runs, f); list(v = runs[[which.min(value)]], spread = max(abs(sapply(runs, function(v) v - runs[[which.min(value)]])))) }
expected <- function(v, model, N, i) { P <- patterns(v, model)
  t(sapply(0:6, function(s) N[s + 1] * sapply(0:2, function(k) sum(P[S == s & X[, i] == k])) / sum(P[S == s]))) }
pool <- function(E, N) {                                       # rules of R mirt 1.48/1.49 for three categories; returns score x category cell numbers
  row <- function(s, e, n) list(e = e, n = n, cell = lapply(0:2, function(k) cbind(s, k)))
  add <- function(a, b) list(e = a$e + b$e, n = a$n + b$n, cell = Map(rbind, a$cell, b$cell))
  R <- list(Reduce(add, lapply(1:2, function(s) row(s, E[s + 1, ], N[s + 1]))), row(3, E[4, ], N[4]), Reduce(add, lapply(4:5, function(s) row(s, E[s + 1, ], N[s + 1]))))
  R <- Filter(function(r) r$n > 0, R); mark <- sapply(R, function(r) any(r$e < 1)); gone <- NULL
  for (q in seq_len(length(R) - 1)) if (R[[q]]$n == 1) { R[[q + 1]] <- add(R[[q + 1]], R[[q]]); gone <- c(gone, q) }
  if (length(gone)) R <- R[-gone]
  m <- length(R); if (m > 1 && R[[m]]$n == 1) { R[[m - 1]] <- add(R[[m - 1]], R[[m]]); R <- R[-m] }
  into <- function(r, to, from) { r$e[to] <- r$e[to] + r$e[from]; r$cell[[to]] <- rbind(r$cell[[to]], r$cell[[from]]); r$e[from] <- NA; r$cell[from] <- list(NULL); r }
  left <- function(r) { o <- order(is.na(r$e)); r$e <- r$e[o]; r$cell <- r$cell[o]; r }
  for (q in seq_along(R)) if (mark[q]) { at <- max(which(R[[q]]$e == min(R[[q]]$e))); near <- intersect(c(at - 1, at + 1), 1:3)
    R[[q]] <- left(into(R[[q]], near[which.min(R[[q]]$e[near])], at)) }
  e <- t(sapply(R, `[[`, "e")); e[is.na(e)] <- 0; width <- 3
  if (sum(e[, 3]) < ceiling(length(R) * .1)) { R <- lapply(R, function(r) { r$e[is.na(r$e)] <- 0; into(r, 2, 3) }); width <- 2 }
  for (r in rev(2:width)) if (mean(sapply(R, function(q) isTRUE(q$e[r] > 0))) < .05) stop("not needed here")
  low <- function(r) any(r$e > 0 & r$e < 1, na.rm = TRUE)
  plus <- function(a, b) { a$e[is.na(a$e)] <- 0; b$e[is.na(b$e)] <- 0; add(a, b) }
  while (length(R) > 1 && any(sapply(R, low))) { at <- which(sapply(R, low))[1]; near <- intersect(c(at - 1, at + 1), seq_along(R))
    to <- near[which.min(sapply(R[near], `[[`, "n"))]; R[[to]] <- plus(R[[to]], R[[at]]); R <- R[-at] }
  if (length(R) < 2) return(NULL)
  map <- matrix(NA, 7, 3); value <- NULL; groups <- length(R)
  for (r in R) for (k in which(r$e > 0)) { value <- c(value, r$e[k]); map[r$cell[[k]] + 1] <- length(value) }
  list(map = map, E = value, free = max(length(value) - groups - 2, 1)) }
number <- function(M) matrix(unlist(lapply(1:J, function(j) lapply(0:2, function(k) as.vector(M %*% (X[, j] == k))))), nrow(M))
compositions <- function(n, k) if (k == 1) matrix(n, 1, 1) else do.call(rbind, lapply(0:n, function(a) cbind(a, compositions(n - a, k - 1))))
tables <- function(n, model) {                                 # all frequency tables with the statistics of n and their numbers of arrangements
  goal <- number(t(n)); code <- rep(0:2, J); M <- matrix(0, 1, 27); logw <- 0; N <- tapply(n, factor(S, 0:6), sum)
  reduce <- function(q) list(total = sapply(1:J, function(j) q[, 3 * j - 1] + 2 * q[, 3 * j]), pooled = sapply(1:3, function(k) q[, k] + q[, k + 3] + q[, k + 6]))
  aim <- reduce(goal)
  for (s in 0:6) { at <- which(S == s); C <- compositions(N[s + 1], length(at)); a <- rep(seq_len(nrow(M)), each = nrow(C)); b <- rep(seq_len(nrow(C)), nrow(M))
    M <- M[a, , drop = FALSE]; M[, at] <- C[b, ]; logw <- logw[a] + lgamma(N[s + 1] + 1) - rowSums(lgamma(C + 1))[b]; q <- number(M)
    keep <- if (model == "PCM") rowSums(q > rep(goal, each = nrow(q))) == 0 else { r <- reduce(q); r$total <- matrix(r$total, nrow(q)); r$pooled <- matrix(r$pooled, nrow(q))
      rowSums(r$total > rep(aim$total, each = nrow(q))) + rowSums(r$pooled > rep(aim$pooled, each = nrow(q))) == 0 }
    M <- M[keep, , drop = FALSE]; logw <- logw[keep] }
  if (model == "RSM") { keep <- rowSums(number(M) == 0) == 0; M <- M[keep, , drop = FALSE]; logw <- logw[keep] }
  list(M = M, w = exp(logw)) }
exact <- function(n, model, name) {
  N <- tapply(n, factor(S, 0:6), sum); fit <- estimate(n, model); cells <- lapply(1:J, function(i) pool(expected(fit$v, model, N, i), N)); all <- tables(n, model)
  value <- function(M, i) { g <- cells[[i]]; at <- g$map[cbind(S + 1, X[, i] + 1)]; O <- sapply(seq_along(g$E), function(c) M %*% (!is.na(at) & at == c)); rowSums(sweep(sweep(matrix(O, nrow(M)), 2, g$E), 2, sqrt(g$E), "/")^2) }
  V <- sapply(1:J, value, M = all$M); own <- sapply(1:J, value, M = t(n)); share <- function(v, o) sum(all$w[v >= o - 1e-7 * (1 + abs(o))]) / sum(all$w)
  scale <- function(v) { v <- matrix(v, ncol = J); use <- apply(V, 2, function(c) diff(range(c)) > 1e-7); f <- sapply(cells, `[[`, "free")
    apply(sapply(which(use), function(i) (matrix(v[, i]^(1 / 3) / f[i]^(1 / 3) - 1 + 2 / (9 * f[i])) / sqrt(2 / (9 * f[i])))), 1, max) }
  common <- if (nrow(V) > 1) share(scale(V), max(scale(rbind(own, own)))) else 1
  other <- if (nrow(all$M) > 3) { set.seed(3); sapply(sample(nrow(all$M), 3), function(r) { v <- estimate(all$M[r, ], model)$v; max(abs(sapply(1:J, function(i) expected(v, model, N, i) - expected(fit$v, model, N, i)))) }) } else 0
  cat(sprintf("%s %s: %d frequency tables, %.0f response tables; cells %s; S-X2 %s; exact p %s; common %s; starts agree within %.0e, expected frequencies of three other tables within %.0e\n", name, model,
              nrow(all$M), sum(all$w), paste(sapply(cells, function(g) length(g$E)), collapse = " "), paste(sprintf("%.5f", own), collapse = " "),
              paste(sprintf("%.6f", sapply(1:J, function(i) share(V[, i], own[i]))), collapse = " "), sprintf("%.6f", common), fit$spread, max(other)))
}
one <- rbind(c(0,0,0), c(0,1,0), c(0,1,2), c(1,0,0), c(1,0,0), c(1,0,1), c(1,1,2), c(1,2,1), c(1,2,2), c(1,2,2), c(2,0,1), c(2,1,0), c(2,2,2))
two <- rbind(c(0,0,0), c(0,0,0), c(0,1,0), c(0,2,0), c(1,1,0), c(1,1,1), c(1,1,1), c(2,0,1), c(2,0,2), c(2,1,1), c(2,1,2), c(2,1,2), c(2,2,1))
for (model in c("PCM", "RSM")) { exact(tabulate(index(one), 27), model, "first"); exact(tabulate(index(two), 27), model, "second") }
A <- rbind(c(0,0,0), c(0,0,1), c(0,1,2), c(1,2,2), c(2,0,2)); B <- rbind(c(0,0,0), c(0,0,1), c(1,0,2), c(2,1,2), c(0,2,2))
for (times in c(2, 4)) { a <- tables(tabulate(index(A), 27) * times, "PCM"); key <- apply(a$M, 1, paste, collapse = " ")
  hit <- match(c(paste(tabulate(index(A), 27) * times, collapse = " "), paste(tabulate(index(B), 27) * times, collapse = " ")), key)
  cat(sprintf("counterexample, rows repeated %d times: %d frequency tables with the statistics of A, B among them: %s; share of A %.2e, of B %.2e\n", times, nrow(a$M), !is.na(hit[2]), a$w[hit[1]] / sum(a$w), a$w[hit[2]] / sum(a$w))) }
