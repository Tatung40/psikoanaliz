# Independent check in base R of the conditional S-X2 test for the PCM and the RSM (SX2_CONDITIONAL_TEST.md).
# Own maximum likelihood and expected frequencies (functions of sx2_limit.R) and an own chain with other moves than the application:
# one random pair of items per move. Persons with equal sums of the pair exchange their two responses; for the RSM also persons
# with equal |difference| exchange its sign.
# Usage: Rscript sx2_conditional.R FOLDER compare TABLES      (after sx2_limit_cases.py FOLDER)
#        Rscript sx2_conditional.R - simulate SEED SAMPLES
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
code <- parse(file.path(here, "sx2_limit.R")); for (e in code[-length(code)]) eval(e)          # definitions only, not the last block
among <- function(key) { at <- order(key); list(at, order(key, runif(length(key)))) }          # persons by key, and shuffled within it
full <- function(v, K) all(tabulate(v + 1, K) > 0)
move <- function(x, model, K) {
  q <- sample(ncol(x), 2); a <- x[, q[1]]; b <- x[, q[2]]
  if (model == "PCM" || runif(1) < .5) { g <- among(a + b); x[g[[1]], q] <- x[g[[2]], q] }
  else {
    d <- a - b; g <- among(abs(d)); s <- logical(length(a)); s[g[[1]]] <- (d[g[[1]]] > 0) != (d[g[[2]]] > 0)
    u <- ifelse(s, b, a); v <- ifelse(s, a, b); if (full(u, K[1]) && full(v, K[1])) x[, q] <- cbind(u, v)
  }
  x
}
chain <- function(x, model, K, map, E, tables, steps) {        # map: list of (score + 1) x category matrices with cell numbers or NA
  s <- rowSums(x)
  value <- function(x) sapply(seq_along(map), function(i) { o <- tabulate(map[[i]][cbind(s + 1, x[, i] + 1)], length(E[[i]])); sum((o - E[[i]])^2 / E[[i]]) })
  out <- matrix(0, tables, ncol(x)); place <- sample(tables, 1); out[place, ] <- value(x)
  for (path in list(seq_len(tables - place) + place, rev(seq_len(place - 1)))) { y <- x
    for (r in path) { for (h in seq_len(steps)) y <- move(y, model, K); out[r, ] <- value(y) } }
  list(p = colMeans(t(t(out) >= out[place, ] - 1e-9 * (1 + out[place, ]))), hit = t(t(out) >= out[place, ] - 1e-9 * (1 + out[place, ])))
}

if (arg[2] == "compare") {
  for (name in c("rsm", "pcm", "mixed")) {
    set.seed(7); x <- unname(as.matrix(read.csv(file.path(folder, paste0(name, "_x.csv")), header = FALSE))); K <- apply(x, 2, max) + 1
    model <- if (name == "rsm") "RSM" else "PCM"; m <- setup(model, K); n <- tabulate(index(x, K), nrow(m$X)); v <- estimate(m, n)
    cells <- read.csv(file.path(folder, paste0(name, "_cells.csv"))); app <- read.csv(file.path(folder, paste0(name, "_result.csv")))
    E <- map <- list()
    for (i in seq_len(m$J)) {
      one <- cells[cells$item == i, ]; E[[i]] <- limit(m, v, n, i, lapply(split(one[, 3:4], one$cell), as.matrix))$E
      map[[i]] <- matrix(NA, sum(K - 1) + 1, K[i]); map[[i]][cbind(one$score + 1, one$category + 1)] <- one$cell
    }
    r <- chain(x, model, K, map, E, as.integer(arg[3]), 2 * m$J)
    se <- apply(r$hit, 2, function(h) { b <- colMeans(matrix(h[seq_len(length(h) %/% 50 * 50)], ncol = 50)); sd(b) / sqrt(50) })
    mine <- function(q) app$value[app$quantity == q]
    cat(name, "| R:", sprintf("%.4f", r$p), "| application:", sprintf("%.4f", mine("p_conditional")), "| difference / standard error:",
        sprintf("%.1f", (r$p - mine("p_conditional")) / sqrt(se^2 + mine("se_conditional")^2)), "| weighted limit:", sprintf("%.4f", mine("p")), "\n")
  }
} else {                                                       # sparse on purpose: no pooling at all, every possible cell counts
  set.seed(as.integer(arg[3])); K <- rep(3, 4); m <- setup("RSM", K); P <- m$pattern(c(0, 1, -.4, .5, -.9, .4)); hit <- NULL; small <- NULL; refused <- 0
  map <- lapply(1:4, function(i) { g <- unique(cbind(m$S, m$X[, i])); g <- g[g[, 1] > 0 & g[, 1] < 8, ]; a <- matrix(NA, 9, 3); a[g + 1] <- seq_len(nrow(g)); a })
  for (r in seq_len(as.integer(arg[4]))) {
    n <- as.vector(rmultinom(1, 150, P)); x <- unname(m$X[rep(seq_along(n), n), ])
    v <- if (all(apply(x, 2, full, 3))) tryCatch(estimate(m, n), error = function(e) NULL); if (is.null(v)) { refused <- refused + 1; next }
    E <- lapply(1:4, function(i) limit(m, v, n, i, lapply(seq_len(max(map[[i]], na.rm = TRUE)), function(c) which(map[[i]] == c, arr.ind = TRUE) - 1))$E)
    E <- lapply(E, pmax, 1e-12); small <- c(small, mean(unlist(E) < 1))
    hit <- rbind(hit, colMeans(outer(chain(x, "RSM", K, map, E, 40, 4)$p, c(.05, .10) + 1e-9, "<=")))
  }
  cat(sprintf("RSM, 4 items, 3 categories, N = 150, seed %s, %d samples, %d refused, cells without pooling (%.0f %% with E < 1): rejected at .05 %.4f (se %.4f), at .10 %.4f (se %.4f)\n",
              arg[3], nrow(hit), refused, 100 * mean(small), mean(hit[, 1]), sd(hit[, 1]) / sqrt(nrow(hit)), mean(hit[, 2]), sd(hit[, 2]) / sqrt(nrow(hit))))
}
