# Transition probabilities of the moves of the conditional S-X2 test from closed formulas (SX2_CONDITIONAL_TEST.md, section 15),
# compared with the exact ones of the code of the application. Base R, no code of the application.
# Usage: Rscript sx2_conditional_kernel.R KERNEL.csv      (written by sx2_conditional_kernel.py)
# exchange, link: uniform on all tables that the choice of items (and hexagon) can lead to. turn: the same before tables in which
# an item lacks a category are refused. redraw: product over the blocks of 1 / number of patterns with the same sum.
sets <- list(three = list("PCM", c(3, 3, 3), c("002", "111", "220")), four = list("PCM", c(3, 4, 3), c("001", "112", "230")),
             mixed = list("PCM", c(2, 3, 4), c("010", "103", "021")), square = list("RSM", c(3, 3, 3), c("012", "120", "201")),
             edge = list("RSM", c(3, 3, 3), c("001", "001", "120", "212")), window = list("PCM", c(3, 3), c("21", "02", "10", "21", "02", "10"), 2))
FULL <- 1 / 64
key <- function(...) paste(..., collapse = " ")
perms <- function(v) if (length(v) < 2) list(v) else do.call(c, lapply(seq_along(v), function(i) lapply(perms(v[-i]), function(p) c(v[i], p))))
subsets <- function(n) lapply(seq_len(2^n) - 1, function(b) which(bitwAnd(b, 2^(seq_len(n) - 1)) > 0))
patterns <- function(K) as.matrix(expand.grid(lapply(K, function(k) 0:(k - 1))))

all_tables <- function(model, K, start) {
  rows <- patterns(K)
  choice <- lapply(rowSums(start), function(s) which(rowSums(rows) == s))
  out <- apply(as.matrix(expand.grid(choice)), 1, function(i) rows[i, , drop = FALSE], simplify = FALSE)
  count <- function(t) sapply(seq_along(K), function(j) tabulate(t[, j] + 1, max(K)))
  a <- count(start)
  Filter(function(t) { b <- count(t)
    if (model == "PCM") all(a == b) else all(colSums(t) == colSums(start)) && all(rowSums(a) == rowSums(b)) && all(b > 0) }, out)
}
uniform <- function(class) outer(class, class, "==") / as.vector(table(class)[class])

exchange <- function(X, K) {
  part <- function(t, S) if (length(S) < 2) key("same", t[, S]) else {          # same sums of the persons, same patterns inside every sum
    s <- rowSums(t[, S, drop = FALSE]); key(s, "/", sort(paste(s, apply(t[, S, drop = FALSE], 1, key)))) }
  P <- 0; all <- subsets(length(K))
  for (S in all) P <- P + uniform(sapply(X, function(t) paste(part(t, S), "&", part(t, setdiff(seq_along(K), S))))) / length(all)
  P
}
turn <- function(X, K) {
  P <- 0; pairs <- combn(length(K), 2)
  stopifnot(length(K) == 3)                                                      # one pair of items per move
  for (q in seq_len(ncol(pairs))) {
    i <- pairs[1, q]; j <- pairs[2, q]
    class <- sapply(X, function(t) { d <- t[, i] - t[, j]; key(pmin(t[, i], t[, j]), abs(d), t[, -c(i, j)], "/", tapply(d > 0, factor(abs(d), 0:9), sum)) })
    size <- sapply(X, function(t) { d <- t[, i] - t[, j]; prod(sapply(1:9, function(c) choose(sum(abs(d) == c), sum(d == c)))) })
    A <- outer(class, class, "==") / size
    diag(A) <- 0; diag(A) <- 1 - rowSums(A)                                      # refused tables: the move stays
    P <- P + A / ncol(pairs)
  }
  P
}
hexagons <- function(one, two) {                                                 # all changes +1 in three, -1 in three cells that keep both margins and a + b
  out <- list()
  for (a in combn(0:(one - 1), 3, simplify = FALSE)) for (b in combn(0:(two - 1), 3, simplify = FALSE)) {
    p <- perms(1:3)
    for (g in 1:5) for (l in (g + 1):6) if (all(p[[g]] != p[[l]]) && all(sort(a + b[p[[g]]]) == sort(a + b[p[[l]]]))) {
      M <- matrix(0, one, two); M[cbind(a + 1, b[p[[g]]] + 1)] <- 1; M[cbind(a + 1, b[p[[l]]] + 1)] <- -1; out <- c(out, list(M)) }
  }
  out
}
link <- function(X, K, window) {
  n <- length(X); P <- matrix(0, n, n); pairs <- combn(length(K), 2)
  for (q in seq_len(ncol(pairs))) {
    i <- pairs[1, q]; j <- pairs[2, q]; H <- if (min(K[c(i, j)]) > 2) hexagons(K[i], K[j]) else list()
    if (!length(H)) { P <- P + diag(n) / ncol(pairs); next }
    count <- lapply(X, function(t) table(factor(t[, i], 0:(K[i] - 1)), factor(t[, j], 0:(K[j] - 1))))
    rest <- sapply(X, function(t) key(t[, i] + t[, j], "/", t[, -c(i, j)]))
    for (h in H) {
      low <- sapply(count, function(C) min(C[h == -1])); A <- matrix(0, n, n)     # place on the line: steps from its end
      long <- low + sapply(count, function(C) min(C[h == 1])) + 1
      line <- sapply(seq_len(n), function(x) key(rest[x], "/", count[[x]] + low[x] * h))
      for (x in seq_len(n)) if (long[x] == 1) A[x, x] <- 1 else {
        on <- line == line[x]; L <- if (long[x] > window) window else NA
        begin <- if (is.na(L)) -Inf else low[x] - seq_len(L) + 1
        for (b in begin) { inside <- on & (is.na(L) | (low >= b & low < b + L)); A[x, inside] <- A[x, inside] + 1 / sum(inside) / length(begin) }
      }
      P <- P + A / length(H) / ncol(pairs)
    }
  }
  P
}
redraw <- function(X, K, model) {
  n <- length(X); N <- nrow(X[[1]]); J <- length(K); P <- matrix(0, n, n); orders <- perms(seq_len(N)); sets <- Filter(length, subsets(J))
  share <- function(v, most) if (v < most) 2^-(v - 1) else 2^-(most - 2)          # 1 + number of tosses up to the first tail
  statistic <- function(t) if (model == "PCM") key(apply(t, 2, sort)) else key(colSums(t), "/", sort(t))
  for (S in sets) for (m in 2:N) {
    weight <- (if (length(S) == J && m == N) FULL else 0) + (if (length(S) > 1) (1 - FULL) * share(length(S), J) * share(m, N) else 0) / choose(J, length(S))
    if (weight == 0) next
    G <- patterns(K[S]); sums <- rowSums(G); W <- function(s) sum(sums == s)
    stay <- new.env()                                                            # per block: 1 - probability of another accepted block
    same <- function(b) { k <- paste(length(S), key(S), key(t(b)))
      if (is.null(stay[[k]])) { choice <- lapply(rowSums(b), function(s) which(sums == s)); all <- as.matrix(expand.grid(choice)); s <- statistic(b)
        hits <- sum(apply(all, 1, function(r) statistic(G[r, , drop = FALSE]) == s)); stay[[k]] <- 1 - (hits - 1) / nrow(all) }
      stay[[k]] }
    use <- unique(lapply(orders, function(o) { B <- split(o[seq_len(N %/% m * m)], rep(seq_len(N %/% m), each = m)); B <- lapply(unname(B), sort); B[order(sapply(B, key))] }))
    for (x in seq_len(n)) for (y in seq_len(n)) if (x != y && all(X[[x]][, -S] == X[[y]][, -S])) for (B in use) {
      if (any(X[[x]][-unlist(B), ] != X[[y]][-unlist(B), ])) next
      p <- 1
      for (o in B) { a <- X[[x]][o, S, drop = FALSE]; b <- X[[y]][o, S, drop = FALSE]
        p <- p * if (all(a == b)) same(a) else if (all(rowSums(a) == rowSums(b)) && statistic(a) == statistic(b)) prod(1 / sapply(rowSums(a), W)) else 0
        if (p == 0) break }
      P[x, y] <- P[x, y] + weight * p / length(use)
    }
  }
  diag(P) <- 1 - rowSums(P)
  P
}

given <- read.csv(commandArgs(TRUE)[1], colClasses = "character")
given$p <- sapply(strsplit(given$probability, "/"), function(v) if (length(v) == 2) as.numeric(v[1]) / as.numeric(v[2]) else as.numeric(v))
good <- TRUE
for (name in names(sets)) {
  model <- sets[[name]][[1]]; K <- sets[[name]][[2]]; window <- if (length(sets[[name]]) > 3) sets[[name]][[4]] else 128
  start <- do.call(rbind, lapply(strsplit(sets[[name]][[3]], ""), as.numeric)); X <- all_tables(model, K, start)
  label <- sapply(X, function(t) paste(apply(t, 1, paste, collapse = ""), collapse = "|"))
  for (move in unique(given$move[given$set == name])) {
    g <- given[given$set == name & given$move == move, ]; A <- matrix(0, length(X), length(X)); stopifnot(setequal(g$from, label), g$to %in% label)
    A[cbind(match(g$from, label), match(g$to, label))] <- g$p
    P <- switch(move, exchange = exchange(X, K), turn = turn(X, K), link = link(X, K, window), redraw = redraw(X, K, model))
    ok <- max(abs(A - P)) < 1e-12; good <- good && ok
    cat(sprintf("%s %s: %d tables, largest difference %.1e, largest asymmetry %.1e, smallest probability %.2e %s\n",
                name, move, length(X), max(abs(A - P)), max(abs(P - t(P))), min(P), if (ok) "" else "FAILED"))
  }
}
quit(status = !good)
