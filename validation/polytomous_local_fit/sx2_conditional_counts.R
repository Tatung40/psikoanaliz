# Simultaneous exact limits for the rates of the stages "items" (SX2_CONDITIONAL_TEST.md, sections 15 and 16), base R alone.
# Third registration: archived counts. Fourth: counted again from the p-values of every sample and compared with the archived counts.
# Usage: Rscript sx2_conditional_counts.R FOLDER
folder <- commandArgs(TRUE)[1]
read <- function(name) {                                                         # the JSON of these files as an R expression
  s <- paste(readLines(file.path(folder, name), warn = FALSE), collapse = " ")
  s <- gsub("\"([a-z_]+)\": *", "\\1=", s); for (p in list(c("[", "list("), c("]", ")"), c("{", "list("), c("}", ")"))) s <- gsub(p[1], p[2], s, fixed = TRUE)
  eval(parse(text = s))
}
limits <- function(tables, label) {
  use <- Filter(function(t) length(t$changed) < 2, tables)
  y <- unlist(lapply(use, function(t) c(unlist(t$after)[setdiff(seq_len(t$design[[2]]), unlist(t$changed) + 1)], t$more_than_one, if (!length(t$changed)) t$common)))
  n <- unlist(lapply(use, function(t) rep(t$samples - t$not_calibrated, t$design[[2]] - length(t$changed) + 1 + !length(t$changed))))
  low <- function(a) ifelse(y > 0, qbeta(a, y, n - y + 1), 0)
  J <- sapply(use, function(t) t$design[[2]]); d <- length(tables)
  p <- mapply(function(y, n) binom.test(y, n, .05, "greater")$p.value, y, n)
  cat(sprintf("%s: %d comparisons; limits of section 13 have the error %.4f together; limit .05/%d = %.6f: largest lower limit %.4f (%d of %d), smallest p of 'rate <= .05' %.4f, times %d = %.3f, Holm %.3f; rates above .05: %d\n",
              label, length(y), sum(mapply(function(t, j) (j - length(t$changed)) * .05 / d / j + .05 / d * (1 + !length(t$changed)), use, J)), length(y), .05 / length(y),
              max(low(.05 / length(y))), y[which.max(low(.05 / length(y)))], n[which.max(low(.05 / length(y)))], min(p), length(y), min(1, min(p) * length(y)), min(p.adjust(p, "holm")), sum(low(.05 / length(y)) > .05)))
  sum(low(.05 / length(y)) > .05)
}
bad <- limits(read("items.json"), "third registration, analysis after it")
if (file.exists(file.path(folder, "items4.json"))) {
  tables <- read("items4.json"); x <- read.csv(gzfile(file.path(folder, "items4.csv.gz")), header = FALSE, fill = TRUE, col.names = paste0("v", 1:24))
  for (k in seq_along(tables)) {
    t <- tables[[k]]; J <- t$design[[2]]; r <- as.matrix(x[x$v1 == k - 1, 2 + seq_len(2 * J + 2)]); r <- r[!is.na(r[, 1]), , drop = FALSE]
    hit <- function(j) { h <- r[, j, drop = FALSE] <= .05 + 1e-9; h[is.na(h)] <- FALSE; h }
    gate <- hit(2 * J + 2)[, 1]; after <- hit(J + seq_len(J)) & !gate
    same <- all(colSums(hit(seq_len(J))) == unlist(t$before), colSums(after) == unlist(t$after), sum(gate) == t$more_than_one, sum(hit(2 * J + 1)) == t$common)
    if (!same) { cat("design", k, "counts differ\n"); bad <- bad + 1 }
  }
  cat("counts from the p-values of every sample equal the archived counts:", bad == 0, "\n")
  bad <- bad + limits(tables, "fourth registration")
}
quit(status = bad > 0)
