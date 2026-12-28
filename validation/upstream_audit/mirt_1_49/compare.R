# Base R only: evaluates log L + log(I)/2 at the values returned by each mirt version and compares them with REFERENCE.csv.
# Usage: Rscript compare.R DIR VERSION...
A <- commandArgs(TRUE); D <- A[1]; R <- read.csv(file.path(D, "REFERENCE.csv"), colClasses = c(case = "character")); R <- R[R$check == "WLE", ]
b <- c(-5, -4, 0, 4, 5, 5.5); a <- c(1, 1, 1, 1.5, 2, 2); c0 <- .2
obj <- function(t, y) { s <- plogis(a * (t - b)); p <- c0 + (1 - c0) * s; q <- (1 - c0) * plogis(-a * (t - b)); sum(log(ifelse(y == 1, p, q))) + log(sum((a * (1 - c0) * s * (1 - s))^2 / (p * q))) / 2 }
get <- function(n, q) { v <- R$value[R$case == n & R$quantity == q]; if (length(v)) as.numeric(v) else NA }
for (v in A[-1]) {
  M <- read.csv(file.path(D, paste0("R_", v, ".csv")), header = FALSE, colClasses = c(V3 = "character", V5 = "character")); M <- M[M$V2 == "WLE", ]
  t <- as.numeric(M$V5); y <- lapply(strsplit(sub("3PL_", "", M$V3), ""), as.integer)
  g <- sapply(M$V3, get, "theta"); fg <- sapply(M$V3, get, "objective"); f <- mapply(obj, t, y)
  stopifnot(max(abs(mapply(obj, g, y) - fg)) < 1e-9)  # base R and 40-digit objective agree
  gap <- fg - f; bad <- gap > 1e-6
  cat(sprintf("%s: patterns %d, two maxima %d, lower local maximum returned %d, largest |theta error| otherwise %.1e\n", v, length(t), sum(sapply(M$V3, get, "maxima") > 1), sum(bad), max(abs(t - g)[!bad])))
  if (any(bad)) { d <- data.frame(pattern = M$V3, mirt = t, reference = g, objective_mirt = f, objective_reference = fg, gap = gap)[bad, ]; d <- d[order(-d$gap), ]; print(head(d, 4), row.names = FALSE, digits = 8); cat("gap range", range(gap[bad]), " |theta| error range", range(abs(t - g)[bad]), "\n") }
}
