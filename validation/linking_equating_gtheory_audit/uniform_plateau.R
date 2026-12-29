# Uniform kernel, interior gaps. Base R from the definition; levels are compared as integers k M == l N.
# Rscript uniform_plateau.R CASES.json [kernel.R of kequate 1.6.4]
a <- commandArgs(TRUE); cases <- jsonlite::fromJSON(a[1], simplifyDataFrame = FALSE)
form <- function(n, h = NULL) { N <- sum(n); y <- seq_along(n) - 1; m <- sum(y*n)/N; v <- (sum(y^2*n) - N*m^2)/(N - 1)
  if (is.null(h)) h <- sqrt(v/(v - 1/12))                         # penalty 0: a h = 1
  s <- sqrt(v/(v + h^2/12)); k <- n > 0
  list(n = n[k], N = N, y = y, c = s*y[k] + (1 - s)*m, w = s*h/2) }
cdf <- function(t, Z) sapply(t, function(q) sum(Z$n*pmin(pmax((q - Z$c + Z$w)/(2*Z$w), 0), 1)))   # as a count; neighbouring blocks may overlap
wrong <- 0; worst <- 0; refused <- 0; unique <- 0
for (z in cases) { X <- form(z$f, z$hx); Y <- form(z$g, z$hy); k <- length(Y$n)
  level <- cumsum(Y$n)[-k][diff(Y$c) > 2*Y$w + 1e-9]; b <- sort(c(Y$c - Y$w, Y$c + Y$w)); Gb <- cdf(b, Y)   # G is linear between b
  e <- sapply(X$y, function(x) { p <- pmin(pmax((x - X$c + X$w)/(2*X$w), 0), 1)
    if (all(p %in% 0:1)) { if (any(sum(X$n*p)*Y$N == level*X$N)) return(NA) }                # integers: exact
    else if (any(abs(sum(X$n*p)/X$N - level/Y$N) < 1e-12)) return(NA)
    u <- sum(X$n*p)/X$N*Y$N; j <- max(which(Gb < u)); b[j] + (b[j + 1] - b[j])*(u - Gb[j])/(Gb[j + 1] - Gb[j]) })
  y <- as.numeric(unlist(z$y)); if (anyNA(e) != (length(y) == 0)) wrong <- wrong + 1
  else if (anyNA(e)) refused <- refused + 1 else { unique <- unique + 1; worst <- max(worst, abs(e - y)) } }
cat("cases", length(cases), "| refused by both", refused, "| computed by both", unique, "| disagreements", wrong, "| largest difference", worst, "\n")
if (length(a) > 1) { for (x in parse(a[2])) if (is.call(x) && as.character(x[[2]])[1] %in% c("eqinv", "eqinvCE")) eval(x)
  for (n in list(c(1, rep(0, 9), 1), c(1, 0, 0, 0, 0, 4, rep(0, 9), 4, 0, 0, 0, 0, 1))) { q <- 50*n; X <- form(q); v <- var(rep(X$y, q)); m <- sum(X$y*q)/X$N; h <- sqrt(v/(v - 1/12))
    cat("solutions of G(t) = 1/2:", X$c[length(X$n)/2] + X$w, "to", X$c[length(X$n)/2 + 1] - X$w, "| kequate eqinv", eqinv(.5, q/X$N, X$y, v, m, h, "uniform", 1, .5, FALSE),
        "| eqinvCE", eqinvCE(.5, q/X$N, X$y, X$y, v, m, h, "uniform", 1, .5, FALSE), "\n") } }
