# Fixed-parameter unidimensional mirt objects without estimation. type/pars: list of items, each a named vector of mirt parameters.
suppressPackageStartupMessages(library(mirt)); options(digits = 15)
fixed <- function(items, type, K) {
  J <- length(items); D <- matrix(rep(0:(K - 1), J), K); colnames(D) <- paste0("j", 1:J)
  s <- mirt(D, 1, type, pars = "values", verbose = FALSE)
  for (j in 1:J) for (n in names(items[[j]])) s$value[s$item == paste0("j", j) & s$name == n] <- items[[j]][[n]]
  s$est <- FALSE; suppressWarnings(mirt(D, 1, type, pars = s, TOL = NaN, verbose = FALSE, calcNull = FALSE))
}
score <- function(obj, y, method, ...) fscores(obj, method = method, response.pattern = matrix(y, 1), append_response.pattern = FALSE, verbose = FALSE, ...)[1, 1:2]
nominal <- function(ak, d) c(a1 = 1, setNames(ak, paste0("ak", seq_along(ak) - 1)), setNames(d, paste0("d", seq_along(d) - 1)))
