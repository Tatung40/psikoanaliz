## semTools htmt(): covariance detection regression (R/htmt.R l.111-116, 0.5-10 / HEAD)
## Usage: Rscript htmt_regression.R  (expects semTools on .libPaths()); exits non-zero on failure.
suppressMessages(library(semTools))
v <- paste0("x", 1:4)
R0 <- matrix(c(1,.9,.8,.8, .9,1,.8,.8, .8,.8,1,.9, .8,.8,.9,1), 4, dimnames = list(v, v))
stopifnot(min(eigen(R0, only.values = TRUE)$values) > 0)          # positive definite
D <- diag(c(1, 10, 1, 10)); S <- D %*% R0 %*% D; dimnames(S) <- dimnames(R0)
mod <- "A =~ x1 + x2 \n B =~ x3 + x4"
h <- function(M, h2 = FALSE) unname(htmt(mod, sample.cov = M, htmt2 = h2)[2, 1])
truth <- .8 / .9                                                  # mean between / sqrt(within*within)
res <- c(htmt_cor = h(R0), htmt_cov = h(S), htmt2_cor = h(R0, TRUE), htmt2_cov = h(S, TRUE))
print(c(packageVersion("semTools")), quote = FALSE); print(res, digits = 10)
ok <- abs(res - truth) < 1e-12
print(ok)
if (!all(ok)) quit(status = 1)
