# Independent base-R two-component interior-gap reference.
# The atom on the left contributes w*(1-Q), the right contributes (1-w)*P.
# Subtract the common mass w analytically before comparing, not after rounded CDF evaluation.
tails <- function(t, x, h, m, v, kernel) {
  a <- sqrt(v/(v + h^2 * (if (kernel == "gaussian") 1 else pi^2/3)))
  z <- (t - a*x - (1-a)*m)/(a*h)
  logcdf <- if (kernel == "gaussian") function(z) pnorm(z, log.p=TRUE) else function(z) plogis(z, log.p=TRUE)
  c(log(.75)+logcdf(z[2]), log(.25)+logcdf(-z[1]))
}
compare <- function(n, hx, hy, kernel, expected) {
  for (j in seq_along(expected)) {
    t <- n*c(.4,.5,.6)[j]
    src <- tails(t, c(0,n), hx, .75*n, .1875*n^2, kernel)
    objective <- function(y) {
      tgt <- tails(y, c(1,n+5), hy, 1+.75*(n+4), .1875*(n+4)^2, kernel)
      z <- c(tgt[1], src[2], tgt[2], src[1])
      u <- exp(z-max(z))
      sum(u[1:2])-sum(u[3:4])
    }
    root <- uniroot(objective, c(1,n+5), tol=1e-12)$root
    cat(kernel, t, format(root, digits=17), abs(root-expected[j]), "\n")
    stopifnot(abs(root-expected[j]) < 1e-9)
  }
}
compare(10,.35,.57,"gaussian",c(7.513280177769144,7.990150968798605,8.491018933275503))
compare(60,.246,.32,"logistic",c(32.21226667761118,32.82776861222927,33.78291612274858))
