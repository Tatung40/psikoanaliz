suppressMessages(library(ordinal, lib.loc = commandArgs(TRUE)[1]))
f <- clm(rating ~ temp, scale = ~ contact + temp, data = wine)
y <- as.integer(wine$rating); x <- wine$temp == "warm"; s1 <- wine$contact == "yes"; s2 <- x
## independent likelihood: P(Y<=j) = plogis((th_j - b x) / exp(z1 s1 + z2 s2)), th increasing via cumulative exp increments
nll <- function(p, z2) { th <- cumsum(c(p[1], exp(p[2:4]))); sd <- exp(p[6] * s1 + z2 * s2)
  cdf <- function(k) ifelse(k == 0, 0, ifelse(k == 5, 1, plogis((th[pmax(1, pmin(4, k))] - p[5] * x) / sd)))
  -sum(log(cdf(y) - cdf(y - 1))) }
st <- c(f$alpha[1], log(diff(f$alpha)), f$beta, f$zeta[1])
prof <- function(z2) -optim(st, nll, z2 = z2, method = "BFGS", control = list(reltol = 1e-14, maxit = 1000))$value
lmax <- prof(f$zeta[2]); cat(sprintf("logLik ref %.10f clm %.10f\n", lmax, f$logLik))
ci <- c(uniroot(function(z) 2 * (lmax - prof(z)) - qchisq(.95, 1), c(f$zeta[2] - 3, f$zeta[2]), tol = 1e-10)$root,
        uniroot(function(z) 2 * (lmax - prof(z)) - qchisq(.95, 1), c(f$zeta[2], f$zeta[2] + 3), tol = 1e-10)$root)
print(c(ref_lower = ci[1], ref_upper = ci[2]))
