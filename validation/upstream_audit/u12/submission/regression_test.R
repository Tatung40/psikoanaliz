## optim(method = "L-BFGS-B"): a line-search WARNING without any decrease of f
## was reported as "CONVERGENCE: REL_REDUCTION_OF_F" (fold - f <= 0 trivially)
fn <- function(x) { z <- min(1, max(0, 4*(x - .75))); 10*(x - .6)^2 + 1e100*z^2*(3 - 2*z) }
gr <- function(x) { z <- min(1, max(0, 4*(x - .75))); 20*(x - .6) + 24e100*z*(1 - z) }
r <- optim(.5, fn, gr, method = "L-BFGS-B", lower = 0, upper = 1,
           control = list(factr = 100, pgtol = 1e-8))
stopifnot(identical(r$convergence, 51L), identical(r$par, .5),
          identical(unname(r$counts), c(3L, 3L)),
          identical(r$message, "WARNING: ROUNDING ERRORS PREVENT PROGRESS"))
## ordinary convergence (interior and at a bound) is unchanged
fr <- function(x) 100*(x[2] - x[1]^2)^2 + (1 - x[1])^2
grr <- function(x) c(-400*x[1]*(x[2] - x[1]^2) - 2*(1 - x[1]), 200*(x[2] - x[1]^2))
r1 <- optim(c(-1.2, 1), fr, grr, method = "L-BFGS-B")
r2 <- optim(c(-1.2, 1), fr, grr, method = "L-BFGS-B", lower = c(-2, -2), upper = c(.8, 2))
stopifnot(r1$convergence == 0L, all.equal(r1$par, c(1, 1), tolerance = 1e-4),
          r2$convergence == 0L, all.equal(r2$par, c(.8, .64), tolerance = 1e-6))
