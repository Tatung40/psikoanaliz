## optim(method = "L-BFGS-B") reports convergence after a line search
## that made no progress.  Unique minimiser x* = 0.6; f is finite and C^1.
fn <- function(x) { z <- min(1, max(0, 4*(x - .75))); 10*(x - .6)^2 + 1e100*z^2*(3 - 2*z) }
gr <- function(x) { z <- min(1, max(0, 4*(x - .75))); 20*(x - .6) + 24e100*z*(1 - z) }
r <- optim(.5, fn, gr, method = "L-BFGS-B", lower = 0, upper = 1,
           control = list(factr = 100, pgtol = 1e-8))
str(r[c("par", "counts", "convergence", "message")])
gr(r$par)   # -2: not stationary, yet convergence == 0
R.version.string
