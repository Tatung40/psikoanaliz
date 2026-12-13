V <- c("O","A","B","S","ABS","AS"); for (v in V) dyn.load(sprintf("v/%s.so", v))
fdg <- function(f, lo, up) function(p) vapply(seq_along(p), function(i) {   # optim.c fmingr, usebounds branch
  eps <- 1e-3; e1 <- eps; x <- p; tmp <- p[i] + eps; if (tmp > up[i]) { tmp <- up[i]; e1 <- tmp - p[i] }
  x[i] <- tmp; v1 <- f(x); e2 <- eps; tmp <- p[i] - eps; if (tmp < lo[i]) { tmp <- lo[i]; e2 <- p[i] - tmp }
  x[i] <- tmp; v2 <- f(x); (v1 - v2)/(e1 + e2) }, 0)
lb <- function(v, x0, f, g = NULL, lower = -Inf, upper = Inf, factr = 1e7, pgtol = 0, maxit = 100) {
  n <- length(x0); lo <- rep_len(as.double(lower), n); up <- rep_len(as.double(upper), n)
  if (is.null(g)) g <- fdg(f, lo, up)
  r <- .Call(sprintf("run_%s", v), as.double(x0), lo, up, function(x) f(x), function(x) as.double(g(x)), environment(),
             as.double(factr), as.double(pgtol), as.integer(maxit))
  list(par = r[[1]], value = r[[2]], convergence = r[[3]], message = r[[4]], counts = r[[5]]) }
