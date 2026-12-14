suppressMessages(library(catR, lib.loc = commandArgs(TRUE)[1])); t0 <- .37; nd <- function(f, t, h = 1e-5) (f(t + h) - f(t - h)) / (2 * h)
for (m in c("GPCM", "PCM")) { it <- if (m == "GPCM") rbind(c(1.1, -.6, .4, 1.1)) else rbind(c(-.6, .4, 1.1))
  for (D in c(1, 1.7)) { pr <- function(t) Pi(t, it, model = m, D = D)$Pi[1, ]; k <- !is.na(pr(t0)); g <- Pi(t0, it, model = m, D = D)$dPi[1, k]
    ## independent closed form: GPCM P_k ∝ exp(sum_{v<=k} D a (t - d_v)); dP_k = D a P_k (k - E[K])
    a <- if (m == "GPCM") it[1] else 1; dd <- if (m == "GPCM") it[-1] else it; s <- c(0, cumsum(D * a * (t0 - dd))); p <- exp(s) / sum(exp(s)); kk <- 0:length(dd)
    cat(sprintf("%s D=%.1f | P vs closed form %.1e | dP catR/numeric ratio %s | numeric vs closed %.1e | I catR %.6f closed %.6f\n", m, D, max(abs(pr(t0)[k] - p)),
      paste(round(g / nd(pr, t0)[k], 6), collapse = ","), max(abs(nd(pr, t0)[k] - D * a * p * (kk - sum(kk * p)))), Ii(t0, it, model = m, D = D)$Ii, D^2 * a^2 * sum(p * (kk - sum(kk * p))^2))) } }
