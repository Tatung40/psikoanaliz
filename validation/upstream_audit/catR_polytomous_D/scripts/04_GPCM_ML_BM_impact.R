suppressMessages(library(catR, lib.loc = commandArgs(TRUE)[1])); D <- 1.7
it <- rbind(c(1.1, -.6, .4, 1.1), c(.8, -1, 0, .9), c(1.4, -.2, .5, 1.6)); x <- c(2, 1, 1)
lp <- function(t) sum(sapply(1:3, function(i) { s <- c(0, cumsum(D * it[i, 1] * (t - it[i, -1]))); s[x[i] + 1] - log(sum(exp(s))) }))
Ifun <- function(t) sum(sapply(1:3, function(i) { s <- c(0, cumsum(D * it[i, 1] * (t - it[i, -1]))); p <- exp(s) / sum(exp(s)); k <- 0:3; D^2 * it[i, 1]^2 * sum(p * (k - sum(k * p))^2) }))
ml <- optimize(lp, c(-4, 4), maximum = TRUE, tol = 1e-12)$maximum; bm <- optimize(function(t) lp(t) - t^2 / 2, c(-4, 4), maximum = TRUE, tol = 1e-12)$maximum
for (m in c("ML", "BM")) { th <- thetaEst(it, x, model = "GPCM", method = m, D = D); se <- semTheta(th, it, x, model = "GPCM", method = m, D = D)
  cat(sprintf("GPCM D=1.7 %s theta %.6f ref %.6f | SE %.6f ref %.6f\n", m, th, if (m == "ML") ml else bm, se, if (m == "ML") 1 / sqrt(Ifun(ml)) else 1 / sqrt(Ifun(bm) + 1))) }
