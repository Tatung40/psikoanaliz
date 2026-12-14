suppressMessages(library(catR, lib.loc = commandArgs(TRUE)[1])); cat("catR", format(packageVersion("catR")), "\n")
D <- 1.7; nd <- function(f, t, h = 1e-4) (f(t + h) - f(t - h)) / (2 * h); nd2 <- function(f, t, h = 1e-4) (f(t + h) - 2 * f(t) + f(t - h)) / h^2
t0 <- 0.37; r <- function(x) formatC(max(abs(x)), format = "e", digits = 2)
## 4PL: P = c + (d - c) plogis(D a (t - b))
it <- cbind(a = c(1.2, .7), b = c(-.3, .8), c = c(.2, .1), d = c(.95, 1))
P4 <- function(t) it[, 3] + (it[, 4] - it[, 3]) * plogis(D * it[, 1] * (t - it[, 2]))
pp <- Pi(t0, it, D = D); I4 <- with(as.list(1), D^2 * it[, 1]^2 * (P4(t0) - it[, 3])^2 * (it[, 4] - P4(t0))^2 / ((it[, 4] - it[, 3])^2 * P4(t0) * (1 - P4(t0))))
cat("4PL  |P-ref|", r(pp$Pi - P4(t0)), " |dP|", r(pp$dPi - nd(P4, t0)), " |d2P|", r(pp$d2Pi - nd2(P4, t0)), " |I - closed form|", r(Ii(t0, it, D = D)$Ii - I4), " |I - P'^2/(P(1-P))|", r(Ii(t0, it, D = D)$Ii - nd(P4, t0)^2 / (P4(t0) * (1 - P4(t0)))), "\n")
## polytomous: I = sum_k P_k'^2 / P_k ; J (catR Ji) = sum_k P_k' P_k'' / P_k
poly <- list(GRM = rbind(c(1.3, -1, 0, 1.2)), GPCM = rbind(c(1.1, -.6, .4, 1.1)), PCM = rbind(c(-.6, .4, 1.1)), NRM = rbind(c(.8, .2, 1.4, -.3, -.5, .6)))
for (m in names(poly)) { pr <- function(t) Pi(t, poly[[m]], model = m, D = D)$Pi[1, ]; k <- !is.na(pr(t0))
  Iref <- sum((nd(pr, t0)^2 / pr(t0))[k]); Jref <- sum((nd(pr, t0) * nd2(pr, t0) / pr(t0))[k])
  cat(sprintf("%-4s sum P %.15f |dP| %s |I| %s |J| %s\n", m, sum(pr(t0)[k]), r((Pi(t0, poly[[m]], model = m, D = D)$dPi[1, ] - nd(pr, t0))[k]),
      r(Ii(t0, poly[[m]], model = m, D = D)$Ii - Iref), r(Ji(t0, poly[[m]], model = m, D = D)$Ji - Jref))) }
## estimators, 3PL dichotomous bank
b3 <- cbind(a = c(1, 1.5, .8, 2, 1.2, .9), b = c(-1, -.5, 0, .5, 1, 1.5), c = c(.2, .1, .25, .15, .2, .1), d = 1); x <- c(1, 1, 0, 1, 0, 1)
P <- function(t) b3[, 3] + (1 - b3[, 3]) * plogis(D * b3[, 1] * (t - b3[, 2])); ll <- function(t) sum(x * log(P(t)) + (1 - x) * log(1 - P(t)))
I <- function(t) sum(Ii(t, b3, D = D)$Ii); J <- function(t) sum(Ji(t, b3, D = D)$Ji)
## Warm WL: d/dt log L + J/(2I) = 0 ;  BM N(0,1): d/dt [log L - t^2/2] = 0, SE 1/sqrt(I + 1)
wl <- uniroot(function(t) nd(ll, t, 1e-6) + J(t) / (2 * I(t)), c(-3, 3), tol = 1e-12)$root
bm <- optimize(function(t) ll(t) - t^2 / 2, c(-4, 4), maximum = TRUE, tol = 1e-12)$maximum
q <- seq(-4, 4, length.out = 33); w <- dnorm(q) * sapply(q, function(t) exp(ll(t))); eap <- sum(q * w) / sum(w)
for (m in c("ML", "BM", "WL", "EAP")) { th <- thetaEst(b3, x, method = m, D = D); se <- semTheta(th, b3, x, method = m, D = D)
  ref <- switch(m, ML = optimize(ll, c(-4, 4), maximum = TRUE, tol = 1e-12)$maximum, BM = bm, WL = wl, EAP = eap)
  sref <- switch(m, ML = 1 / sqrt(I(th)), BM = 1 / sqrt(I(th) + 1), WL = 1 / sqrt(I(th)), EAP = sqrt(sum((q - eap)^2 * w) / sum(w)))
  cat(sprintf("%-3s theta %.8f ref %.8f | SE %.8f ref %.8f\n", m, th, ref, se, sref)) }
