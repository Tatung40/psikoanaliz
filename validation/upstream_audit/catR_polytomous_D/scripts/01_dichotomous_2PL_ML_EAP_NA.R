suppressMessages(library(catR, lib.loc = commandArgs(TRUE)[1]))
## synthetic 2PL bank (a, b, c=0, d=1), D = 1
it <- cbind(a = c(1, 1.5, .8, 2, 1.2), b = c(-1, -.5, 0, .5, 1), c = 0, d = 1); x <- c(1, 1, 0, 1, 0)
P <- function(t) plogis(it[, 1] * (t - it[, 2])); ll <- function(t, k = rep(TRUE, 5)) sum((x * log(P(t)) + (1 - x) * log(1 - P(t)))[k])
I <- function(t, k = rep(TRUE, 5)) sum((it[, 1]^2 * P(t) * (1 - P(t)))[k])
ml <- optimize(ll, c(-4, 4), maximum = TRUE, tol = 1e-12)$maximum
q <- seq(-4, 4, length.out = 33); w <- dnorm(q) * sapply(q, function(t) exp(ll(t))); eap <- sum(q * w) / sum(w); psd <- sqrt(sum((q - eap)^2 * w) / sum(w))
cat(sprintf("ML   catR %.8f ref %.8f | SEM catR %.8f ref %.8f\n", thetaEst(it, x, method = "ML", D = 1), ml, semTheta(ml, it, x, method = "ML", D = 1), 1/sqrt(I(ml))))
cat(sprintf("EAP  catR %.8f ref(33-pt, N(0,1)) %.8f | SEM catR %.8f ref %.8f\n", thetaEst(it, x, method = "EAP", D = 1), eap, semTheta(eap, it, x, method = "EAP", D = 1), psd))
## missing response: NA must equal dropping the item
xn <- x; xn[3] <- NA; k <- !is.na(xn)
mln <- optimize(function(t) sum((xn * log(P(t)) + (1 - xn) * log(1 - P(t)))[k]), c(-4, 4), maximum = TRUE, tol = 1e-12)$maximum
a <- try(thetaEst(it, xn, method = "ML", D = 1), silent = TRUE); b <- thetaEst(it[k, ], xn[k], method = "ML", D = 1)
s1 <- try(semTheta(b, it, xn, method = "ML", D = 1), silent = TRUE); s2 <- semTheta(b, it[k, ], xn[k], method = "ML", D = 1)
cat(sprintf("NA   catR(with NA) %s | catR(dropped) %.8f | ref %.8f | SEM with NA %s dropped %.8f ref %.8f\n", format(a), b, mln, format(s1), s2, 1/sqrt(I(mln, k))))
## all-correct pattern under ML (no finite MLE)
cat("ML all-correct:", thetaEst(it, rep(1, 5), method = "ML", D = 1), " SEM:", semTheta(thetaEst(it, rep(1, 5), method = "ML", D = 1), it, rep(1, 5), method = "ML", D = 1), "\n")
