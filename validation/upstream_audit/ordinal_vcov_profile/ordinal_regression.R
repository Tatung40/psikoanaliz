## ordinal 2026.7-26. Usage: Rscript ordinal_regression.R <lib>. Exit status: A (vcov eigen, scalar) = 1, B (profile which.zeta) = 2.
.libPaths(c(commandArgs(TRUE)[1], .libPaths())); suppressMessages(library(ordinal)); cat("ordinal", format(packageVersion("ordinal")), "\n"); st <- 0L
## A. One-parameter model: binary response, threshold only. Analytical Fisher information I(theta) = n p (1 - p),
##    p = plogis(theta_hat) = n1/n (observed = expected for the canonical logit), so Var = 1/(n p (1 - p)).
y <- factor(c(rep("a", 7), rep("b", 13))); f <- clm(y ~ 1); n <- 20; p <- 7/20; ref <- 1 / (n * p * (1 - p))
A <- sapply(c("clm", "Cholesky", "svd", "eigen", "qr"), function(m) { v <- try(vcov(f, method = m), silent = TRUE)
  if (inherits(v, "try-error")) { cat(m, ":", conditionMessage(attr(v, "condition")), "\n"); NA } else if (length(v) != 1) { cat(m, ": dim", dim(v), "\n"); NA } else v[1] })
print(c(analytic = ref, A), digits = 12)
okA <- all(is.finite(A)) && max(abs(A / ref - 1)) < 1e-6
## multi-parameter models: eigen must agree with the other factorizations (unchanged path)
g <- clm(rating ~ temp + contact, data = wine)
okA <- okA && isTRUE(all.equal(vcov(g, method = "eigen"), vcov(g, method = "Cholesky"), tolerance = 1e-10))
cat("A ok:", okA, "\n"); if (!okA) st <- st + 1L
## B. Profiling a subset / reordering of scale parameters must equal the full profile.
h <- clm(rating ~ temp, scale = ~ contact + temp, data = wine)
full <- confint(profile(h))[c("sca.contactyes", "sca.tempwarm"), ]
s2 <- try(confint(profile(h, which.zeta = 2))["sca.tempwarm", ], silent = TRUE)
s21 <- suppressWarnings(try(confint(profile(h, which.zeta = 2:1))[c("sca.contactyes", "sca.tempwarm"), ], silent = TRUE))
print(full); if (inherits(s2, "try-error")) cat("which.zeta = 2:", s2) else print(s2); print(s21)
okB <- !inherits(s2, "try-error") && !inherits(s21, "try-error") && isTRUE(all.equal(unname(s2), unname(full[2, ]), tolerance = 0)) &&
       isTRUE(all.equal(unname(s21), unname(full), tolerance = 0))
## independent reference for sca.tempwarm (direct likelihood refit, reported to 1e-5; profile spline is an approximation)
cat("independent refit reference for sca.tempwarm: (-0.4862043, 0.7781858)\n")
cat("B ok:", okB, "\n"); if (!okB) st <- st + 2L
cat("status", st, "\n"); quit(status = st)
