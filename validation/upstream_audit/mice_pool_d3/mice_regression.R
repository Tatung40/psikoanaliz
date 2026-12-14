## mice 3.20.0 / HEAD: three defects. Usage: Rscript mice_regression.R <lib>; exit status = sum of failing defects' codes (A=1, B=2, C=4)
.libPaths(c(commandArgs(TRUE)[1], .libPaths())); suppressMessages(library(mice)); cat("mice", format(packageVersion("mice")), "\n")
status <- 0L; tol <- 1e-12
## ---- A. pool.r.squared(): inverse of the signed Fisher-z transform --------------------------------------------
## Reference (Harel 2009 as implemented): z_i = atanh(s_i), s_i = sqrt(R2_i) or sign(aR2_i)*sqrt(|aR2_i|), U = 1/(n-3),
## Rubin's rules on z; back-transform r = tanh(z): adjusted -> sign(r) r^2 (inverse of the signed root), R^2 -> max(r,0)^2.
ref_r2 <- function(v, n, adjusted) { s <- if (adjusted) sign(v) * sqrt(abs(v)) else sqrt(v); z <- atanh(s); m <- length(z)
  qb <- mean(z); t <- mean(1 / (n - 3)) + (1 + 1 / m) * var(z); g <- function(x) { r <- tanh(x); if (adjusted) sign(r) * r^2 else pmax(r, 0)^2 }
  c(est = g(qb), lo = g(qb - 1.96 * sqrt(t)), hi = g(qb + 1.96 * sqrt(t))) }
x <- c(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
Y <- list(c(3, 1, 4, 1, 5, 9, 2, 6, 5, 3), c(2, 7, 1, 8, 2, 8, 1, 8, 2, 8), c(5, 3, 5, 8, 9, 7, 9, 3, 2, 3))
fits <- as.mira(lapply(Y, function(y) lm(y ~ x)))
gl <- sapply(fits$analyses, function(f) c(r2 = summary(f)$r.squared, ar2 = summary(f)$adj.r.squared))
print(round(gl, 6))
A <- rbind(adj = pool.r.squared(fits, adjusted = TRUE)[1, 1:3], adj_ref = ref_r2(gl["ar2", ], 10, TRUE),
           r2 = pool.r.squared(fits)[1, 1:3], r2_ref = ref_r2(gl["r2", ], 10, FALSE)); print(A, digits = 10)
colnames(A) <- c("est", "lo", "hi")
okA <- c(adj_matches_ref = max(abs(A["adj", ] - A["adj_ref", ])) < tol, adj_ordered = A["adj", "lo"] <= A["adj", "est"] && A["adj", "est"] <= A["adj", "hi"],
         r2_matches_ref = max(abs(A["r2", ] - A["r2_ref", ])) < tol, r2_ordered = A["r2", "lo"] <= A["r2", "est"] && A["r2", "est"] <= A["r2", "hi"])
print(okA); if (!all(okA)) status <- status + 1L
## valid positive-R^2 input with z_lo > 0 must be unchanged (checked against the reference)
fit_hs <- with(mice(nhanes, m = 3, seed = 1, printFlag = FALSE), lm(chl ~ age + bmi))
okA2 <- max(abs(pool.r.squared(fit_hs)[1, 1:3] - ref_r2(sapply(fit_hs$analyses, function(f) summary(f)$r.squared), 25, FALSE))) < tol
cat("A unchanged-valid-case:", okA2, "\n"); if (!okA2 && all(okA)) status <- status + 1L
## ---- B. pool.vector()/pool.table(): per-term complete-data df -------------------------------------------------
## Reference: Barnard & Rubin (1999) per term with its own nu_com.
br <- function(m, b, t, nu) { lam <- (1 + 1 / m) * b / t; old <- (m - 1) / lam^2; obs <- (nu + 1) / (nu + 3) * nu * (1 - lam); old * obs / (old + obs) }
w <- data.frame(term = rep(c("a", "b"), 3), estimate = c(1.0, 2.0, 1.2, 2.5, 0.9, 1.6), std.error = c(.3, .4, .3, .5, .35, .45),
                df.residual = rep(c(8, 200), 3))
ref <- do.call(rbind, lapply(split(w, w$term), function(d) { m <- nrow(d); qb <- mean(d$estimate); u <- mean(d$std.error^2); b <- var(d$estimate)
  t <- u + (1 + 1 / m) * b; df <- br(m, b, t, d$df.residual[1]); data.frame(term = d$term[1], estimate = qb, df = df,
  p.value = 2 * pt(abs(qb / sqrt(t)), df, lower.tail = FALSE), lo = qb - qt(.975, df) * sqrt(t), hi = qb + qt(.975, df) * sqrt(t)) }))
p1 <- pool.table(w); p2 <- pool.table(w[c(2, 1, 4, 3, 6, 5), ]); p2 <- p2[match(p1$term, p2$term), ]
print(cbind(p1[, c("term", "estimate", "df", "p.value", "conf.low", "conf.high")], df_reordered = p2$df, df_ref = ref$df), digits = 8)
okB <- c(order_invariant = isTRUE(all.equal(p1$df, p2$df, tolerance = 0)) && isTRUE(all.equal(p1$p.value, p2$p.value, tolerance = 0)),
         df_ref = max(abs(p1$df - ref$df)) < 1e-10, p_ref = max(abs(p1$p.value - ref$p.value)) < 1e-10,
         ci_ref = max(abs(c(p1$conf.low - ref$lo, p1$conf.high - ref$hi))) < 1e-10)
print(okB); if (!all(okB)) status <- status + 2L
## ---- C. d3.loglik.lm()/d3.pars.lm(): zero weights ----------------------------------------------------------------
## Reference: stats::logLik.lm excludes zero-weight cases; zero-weight cases carry no information (?lm),
## so D3 with zero weights must equal D3 on the data without those cases.
d <- complete(mice(nhanes, m = 1, seed = 1, printFlag = FALSE)); wt <- c(rep(1, 10), rep(2, 10), rep(0, 5))
f <- lm(chl ~ age + bmi, data = d, weights = wt)
ll <- c(d3 = mice:::d3.loglik(f, mice:::d3.pars(f)), logLik = as.numeric(logLik(f))); print(ll, digits = 12)
imp <- mice(nhanes, m = 5, seed = 2, printFlag = FALSE); dl <- complete(imp, "all")
mk <- function(fm, keep, w) as.mira(lapply(dl, function(x) { x$w <- w; lm(fm, data = x[keep, ], weights = w) }))
D0 <- try(D3(mk(chl ~ age + bmi, 1:25, wt), mk(chl ~ age, 1:25, wt)), silent = TRUE)
D1 <- D3(mk(chl ~ age + bmi, 1:20, wt), mk(chl ~ age, 1:20, wt))
s0 <- if (inherits(D0, "try-error")) rep(NA_real_, 4) else D0$result[1:4] 
s1 <- D1$result[1:4]
print(rbind(zero_weights = s0, cases_dropped = s1), digits = 10) # statistic, df1, df2, p.value; if (inherits(D0, "try-error")) cat("D3 error:", D0)
okC <- c(loglik = isTRUE(abs(ll[["d3"]] - ll[["logLik"]]) < 1e-9), D3_invariance = all(is.finite(s0)) && max(abs(s0 - s1)) < 1e-8)
print(okC); if (!all(okC)) status <- status + 4L
cat("status", status, "\n"); quit(status = status)
