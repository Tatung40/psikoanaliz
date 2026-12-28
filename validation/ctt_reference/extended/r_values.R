# Independent R references: psych, lavaan (standardized and raw-score one-factor ML), reliacoef and closed forms. Usage: Rscript r_values.R OUT_DIR
d <- commandArgs(TRUE)[1]
suppressMessages({library(psych); library(lavaan); library(jsonlite)})
omega <- function(data) {
  v <- names(data); fit <- cfa(paste("F =~", paste(v, collapse = " + ")), data = data, std.lv = TRUE, estimator = "ML")
  p <- parameterEstimates(fit); l <- p$est[p$op == "=~"]; t <- p$est[p$op == "~~" & p$lhs == p$rhs & p$lhs %in% v]
  list(value = sum(l)^2 / (sum(l)^2 + sum(t)), proper = lavInspect(fit, "converged") && all(t > 0))
}
out <- list()
for (nm in c("poly", "binary")) {
  x <- read.csv(file.path(d, paste0(nm, ".csv"))); k <- ncol(x); S <- cov(x); V <- sum(S)
  g <- suppressWarnings(guttman(cor(x))); z <- omega(as.data.frame(scale(x))); w <- omega(x)
  h1 <- rowSums(x[, seq(1, k, 2)]); h2 <- rowSums(x[, seq(2, k, 2)]); r <- cor(h1, h2); tot <- h1 + h2; m <- mean(tot)
  out[[nm]] <- list(alpha = suppressWarnings(alpha(x, check.keys = FALSE))$total$raw_alpha, omega_std_ml = z$value, omega_raw_ml = w$value,
    proper = z$proper && w$proper, lambda1 = g$lambda.1, lambda2 = g$lambda.2, lambda3 = g$lambda.3, lambda6 = g$lambda.6,
    sb_odd_even = 2 * r / (1 + r), guttman_l4_odd_even = 2 * (1 - (var(h1) + var(h2)) / var(tot)),
    kr21 = k / (k - 1) * (1 - m * (k - m) / (k * var(tot))), feldt_brennan = V * (V - sum(diag(S))) / (V^2 - sum(rowSums(S)^2)),
    reliacoef_feldt = unname(unlist(reliacoef::feldt(S))[1]), reliacoef_gilmer = unname(unlist(reliacoef::gilmer(S))[1]))
}
out$versions <- as.list(sapply(c("psych", "lavaan", "reliacoef"), function(p) as.character(packageVersion(p))))
write_json(out, file.path(d, "r.json"), auto_unbox = TRUE, digits = NA)
