# Base R: causes of the archived package comparisons that did not pass. Rscript disputes.R (from the repository root)
suppressMessages(library(jsonlite)); F <- "validation/equating/fixtures/"
ref <- function(f) { l <- readLines(paste0("validation/equating/", f)); k <- sub(" .*", "", l); setNames(lapply(sub("^[^ ]+ ", "", l), fromJSON), k) }
R1 <- ref("r_reference_run_46173192602.txt"); R2 <- ref("r_reference_run_46173780153.txt"); R3 <- ref("r_reference_final_run_46220574239.txt")
R <- c(R1, R2[setdiff(names(R2), names(R1))]); D <- 1.7
gp <- function(t, a, b) { z <- c(0, cumsum(D * a * (t - b))); p <- exp(z - max(z)); p / sum(p) }
score <- function(items, t) sum(sapply(items, function(i) sum(gp(t, i$a, i$b) * (0:length(i$b)))))
tse <- function(x, y) { n <- sum(sapply(x, function(i) length(i$b))); sapply(1:(n - 1), function(s) { th <- uniroot(function(t) score(x, t) - s, c(-80, 80), tol = 1e-13)$root; score(y, th) }) }
d <- read.csv(paste0(F, "irt_dich.csv")); p <- read.csv(paste0(F, "irt_poly.csv"))
f1 <- function(f) lapply(which(d$form == f), function(j) list(a = 1, b = d$b[j], id = d$item[j]))
fp <- function(f) { z <- p[p$model == "PCM" & p$form == f, ]; lapply(seq_len(nrow(z)), function(j) list(a = 1, b = as.numeric(z[j, paste0("b", 1:(z$ncat[j] - 1))]), id = z$item[j])) }
for (nm in c("dich_1PL", "poly_PCM")) {
  X <- (if (nm == "dich_1PL") f1 else fp)("X"); Y <- (if (nm == "dich_1PL") f1 else fp)("Y")
  k <- unlist(R[[paste0("plink_", nm)]]$constants); A <- k[4]; B <- k[8]              # Stocking-Lord, slope left free by plink
  tab <- R[[paste0("plink_", nm, "_equate")]]$tse; y <- as.numeric(tab$Y); y <- y[2:(length(y) - 1)]
  mv <- function(slope) tse(lapply(X, function(i) list(a = slope, b = A * i$b + B)), Y)[seq_along(y)]
  cat(sprintf("%s plink A=%.6f B=%.6f | table vs slope kept at 1: %.2e | table vs consistent slope 1/A: %.2e\n", nm, A, B, max(abs(mv(1) - y)), max(abs(mv(1 / A) - y))))
}
# simultaneous 1PL (D = 1, unit slope), own objective of equateMultiple: sum over forms of (present item curve - mean-parameter curve)^2
m <- read.csv(paste0(F, "irt_multi.csv")); ids <- sort(unique(m$item)); b <- sapply(c("A","B","C"), function(f) m$b[m$form == f][match(ids, m$item[m$form == f])]); b <- b[rowSums(!is.na(b)) >= 2, ]
J <- matrix(0, 30, 30); for (i in 1:29) J[i, i + 1] <- J[i + 1, i] <- sqrt(i); e <- eigen(J, symmetric = TRUE); x <- e$values; w <- e$vectors[1, ]^2
P <- function(b) plogis(outer(x, b, "-"))
obj <- function(v, base, trf) { B <- numeric(3); B[-base] <- v; bs <- rowMeans(sweep(b, 2, B, "+"), na.rm = TRUE)
  sum(sapply(1:3, function(t) { s <- !is.na(b[, t]); q <- P(b[s, t]) - P(bs[s] - B[t]); sum(.5 * w * (if (trf) rowSums(q)^2 else rowSums(q^2))) })) }
for (trf in c(FALSE, TRUE)) for (base in 1:2) {
  r <- unlist(R3[[sprintf("multi_1PL_%s_base%d", if (trf) "trf" else "irf", base)]]$B)[-base]
  o <- optim(r, obj, base = base, trf = trf, method = "BFGS", control = list(reltol = 1e-16, maxit = 1000, ndeps = rep(1e-5, 2)))
  o <- nlm(obj, o$par, base = base, trf = trf, gradtol = 1e-12, steptol = 1e-12, iterlim = 1000)
  cat(sprintf("1PL %s base%d objective package %.10f base R %.10f | distance %.2e | B %s\n", if (trf) "trf" else "irf", base, obj(r, base, trf), o$minimum, max(abs(o$estimate - r)), paste(format(o$estimate, digits = 12), collapse = " ")))
}
g <- read.csv(paste0(F, "ctt_eg.csv")); fx <- tabulate(g$score[g$form == "X"] + 1, 21)
s <- function(eps) fitted(glm(fx ~ poly(0:20, 3), family = poisson, control = glm.control(epsilon = eps, maxit = 100)))
cat("loglinear degree 3: fitted at epsilon 1e-8 vs 1e-14, max", format(max(abs(s(1e-8) - s(1e-14)))), "\n")
