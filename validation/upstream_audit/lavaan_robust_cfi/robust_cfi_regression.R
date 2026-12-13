## lavaan robust CFI/TLI/RNI (Brosseau-Liard & Savalei 2014; Brosseau-Liard, Savalei & Li 2012)
## must not revert to ordinary indices when a scaling factor equals exactly 1 (R/lav_fit_cfi.R l.48, 75, 123).
## Usage: Rscript robust_cfi_regression.R <lib>   exit 1 = defect present
.libPaths(c(commandArgs(TRUE)[1], .libPaths())); suppressMessages(library(lavaan))
cat("lavaan", format(packageVersion("lavaan")), "\n")
## Definitions (T = unscaled ML statistic, c = scaling factors):
cfiR <- function(T, d, Tb, db, c, cb) 1 - max(T - c*d, 0) / max(T - c*d, Tb - cb*db, 0)
rniR <- function(T, d, Tb, db, c, cb) 1 - (T - c*d) / (Tb - cb*db)
tliR <- function(T, d, Tb, db, c, cb) 1 - ((T - c*d) * db) / ((Tb - cb*db) * d)
L <- function(f, T, d, Tb, db, c, cb) getFromNamespace(f, "lavaan")(x2 = T, df = d, x2_null = Tb, df_null = db, c_hat = c, c_hat_null = cb)
ok <- c(); tol <- 1e-12
## 1. Grok's case: c = 1, c_b = 32.630
g <- list(T = 547.810, d = 9, Tb = 1436.251, db = 15)
for (cc in list(c(1, 32.630), c(32.630, 1), c(1 + 1e-9, 32.630), c(1 - 1e-9, 32.630), c(1.5, 1 + 1e-9), c(1.5, 1))) {
  a <- c(g, c = cc[1], cb = cc[2]); lab <- sprintf("c=%.10g,cb=%.10g", cc[1], cc[2])
  v <- c(cfi = do.call(L, c("lav_fit_cfi", a)), tli = do.call(L, c("lav_fit_tli", a)), rni = do.call(L, c("lav_fit_rni", a)))
  r <- c(cfi = do.call(cfiR, a), tli = do.call(tliR, a), rni = do.call(rniR, a))
  cat(sprintf("%-26s lavaan cfi %.5f tli %.5f rni %.5f | definition cfi %.5f tli %.5f rni %.5f\n", lab, v[1], v[2], v[3], r[1], r[2], r[3]))
  ok[lab] <- all(abs(v - r) < tol)
}
## 2. Ordinary calls (c_hat not supplied) are the non-robust indices
o <- c(getFromNamespace("lav_fit_cfi", "lavaan")(547.810, 9, 1436.251, 15), getFromNamespace("lav_fit_tli", "lavaan")(547.810, 9, 1436.251, 15))
ok["ordinary"] <- all(abs(o - c(1 - 538.81/1421.251, 1 - (538.81*15)/(1421.251*9))) < tol)
## 3. End to end via the public NACOV interface: c_hat == 1 exactly
v6 <- paste0("x", 1:6); m <- "f =~ x1 + x2 + x3 + x4 + x5 + x6"; X <- HolzingerSwineford1939[, v6]; N <- nrow(X)
G <- lavInspect(cfa(m, X, estimator = "MLM"), "gamma"); S <- cov(X) * (N - 1) / N
fitk <- function(k) cfa(m, sample.cov = S, sample.nobs = N, NACOV = G * k, estimator = "MLM")
## scale Gamma_hat so that the Satorra-Bentler factor is exactly 1 (scan +-64 ulps of 1/c0; platform-specific rounding)
c0 <- fitMeasures(fitk(1), "chisq.scaling.factor")[[1]]
for (j in c(0, rbind(1:64, -(1:64)))) { k <- (1 / c0) * (1 + j * 2^-52); f <- fitk(k)
  if (fitMeasures(f, "chisq.scaling.factor")[[1]] == 1) break }
Gk <- G * k; ev <- eigen(Gk, symmetric = TRUE, only.values = TRUE)$values
fm <- fitMeasures(f, c("chisq", "df", "baseline.chisq", "baseline.df", "chisq.scaling.factor", "baseline.chisq.scaling.factor", "cfi", "tli", "rni", "cfi.robust", "tli.robust", "rni.robust"))
cat(sprintf("NACOV = %.17g * Gamma_hat; symmetric %s; min eigenvalue %.3e; c_hat == 1: %s\n", k, isSymmetric(Gk), min(ev), fm[["chisq.scaling.factor"]] == 1)); print(fm, digits = 10)
a <- with(as.list(fm), list(T = chisq, d = df, Tb = baseline.chisq, db = baseline.df, c = chisq.scaling.factor, cb = baseline.chisq.scaling.factor))
e2e <- c(cfi = do.call(cfiR, a), tli = do.call(tliR, a), rni = do.call(rniR, a)); print(e2e, digits = 10)
ok["e2e_admissible"] <- isSymmetric(Gk) && min(ev) > 0 && fm[["chisq.scaling.factor"]] == 1 && fm[["baseline.chisq.scaling.factor"]] != 1
ok["e2e_robust"] <- all(abs(fm[c("cfi.robust", "tli.robust", "rni.robust")] - e2e) < 1e-10)
print(ok); if (!all(ok)) quit(status = 1)
