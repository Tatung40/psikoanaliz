## lme4 glmer free-dispersion Gaussian: A) zero prior weights in GaussianDist::aic, B) profilePhi denominator sum(w).
## Usage: Rscript lme4_regression.R <lib>   exit status = A(1) + B(2) for failing defects. DEFAULT glmerControl() throughout.
.libPaths(c(commandArgs(TRUE)[1], .libPaths())); suppressMessages(library(lme4)); cat("lme4", format(packageVersion("lme4")), "\n")
st <- 0L
fam <- gaussian(link = "log"); f <- Reaction ~ Days + (1 | Subject)     # log link: glmer (identity is redirected to lmer)
pars <- function(m) c(fixef(m), theta = unname(getME(m, "theta")), sigma = sigma(m), dev = deviance(m), logLik = as.numeric(logLik(m)))
fitg <- function(d, w, ctl = glmerControl()) { d$w <- w; suppressWarnings(glmer(f, data = d, family = fam, weights = w, control = ctl)) }
## Exact Gaussian likelihood (var_i = s2/w_i, cases with w_i > 0 only), profiled s2 = dev/n+:
##   -2 l = sum_{w>0} [log(2 pi s2 / w_i) + w_i r_i^2 / s2] = n+ (log(2 pi dev/n+) + 1) - sum_{w>0} log w_i ;  R's aic adds 2.
aicRef <- function(y, mu, w) { k <- w > 0; dev <- sum(w[k] * (y[k] - mu[k])^2); n <- sum(k); n * (log(2 * pi * dev / n) + 1) - sum(log(w[k])) + 2 }
## ---- A: zero weights must be equivalent to deleting the cases (exact identity of the objective) ----------------------
d <- sleepstudy; wz <- ifelse(d$Days == 9, 0, 1)
mz <- try(fitg(d, wz), silent = TRUE); md <- fitg(d[wz > 0, ], rep(1, sum(wz > 0)))
pz <- if (inherits(mz, "try-error")) { cat("zero-weight fit error:", mz); rep(NA, 6) } else pars(mz)
print(rbind(zero_weights = pz, cases_deleted = pars(md)), digits = 10)
aA <- if (inherits(mz, "try-error")) NA else c(lme4 = mz@resp$aic(), reference = aicRef(mz@resp$y, mz@resp$mu, mz@resp$weights))
print(aA, digits = 15)
okA <- c(aic_exact = isTRUE(abs(aA[[1]] - aA[[2]]) < 1e-9 * abs(aA[[2]])),
         deletion = all(is.finite(pz)) && max(abs((pz - pars(md)) / pars(md))) < 1e-6)
print(okA); if (!all(okA)) st <- st + 1L
## ---- B: common rescaling w -> c w. var_i = phi/w_i, so the same model has phi' = c phi; u ~ N(0, I) and b = Lambda(theta) u
##      do not involve phi, so theta' = theta, beta' = beta, sigma' = sqrt(c) sigma, logLik unchanged, deviance (= sum w r^2) times c (exact). --------
w <- 1 + (d$Days %% 3); cc <- 10
m1 <- fitg(d, w); mc <- fitg(d, cc * w)
p1 <- pars(m1); pc <- pars(mc); ex <- p1; ex["sigma"] <- sqrt(cc) * p1["sigma"]; ex["dev"] <- cc * p1["dev"]   # deviance = sum w (y - mu)^2 scales by c
print(rbind(w = p1, c_w = pc, expected_c_w = ex), digits = 10)
n_pos <- sum(w > 0); qEff <- ncol(model.matrix(m1)) + nlevels(d$Subject) - 1   # rank of [X, Z]
phiRef <- c(sum(m1@resp$wtres^2) / (n_pos - qEff))                              # wtres^2 = w (y - mu)^2
cat(sprintf("phi(lme4) = %.12g, moment reference dev/(n+ - qEff) = %.12g\n", sigma(m1)^2, phiRef))
## DEFAULT controls: the damped phi iteration (maxPhiIter = 100, step 0.1 in log phi, start phi = 1) stops before
## convergence when |log phi| is large, so invariance holds only to that truncation (observed ~1e-4); the defect is O(1).
okB <- c(default_scale_invariance_1e3 = max(abs((pc - ex) / ex)) < 1e-3, default_phi_moment_1e3 = abs(sigma(m1)^2 / phiRef - 1) < 1e-3)
## Converged phi iteration: exact identities to optimizer tolerance
ctl <- glmerControl(maxPhiIter = 5000L)
m1x <- fitg(d, w, ctl); mcx <- fitg(d, cc * w, ctl); p1x <- pars(m1x); pcx <- pars(mcx); exx <- p1x; exx["sigma"] <- sqrt(cc) * p1x["sigma"]; exx["dev"] <- cc * p1x["dev"]
phiRefx <- c(sum(m1x@resp$wtres^2) / (n_pos - qEff))
print(rbind(w_conv = p1x, c_w_conv = pcx, expected = exx), digits = 10)
cat(sprintf("converged: phi(lme4) = %.12g, reference = %.12g\n", sigma(m1x)^2, phiRefx))
okB <- c(okB, conv_scale_invariance_1e7 = max(abs((pcx - exx) / exx)) < 1e-7, conv_phi_moment_1e8 = abs(sigma(m1x)^2 / phiRefx - 1) < 1e-8)
print(okB); if (!all(okB)) st <- st + 2L
cat("status", st, "\n"); quit(status = st)
