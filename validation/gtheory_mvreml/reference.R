## Independent R references (PROTOCOL.json): glmmTMB REML and explicit-covariance PRMSE/VAR.
suppressMessages({library(glmmTMB); library(jsonlite)})
D <- "validation/gtheory_mvreml"; out <- list()
mat <- function(vc, grp, k) { S <- vc$cond[[grp]]; m <- matrix(S, k, k); dimnames(m) <- NULL; m }
explicit <- function(Sp, Se, n, w = rep(1, nrow(Sp))) {
  ## all n*K item scores of one person for a fixed form: cov = 1 1' (x) Sp + I_n (x) Se (item effects fixed for the form)
  K <- nrow(Sp); V <- kronecker(matrix(1, n, n), Sp) + kronecker(diag(n), Se)
  A <- kronecker(matrix(1 / n, 1, n), diag(K))            # K subscores = item means
  Cx <- A %*% V %*% t(A); Ct <- kronecker(matrix(1, 1, n), Sp) %*% t(A)       # cov(tau, subscores) = Sp
  s <- diag(Sp) / diag(Cx); x <- as.vector(Ct %*% w)^2 / (diag(Sp) * as.numeric(t(w) %*% Cx %*% w))
  list(PRMSE_s = s, PRMSE_x = x, VAR = s / x) }
for (nm in c("F1", "F2")) {
  d <- read.csv(file.path(D, paste0(nm, ".csv"))); d$dim <- factor(d$dim, levels = unique(d$dim)); K <- nlevels(d$dim)
  d$pi <- interaction(d$person, d$item, drop = TRUE)
  t0 <- proc.time()[["elapsed"]]
  m <- glmmTMB(y ~ 0 + dim + (0 + dim | person) + (0 + dim | item) + (0 + dim | pi), data = d, REML = TRUE,
               dispformula = ~0, control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"), optCtrl = list(reltol = 1e-14, maxit = 1e5)))
  cpu <- proc.time()[["elapsed"]] - t0; vc <- VarCorr(m)
  Sp <- mat(vc, "person", K); Si <- mat(vc, "item", K); Se <- mat(vc, "pi", K)
  out[[nm]] <- list(convergence = m$fit$convergence, pdHess = m$sdr$pdHess, reml_loglik = as.numeric(logLik(m)),
                    universe = Sp, item = Si, residual = Se, sigma_residual_fixed = sigma(m), elapsed_seconds = cpu,
                    explicit_n10 = explicit(Sp, Se, 10), version = c(glmmTMB = format(packageVersion("glmmTMB")), TMB = format(packageVersion("TMB")), R = R.version.string))
  cat(nm, "conv", m$fit$convergence, "pdHess", m$sdr$pdHess, "logLik", format(as.numeric(logLik(m)), digits = 12), "sigma", sigma(m), "\n") }
write_json(out, file.path(D, "r_results.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
