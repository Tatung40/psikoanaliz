## Protocol B: evaluate R's exact REML objective/AD gradient at Python and R points (no re-optimization of the comparison).
suppressMessages({library(glmmTMB); library(jsonlite)}); D <- "validation/gtheory_mvreml"
P <- fromJSON(file.path(D, "python_results.json")); out <- list()
theta_of <- function(S) { s <- sqrt(diag(S)); c(log(s), put_cor(cov2cor(S))) }
for (nm in c("F1", "F2")) {
  d <- read.csv(file.path(D, paste0(nm, ".csv"))); d$dim <- factor(d$dim, levels = unique(d$dim)); d$pi <- interaction(d$person, d$item, drop = TRUE)
  m <- glmmTMB(y ~ 0 + dim + (0 + dim | person) + (0 + dim | item) + (0 + dim | pi), data = d, REML = TRUE, dispformula = ~0,
               control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"), optCtrl = list(reltol = 1e-14, maxit = 1e5)))
  K <- nlevels(d$dim); s2 <- sigma(m)^2; th_R <- m$fit$par
  th_P <- c(theta_of(as.matrix(P[[nm]]$universe)), theta_of(as.matrix(P[[nm]]$item)), theta_of(as.matrix(P[[nm]]$residual) - s2 * diag(K)))
  f <- m$obj$fn; g <- m$obj$gr
  ## sanity: mapping reproduces R's own optimum
  map_ok <- max(abs(c(theta_of(VarCorr(m)$cond$person[, ]), theta_of(VarCorr(m)$cond$item[, ]), theta_of(VarCorr(m)$cond$pi[, ])) - th_R))
  gR <- as.vector(g(th_R)); gP <- as.vector(g(th_P)); H <- optimHess(th_P, f, g)
  step <- as.vector(solve(H, gR))
  cosine <- sum(-step * (th_P - th_R)) / sqrt(sum(step^2) * sum((th_P - th_R)^2))
  ev <- eigen(H, symmetric = TRUE, only.values = TRUE)$values
  out[[nm]] <- list(mapping_reproduces_R_theta = map_ok, logLik_R_at_R = -f(th_R), logLik_R_at_python = -f(th_P),
                    R_gradient_at_R = gR, R_gradient_at_python = gP, newton_cosine = cosine, hessian_eigen = ev,
                    hessian_condition = max(ev) / min(ev), theta_gap = th_P - th_R)
  cat(nm, "map", map_ok, "llR(R)", format(-f(th_R), digits = 15), "llR(Py)", format(-f(th_P), digits = 15),
      "max|gR(R)|", max(abs(gR)), "max|gR(Py)|", max(abs(gP)), "cos", cosine, "cond", max(ev) / min(ev), "\n") }
write_json(out, file.path(D, "stationarity_results.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
## Diagnostic only (Protocol B outcome already fixed by the gates above): smoothness of R's objective on the segment R -> Python.
diag <- list()
for (nm in c("F1", "F2")) {
  d <- read.csv(file.path(D, paste0(nm, ".csv"))); d$dim <- factor(d$dim, levels = unique(d$dim)); d$pi <- interaction(d$person, d$item, drop = TRUE)
  m <- glmmTMB(y ~ 0 + dim + (0 + dim | person) + (0 + dim | item) + (0 + dim | pi), data = d, REML = TRUE, dispformula = ~0,
               control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"), optCtrl = list(reltol = 1e-14, maxit = 1e5)))
  s <- out[[nm]]; th_R <- m$fit$par; dth <- unlist(s$theta_gap); f <- m$obj$fn
  ts <- seq(0, 1, by = .125); vals <- sapply(ts, function(t) -f(th_R + t * dth))
  quad <- sum(unlist(s$R_gradient_at_R) * -dth) + 0   # first-order predicted change in logLik from R's AD gradient
  diag[[nm]] <- list(t = ts, logLik_R_on_segment = vals, first_order_predicted_change = -sum(unlist(s$R_gradient_at_R) * dth),
                     observed_change = vals[length(vals)] - vals[1])
  cat(nm, "segment logLik - start:", format(vals - vals[1], digits = 3), "| first-order predicted", -sum(unlist(s$R_gradient_at_R) * dth), "\n") }
write_json(diag, file.path(D, "stationarity_diagnostic_segment.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
