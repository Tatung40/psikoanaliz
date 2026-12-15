## Protocol C: independent exact REML objective (base R + Matrix) at the Python and glmmTMB points.
suppressMessages({library(Matrix); library(jsonlite)}); D <- "validation/gtheory_mvreml"
P <- fromJSON(file.path(D, "python_results.json")); R <- fromJSON(file.path(D, "r_results.json")); out <- list()
reml <- function(d, Sp, Si, Se) {
  K <- nlevels(d$dim); k <- as.integer(d$dim); p <- as.integer(factor(d$person)); i <- as.integer(factor(d$item))
  e <- as.integer(factor(paste(d$person, d$item))); n <- nrow(d)
  Zp <- sparseMatrix(seq_len(n), (p - 1) * K + k, x = 1); Zi <- sparseMatrix(seq_len(n), (i - 1) * K + k, x = 1)
  Ze <- sparseMatrix(seq_len(n), (e - 1) * K + k, x = 1)
  V <- Zp %*% kronecker(Diagonal(max(p)), Sp) %*% t(Zp) + Zi %*% kronecker(Diagonal(max(i)), Si) %*% t(Zi) +
       Ze %*% kronecker(Diagonal(max(e)), Se) %*% t(Ze)
  V <- as.matrix(V); L <- chol(V); X <- model.matrix(~ 0 + dim, d)
  Vi_X <- backsolve(L, backsolve(L, X, transpose = TRUE)); Vi_y <- backsolve(L, backsolve(L, d$y, transpose = TRUE))
  XVX <- crossprod(X, Vi_X); b <- solve(XVX, crossprod(X, Vi_y))
  m2 <- (n - K) * log(2 * pi) + 2 * sum(log(diag(L))) + as.numeric(determinant(XVX)$modulus) + sum(d$y * Vi_y) - sum(crossprod(X, Vi_y) * b)
  -m2 / 2 }
for (nm in c("F1", "F2")) {
  d <- read.csv(file.path(D, paste0(nm, ".csv"))); d$dim <- factor(d$dim, levels = unique(d$dim)); K <- nlevels(d$dim)
  t0 <- proc.time()[["elapsed"]]
  lp <- reml(d, as.matrix(P[[nm]]$universe), as.matrix(P[[nm]]$item), as.matrix(P[[nm]]$residual))
  lr <- reml(d, as.matrix(R[[nm]]$universe), as.matrix(R[[nm]]$item), as.matrix(R[[nm]]$residual) + R[[nm]]$sigma_residual_fixed^2 * diag(K))
  g <- c(objective_identity = abs(lp - P[[nm]]$reml_loglik) <= 1e-6, python_point_is_higher = lp >= lr - 1e-9)
  out[[nm]] <- list(exact_logLik_python_point = lp, exact_logLik_R_point = lr, python_reported = P[[nm]]$reml_loglik,
                    identity_gap = lp - P[[nm]]$reml_loglik, python_minus_R = lp - lr, gates = as.list(g), passed = all(g),
                    elapsed_seconds = proc.time()[["elapsed"]] - t0)
  cat(nm, "exact(Py)", format(lp, digits = 15), "exact(R)", format(lr, digits = 15), "identity gap", lp - P[[nm]]$reml_loglik, "Py-R", lp - lr, "passed", all(g), "\n") }
write_json(out, file.path(D, "exact_objective_results.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
