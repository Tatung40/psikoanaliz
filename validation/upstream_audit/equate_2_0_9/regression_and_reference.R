run <- function(lib) {
  source_path <- Sys.getenv(if (lib == "/tmp/libO") "EQUATE_SOURCE_ORIGINAL" else "EQUATE_SOURCE_PATCHED")
  if (nzchar(source_path)) {
    invisible(lapply(list.files(file.path(source_path, "R"), full.names = TRUE), source, local = .GlobalEnv))
    cblse_call <- get("cblse", envir = .GlobalEnv)
  } else {
    library(equate, lib.loc = lib)
    on.exit(detach("package:equate", unload = TRUE))
    cblse_call <- getFromNamespace("cblse", "equate")
  }
  set.seed(5); n <- 400; a <- sample(0:10, n, TRUE); b <- pmin(20, a + sample(0:10, n, TRUE)); c <- pmin(15, b %/% 2 + sample(0:5, n, TRUE))
  ft <- freqtab(data.frame(a, b, c), scales = list(0:10, 0:20, 0:15))
  raw <- cov(cbind(a, b, c))
  chk <- list(default = max(abs(cov.freqtab(ft) - raw)),
              m21 = max(abs(cov.freqtab(ft, c(2, 1)) - raw[c(2, 1), c(2, 1)])),
              m2 = max(abs(cov.freqtab(ft, 2) - raw[2, 2])),
              m31 = max(abs(cov.freqtab(ft, c(3, 1)) - raw[c(3, 1), c(3, 1)])),
              m23 = max(abs(cov.freqtab(ft, c(2, 3)) - raw[2:3, 2:3])))
  # cblse: counterexample var 4, rho 0, z 0, n1 = n2 = 50 (N = 100) via the internal function on constructed freqtabs
  cb <- function(n1, n2, seed) { set.seed(seed); x1 <- sample(0:20, n1, TRUE); y1 <- sample(0:20, n1, TRUE); x2 <- sample(0:20, n2, TRUE); y2 <- sample(0:20, n2, TRUE)
    list(x = freqtab(data.frame(x1, y1), scales = list(0:20, 0:20)), y = freqtab(data.frame(x2, y2), scales = list(0:20, 0:20))) }
  d <- cb(300, 100, 7); se <- cblse_call(d$x, d$y)
  list(cov = chk, cblse_head = head(se, 3))
}
O <- run("/tmp/libO"); P <- run("/tmp/libP")
## Assumptions: independent groups with identical bivariate-normal population moments.
## No order effects alone is insufficient. This is not a heterogenous-group correction.
## independent reference: normal-theory delta method of the ACTUAL CB estimator (pooled moments = average of two groups)
ref <- function(vx, vy, rho, mx, x, n1, n2) {
  cxy <- rho * sqrt(vx * vy); S <- matrix(c(vx, cxy, cxy, vy), 2)
  C <- matrix(0, 4, 4); C[1:2, 1:2] <- S; C[3, 3] <- 2 * vx^2; C[4, 4] <- 2 * vy^2; C[3, 4] <- C[4, 3] <- 2 * cxy^2   # per-person cov of (mx, my, vx, vy)
  V <- C * (1/n1 + 1/n2) / 4
  g <- c(-sqrt(vy / vx), 1, -0.5 * sqrt(vy) * (x - mx) / vx^1.5, 0.5 * (x - mx) / sqrt(vx * vy))   # d e(x) / d(mx, my, vx, vy)
  sqrt(drop(g %*% V %*% g)) }
closed <- function(vx, vy, rho, mx, x, n1, n2) { z <- (x - mx) / sqrt(vx); sqrt(vy * (1 - rho) * (z^2 * (1 + rho) + 2) / (4 / (1/n1 + 1/n2))) }
upstream <- function(vx, vy, rho, mx, x, n1, n2) { z <- (x - mx) / sqrt(vx); vy^2 * (1 - rho) * ((z^2 * (1 + rho) + 2) / (n1 + n2)) }
cases <- expand.grid(vx = c(4, 9), vy = c(4, 2.5), rho = c(0, .5, .9), x = c(0, 3), n1 = c(50, 300), n2 = c(50, 100))
cases$ref <- mapply(ref, cases$vx, cases$vy, cases$rho, 0, cases$x, cases$n1, cases$n2)
cases$closed <- mapply(closed, cases$vx, cases$vy, cases$rho, 0, cases$x, cases$n1, cases$n2)
cases$upstream <- mapply(upstream, cases$vx, cases$vy, cases$rho, 0, cases$x, cases$n1, cases$n2)
cat("counterexample (var 4, rho 0, z 0, n 50+50): upstream", upstream(4, 4, 0, 0, 0, 50, 50), " closed", closed(4, 4, 0, 0, 0, 50, 50), " reference", ref(4, 4, 0, 0, 0, 50, 50), "\n")
cat("closed-form vs delta-method reference, max abs diff over", nrow(cases), "cases:", max(abs(cases$closed - cases$ref)), "\n")
cat("upstream vs reference, max abs diff:", max(abs(cases$upstream - cases$ref)), "\n")
cat("cov.freqtab original:", unlist(O$cov), "\n"); cat("cov.freqtab patched :", unlist(P$cov), "\n")
cat("cblse unequal 300/100 original:", O$cblse_head, "\n"); cat("cblse unequal 300/100 patched :", P$cblse_head, "\n")
stopifnot(
  abs(upstream(4, 4, 0, 0, 0, 50, 50) - 0.32) < 1e-14,
  abs(closed(4, 4, 0, 0, 0, 50, 50) - sqrt(0.08)) < 1e-14,
  nrow(cases) == 96L,
  max(abs(cases$closed - cases$ref)) < 1e-12,
  max(abs(cases$upstream - cases$ref)) > 0.1,
  O$cov$default == 0,
  all(unlist(O$cov[-1]) > 1),
  all(unlist(P$cov) == 0),
  max(abs(O$cblse_head - c(16.42692, 14.6004, 12.96217))) < 1e-5,
  max(abs(P$cblse_head - c(0.764221, 0.7204821, 0.6788592))) < 1e-6
)
cat("All targeted stopifnot assertions passed.\n")
