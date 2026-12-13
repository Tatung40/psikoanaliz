## psychmeta correct_r_uvdrr(): rtyi must be rxyi/sqrt(rxxi) ("corrected for measurement error in X only").
## Usage: Rscript uvdrr_regression.R <lib>   (exit 1 = defect present)
.libPaths(c(commandArgs(TRUE)[1], .libPaths())); suppressMessages(library(psychmeta))
cr <- function(...) suppressWarnings(correct_r(...)$correlations)
x <- cr("uvdrr_x", rxyi = .3, ux = 1, rxx = .9, ryy = .4)
y <- cr("uvdrr_y", rxyi = .3, uy = 1, rxx = .9, ryy = .4)
z <- cr("uvdrr_x", rxyi = .3, ux = .7, rxx = .9, ryy = .4)
cat("psychmeta", format(packageVersion("psychmeta")), "\n"); print(rbind(x = unlist(x), y = unlist(y), x_ux.7 = unlist(z)), digits = 7)
chk <- c(
  x_rtyi      = abs(x$rtyi - .3 / sqrt(.9)) < 1e-12,      # .316228, X-only correction
  x_rxpi      = abs(x$rxpi - .3 / sqrt(.4)) < 1e-12,      # .474342, Y-only correction
  x_ux1_ident = abs(x$rtyi - x$rtya) < 1e-12 && abs(x$rxpi - x$rxpa) < 1e-12 && abs(x$rtpi - x$rtpa) < 1e-12,
  y_rtyi      = abs(y$rtyi - .3 / sqrt(.9)) < 1e-12,
  y_rxpi      = abs(y$rxpi - .3 / sqrt(.4)) < 1e-12,
  y_ux1_ident = abs(y$rtyi - y$rtya) < 1e-12 && abs(y$rxpi - y$rxpa) < 1e-12,
  x_ux.7_rtyi = abs(z$rtyi - .3 / sqrt(.9)) < 1e-12,      # rxx is incumbent (rxx_restricted = TRUE)
  rtpi_consistent = abs(x$rtpi - x$rtyi / sqrt(.4)) < 1e-12)
print(chk); if (!all(chk)) quit(status = 1)
## Defect B: uvdrr_y/uvirr_y with n (list output) are not relabeled (R/correct_r.R l.447-450).
v <- function(f) sapply(suppressWarnings(correct_r(f, rxyi = .3, uy = 1, rxx = .9, ryy = .4, n = 100))$correlations, function(z) z$value)
B <- sapply(c("uvdrr_y", "uvirr_y"), function(f) { o <- v(f); abs(o["rxpi"] - .3 / sqrt(.4)) < 1e-12 && abs(o["rtyi"] - .3 / sqrt(.9)) < 1e-12 && abs(o["rtya"] - .3 / sqrt(.9)) < 1e-12 })
print(B); if (!all(B)) quit(status = 2)
