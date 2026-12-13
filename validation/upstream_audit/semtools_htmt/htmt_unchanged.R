## Valid correlation inputs: patched output must be identical to unpatched output.
## Usage: Rscript htmt_unchanged.R <unpatched_lib> <patched_lib>
a <- commandArgs(TRUE); suppressMessages(library(lavaan))
v <- paste0("x", 1:6)
R1 <- cov2cor(cov(HolzingerSwineford1939[, paste0("x", 1:9)]))[1:6, 1:6]; dimnames(R1) <- list(v, v)
R2 <- R1; R2[1, 2] <- R2[2, 1] <- -R2[1, 2]
mod <- "A =~ x1 + x2 + x3 \n B =~ x4 + x5 + x6"
run <- function(lib) { library(semTools, lib.loc = lib); on.exit(detach("package:semTools", unload = TRUE))
  lapply(list(R1, R2), function(M) list(htmt(mod, sample.cov = M), htmt(mod, sample.cov = M, absolute = FALSE),
                                         htmt(mod, sample.cov = M, htmt2 = TRUE))) }
u <- run(a[1]); p <- run(a[2]); print(p[[1]][[1]])
stopifnot(identical(u, p)); cat("identical: TRUE\n")
## scale invariance of patched HTMT and HTMT2 for arbitrary positive SDs
library(semTools, lib.loc = a[2]); D <- diag(c(1, 3, .2, 1, 7, .5))
S <- D %*% R1 %*% D; dimnames(S) <- dimnames(R1)
stopifnot(all.equal(htmt(mod, sample.cov = S), htmt(mod, sample.cov = R1), tolerance = 1e-12),
          all.equal(htmt(mod, sample.cov = S, htmt2 = TRUE), htmt(mod, sample.cov = R1, htmt2 = TRUE), tolerance = 1e-12))
cat("scale invariant: TRUE\n")
