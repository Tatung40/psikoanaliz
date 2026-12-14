## Default and other covariance/profile outputs identical() between unpatched and patched. Usage: Rscript ordinal_unchanged.R <unpatched> <patched>
a <- commandArgs(TRUE)
run <- function(lib) { library(ordinal, lib.loc = lib); on.exit(detach("package:ordinal", unload = TRUE))
  fs <- list(clm(rating ~ temp + contact, data = wine), clm(rating ~ temp, scale = ~ contact + temp, data = wine),
             clm(rating ~ temp + contact, data = wine, threshold = "equidistant"), clm(rating ~ temp, nominal = ~ contact, data = wine),
             clm(factor(c(rep("a", 7), rep("b", 13))) ~ 1))
  list(vc = lapply(fs, vcov), vcm = lapply(fs[1:4], function(f) lapply(c("Cholesky", "svd", "eigen", "qr"), function(m) vcov(f, method = m))),
       se = lapply(fs, function(f) coef(summary(f))), ci = suppressWarnings(lapply(fs[1:3], confint)),
       mm = clmm(rating ~ temp + (1 | judge), data = wine)$vcov) }
u <- run(a[1]); p <- run(a[2]); r <- sapply(names(u), function(n) identical(u[[n]], p[[n]])); print(r)
if (!r[["vcm"]]) print(all.equal(u$vcm, p$vcm, tolerance = 0))
