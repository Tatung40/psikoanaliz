## Outputs outside the three defects must be identical() between unpatched and patched. Usage: Rscript mice_unchanged.R <unpatched> <patched>
a <- commandArgs(TRUE)
run <- function(lib) { library(mice, lib.loc = lib); on.exit(detach("package:mice", unload = TRUE))
  imp <- mice(nhanes2, m = 5, seed = 123, printFlag = FALSE)
  f1 <- with(imp, lm(chl ~ age + bmi)); f0 <- with(imp, lm(chl ~ age))
  fw1 <- with(imp, lm(chl ~ age + bmi, weights = rep(1:5, 5))); fw0 <- with(imp, lm(chl ~ age, weights = rep(1:5, 5)))
  g1 <- with(imp, glm(hyp ~ age + bmi, family = binomial)); g0 <- with(imp, glm(hyp ~ age, family = binomial))
  gg1 <- with(imp, glm(chl ~ age + bmi, family = gaussian)); gg0 <- with(imp, glm(chl ~ age, family = gaussian))
  tbl <- summary(f1, type = "tidy"); tbl$df.residual <- 20
  strip <- function(x) { x$call <- NULL; x }
  list(pool = lapply(list(f1, g1, gg1), function(f) strip(pool(f))$pooled), pool_dfcom = strip(pool(f1, dfcom = 15))$pooled,
       summ = summary(pool(f1), conf.int = TRUE), ptab = pool.table(tbl), ptab_nodf = pool.table(tbl[, 1:6], dfcom = 30),
       r2 = pool.r.squared(f1), ar2 = pool.r.squared(f1, adjusted = TRUE),
       D3 = lapply(list(D3(f1, f0), D3(fw1, fw0), D3(g1, g0), D3(gg1, gg0)), function(x) x$result),
       D1 = D1(f1, f0)$result, D2 = D2(f1, f0)$result) }
u <- run(a[1]); p <- run(a[2]); print(sapply(names(u), function(n) identical(u[[n]], p[[n]])))
for (n in names(u)) if (!identical(u[[n]], p[[n]])) { cat(n, ":\n"); print(all.equal(u[[n]], p[[n]], tolerance = 0)) }
stopifnot(identical(u, p)); cat("identical: TRUE\n")
