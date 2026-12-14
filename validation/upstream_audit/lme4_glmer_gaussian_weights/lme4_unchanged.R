## Outputs outside Gaussian glmer with zero or non-unit weights must be identical() between unpatched and patched.
## Usage: Rscript lme4_unchanged.R <unpatched_lib> <patched_lib>
a <- commandArgs(TRUE)
run <- function(lib) { suppressMessages(library(lme4, lib.loc = lib)); on.exit(detach("package:lme4", unload = TRUE))
  g <- function(m) list(fixef(m), getME(m, "theta"), sigma(m), logLik(m), deviance(m), vcov(m), ranef(m))
  q <- function(e) suppressWarnings(e); s <- sleepstudy; s$w <- 1 + (s$Days %% 3)
  list(gauss_unit = g(q(glmer(Reaction ~ Days + (1 | Subject), s, family = gaussian(link = "log")))),
       gamma_unit = g(q(glmer(Reaction ~ Days + (1 | Subject), s, family = Gamma(link = "log")))),
       gamma_w    = g(q(glmer(Reaction ~ Days + (1 | Subject), s, family = Gamma(link = "log"), weights = w))),
       invgauss_w = g(q(glmer(Reaction ~ Days + (1 | Subject), s, family = inverse.gaussian(link = "log"), weights = w))),
       binomial   = g(q(glmer(cbind(incidence, size - incidence) ~ period + (1 | herd), cbpp, family = binomial))),
       lmer_w     = g(lmer(Reaction ~ Days + (Days | Subject), s, weights = w)),
       lmer_ml    = g(lmer(Reaction ~ Days + (Days | Subject), s, REML = FALSE))) }
u <- run(a[1]); p <- run(a[2]); r <- sapply(names(u), function(n) identical(u[[n]], p[[n]])); print(r)
stopifnot(all(r)); cat("identical: TRUE\n")
