# Independent direct lme4 calculation on the standardised model, no bridge.
suppressPackageStartupMessages(library(lme4))
stopifnot(packageVersion("lme4") == "2.1-0")
args <- commandArgs(TRUE)
d <- read.csv(args[1])
unit <- unique(d$unit)
fit <- lmer(y ~ 1 + (1|p) + (1|i), d, REML=TRUE,
            control=lmerControl(optimizer="bobyqa", optCtrl=list(maxfun=100000)))
ml <- refitML(fit)
stopifnot(!isSingular(fit), !isSingular(ml), !isREML(ml))
v <- as.data.frame(VarCorr(ml))
print(ml@optinfo$conv)
print(ml@optinfo$derivs)
profile <- profile(fit, which="theta_", signames=FALSE)
out <- do.call(rbind, lapply(c(.9,.95,.99), function(level) {
    ci <- confint(profile, level=level)
    stopifnot(identical(rownames(ci),c("sd_(Intercept)|p","sd_(Intercept)|i","sigma")))
    data.frame(level=level, source=c("p","i","p:i"), ml=v$vcov*unit,
               lower=ci[,1]^2*unit, upper=ci[,2]^2*unit)
}))
print(out)
write.csv(out, args[2], row.names=FALSE)
