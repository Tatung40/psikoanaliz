# Independent crossed random intercept model, same scaling as reference.R
suppressPackageStartupMessages(library(lme4))
stopifnot(packageVersion("lme4")=="2.1-0")
args <- commandArgs(TRUE)
d <- read.csv(args[1])
d[1:4] <- lapply(d[1:4],factor)
s <- sd(d$score)
d$score <- as.numeric(scale(d$score))
sets <- unlist(lapply(1:4, function(j) combn(names(d)[1:4],j,paste,collapse=":")))
f <- as.formula(paste("score ~ 1 +",paste(sprintf("(1|%s)",sets),collapse="+")))
one <- function(optimizer, initial) {
  ctrl <- if(optimizer=="nloptwrap") list(xtol_abs=1e-10,ftol_abs=1e-14,maxeval=5000) else list(maxfun=100000)
  m <- lmer(f,d,REML=TRUE,start=if(initial>0) rep(initial,15) else NULL,
            control=lmerControl(optimizer=optimizer,optCtrl=ctrl,calc.derivs=TRUE))
  v <- as.data.frame(VarCorr(m))
  data.frame(optimizer,start=initial,loglik=as.numeric(logLik(m))-287*log(s),
             code=m@optinfo$conv$opt,messages=paste(m@optinfo$conv$lme4$messages,collapse=" "),
             term=v$grp,variance=v$vcov*s^2)
}
write.csv(rbind(one("nloptwrap",0),one("nloptwrap",.25),one("bobyqa",1)),args[2],row.names=FALSE)
