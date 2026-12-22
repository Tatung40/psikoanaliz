# Pure survival-function/Holm arithmetic. No response generation or model fitting.
stopifnot(getRversion() == '4.6.1', as.character(packageVersion('mirt')) == '1.48')
out <- commandArgs(trailingOnly=TRUE)[1]
x <- read.csv(file.path(out,'python.csv'), check.names=FALSE)
x$p_R <- mapply(function(LR,d,model) {
  m <- switch(model, '3PL'=12, '4PL'=24, stop('model'))
  .5*pchisq(LR,d+m-1,lower.tail=FALSE)+.5*pchisq(LR,d+m,lower.tail=FALSE)
}, x$LR_python, x$df, x$Model)
x$Holm_R <- NA_real_
keys <- interaction(x$Model,x$Contrast,x$Family,drop=TRUE)
for (key in levels(keys)) {
  ix <- which(keys==key); M <- if (x$Contrast[ix[1]]=='Omnibus') 2L else 6L
  x$Holm_R[ix] <- p.adjust(x$p_R[ix],method='holm',n=M)
}
# Explicit missing-member checks: retain planned roster, NA public values.
stopifnot(identical(p.adjust(c(.03,NA_real_),'holm',n=2),c(.06,NA_real_)))
stopifnot(max(abs(p.adjust(c(.01,.04,NA_real_),'holm',n=6)[1:2]-c(.06,.2))) < 1e-15)
k <- read.csv(file.path(out,'critical_python.csv'))
k$LR_R <- mapply(function(model,d,alpha) {
  m <- switch(model,'3PL'=12,'4PL'=24)
  uniroot(function(v) .5*pchisq(v,d+m-1,lower.tail=FALSE)+.5*pchisq(v,d+m,lower.tail=FALSE)-alpha,
          c(0,200),tol=1e-12)$root
}, k$Model,k$df,k$alpha)
options(digits=17)
write.csv(x,file.path(out,'r.csv'),row.names=FALSE)
write.csv(k,file.path(out,'critical_r.csv'),row.names=FALSE)
stopifnot(max(abs(x$p-x$p_R))<=1e-12, max(abs(x$Holm-x$Holm_R))<=1e-12)
cat('R 4.6.1 / mirt 1.48 arithmetic only: 48 rows; fixed-family Holm; PASS\n')
