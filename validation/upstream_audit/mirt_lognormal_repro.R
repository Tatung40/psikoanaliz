# Minimal reproducer: actual mirt:::DerivativePriors lognormal Hessian (mirt 1.48 CRAN; same code at GitHub master f134f60).
library(mirt);library(numDeriv)
setClass("P",representation(prior.type="integer",par="numeric",prior_1="numeric",prior_2="numeric"))
mu<-0;s<-.5;v<-2.3
r<-mirt:::DerivativePriors(new("P",prior.type=2L,par=v,prior_1=mu,prior_2=s),grad=0,hess=matrix(0,1,1))
num<-as.numeric(hessian(function(z)dlnorm(z,mu,s,log=TRUE),v))
correct<-(log(v)-mu-1)/(v^2*s^2)+1/v^2
print(c(package=r$hess[1,1],numDeriv=num,correct=correct))  # package -1.19691, numDeriv/correct 0.06269
stopifnot(abs(r$hess[1,1]-num)<1e-6)  # fails
