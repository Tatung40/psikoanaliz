# Mathematical reproducer for R mirt 1.48; no item fitting, scoring or simulation.
# Pinned source: philchalmers/mirt v1.48 R/utils.R::DerivativePriors and src/dpars.cpp::d_priors.
# This isolated scalar calculation is not a replacement estimator or package covariance.
suppressPackageStartupMessages(library(numDeriv))
mu<-0;sigma<-.5;v<-c(.2,.5,.927815519001692,1,1.64368566652517,2,4)
f<-function(x)stats::dlnorm(x,meanlog=mu,sdlog=sigma,log=TRUE)
g<-function(x)-(log(x)-mu)/(x*sigma^2)-1/x
correct<-function(x)(log(x)-mu-1)/(x^2*sigma^2)+1/x^2
source_formula<-function(x)1/x^2-1/(x^2*sigma^2)-(log(x)-mu)/(x^2*sigma^2)
numeric_h<-vapply(v,function(x)as.numeric(numDeriv::hessian(f,x)),0.)
out<-data.frame(v=v,numeric=numeric_h,correct=correct(v),mirt_1_48_source_formula=source_formula(v))
print(out,digits=15)
stopifnot(all(abs(out$correct-out$numeric)<=1e-6+1e-7*abs(out$numeric)))
stopifnot(max(abs(out$mirt_1_48_source_formula-out$numeric))>1e-3)
# Actual package-function calls at multiple(mu,sigma,v) are in PRIOR_AUDIT.json.
# Gradient is correct; differentiating it gives the +log(x)-mu Hessian term.
# No maintainer communication has been sent.
