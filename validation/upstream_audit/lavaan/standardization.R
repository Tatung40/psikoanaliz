a<-commandArgs(TRUE);library(lavaan,lib.loc=a[1]);d<-HolzingerSwineford1939
m<-'f =~ x1+a*x2+a*x3+x4'
x<-cfa(m,data=d,estimator='MLR');d$x4<-2*d$x4+3;y<-cfa(m,data=d,estimator='MLR')
sx<-standardizedSolution(x);sy<-standardizedSolution(y)
stopifnot(max(abs(sx$est.std-sy$est.std))<1e-5,max(abs(sx$se-sy$se))<1e-5,max(abs(sx$ci.lower-sy$ci.lower))<1e-5,max(abs(sx$ci.upper-sy$ci.upper))<1e-5)
cat('equality-constrained standardized estimates, SEs, CIs under variable rescaling PASS\n')
