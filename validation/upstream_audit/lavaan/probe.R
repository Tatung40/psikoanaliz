library(lavaan)
S<-diag(3);S[1,3]<-S[3,1]<-.2;dimnames(S)<-list(c('x','y','z'),c('x','y','z'))
G<-diag(c(5,2,1,5,1,2));G[1,4]<-G[4,1]<-1
stopifnot(min(eigen(G,symmetric=TRUE)$values)>0)
f<-sem('x ~~ y; x ~~ x; y ~~ y; z ~~ z',sample.cov=S,sample.nobs=200,NACOV=G,test='satorra.bentler',sample.cov.rescale=FALSE)
print(lavInspect(f,'test'));print(f@baseline$test);print(fitMeasures(f,c('cfi','cfi.robust','tli','tli.robust')))
