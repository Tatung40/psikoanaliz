library(lavaan)
x=read.csv('main/tests/data/test11.csv')
m='a=~V1+V2+V3+V4;b=~V5+V6+V7+V8'
a=cfa(m,x,std.lv=TRUE,meanstructure=TRUE,information="expected")
write.table(lavPredict(a,method='Bartlett'),'bart',row.names=F,col.names=F)
b=cfa(paste(m,'a~~0.2*b',sep='\n'),x,std.lv=T,meanstructure=T)
print(fitMeasures(b,c('logl','npar','aic','bic')))
for(n in c("test07","test07_gamma")){
 f=function(rot)as.matrix(read.csv(paste0("main/tests/expected/",n,"/loading_uls_",rot,"_2_",n,".csv"),row.names=1))
 L=f('none')
 if(n=='test07'){
  a=GPArotation::cfT(L,kappa=1/23)
  cat("fixture vs k=0",max(abs(f('equamax')-GPArotation::cfT(L,kappa=0)$loadings)),"\n")
 }else{
  a=GPArotation::oblimin(L,gam=.5)
  cat("fixture vs no rotation",max(abs(f("oblimin")-L)),"\n")
 }
 print(a$convergence)
 write.table(a$loadings,n,row.names=F,col.names=F)
}
stopifnot(lavInspect(b,'converged'),lavInspect(b,'post.check'),fitMeasures(b,'npar')==24)
