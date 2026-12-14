args<-commandArgs(TRUE);case<-args[1];est<-args[2]
x<-as.matrix(read.csv('/tmp/x.csv',header=FALSE));grid<-as.matrix(read.csv('/tmp/quadrature.csv',header=FALSE));v<-scan('/tmp/v.csv',quiet=TRUE)
J<-ncol(x)
prior<-function(v){
 if(est=="ML")return(0)
 if(case=="1PL_fixed")return(sum(dnorm(v,0,2,log=TRUE)))
 a<-if(case=="1PL_common")rep(v[1],J)else v[1:J]
 sum(dlnorm(a,0,.5,log=TRUE))
}
fun<-function(v){
 if(case=="1PL_fixed"){a<-rep(1,J);b<-v}
 else if(case=="1PL_common"){a<-rep(v[1],J);b<-v[-1]}
 else{a<-v[1:J];b<-v[J+1:J]}
 c<-if(case=="4PL")v[2*J+1:J]else rep(0,J);d<-if(case=="4PL")v[3*J+1:J]else rep(1,J)
 prob<-sweep(plogis(outer(grid[,1],a)-rep(a*b,each=nrow(grid))),2,d-c,"*")
 prob<-sweep(prob,2,c,"+")
 ll<-sum(apply(x,1,function(row){
   use<-which(!is.na(row));logp<-log(grid[,2])
   for(j in use) logp<-logp+if(row[j]==1)log(prob[,j])else log1p(-prob[,j])
   m<-max(logp);m+log(sum(exp(logp-m)))
 }))
 ll+prior(v)
}
write.table(-numDeriv::hessian(fun,v),'/tmp/H.csv',row.names=FALSE,col.names=FALSE,sep=',')
writeLines(sprintf('%.17g',prior(v)),'/tmp/prior.txt')
