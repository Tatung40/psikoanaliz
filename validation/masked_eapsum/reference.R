# Base R only. Exhaustive enumeration of every response pattern (no convolution) and composite Gauss-Legendre quadrature.
# Usage: Rscript reference.R FIXTURE.csv REFERENCE.csv
a<-commandArgs(TRUE);f<-read.csv(a[1]);out<-list()
prob<-function(model,s,b,t){
 u<-outer(t,b,function(x,y)s*(x-y))
 if(model=="GRM"){
  up<-cbind(1,plogis(u),0);lo<-cbind(0,plogis(-u),1)           # P(X>=k), P(X<k)
  p<-up[,-ncol(up)]-up[,-1];q<-lo[,-1]-lo[,-ncol(lo)]
  ifelse(up[,-ncol(up)]<.5,p,q)                                 # subtract in the smaller tail
 }else{e<-cbind(0,t(apply(u,1,cumsum)));e<-exp(e-apply(e,1,max));e/rowSums(e)}}
eg<-eigen({k<-1:19;b<-k/sqrt(4*k^2-1);A<-matrix(0,20,20);A[cbind(k,k+1)]<-b;A[cbind(k+1,k)]<-b;A},symmetric=TRUE)
rule<-function(width){lo<-seq(-14,14-width,width);list(t=c(outer(eg$values*width/2,lo+width/2,"+")),h=rep(eg$vectors[1,]^2*width,length(lo)))}
post<-function(P,mask,t,h){
 obs<-which(mask);pat<-as.matrix(expand.grid(rep(list(0:3),length(obs))));L<-matrix(1,length(t),nrow(pat))
 for(i in seq_along(obs))L<-L*P[[obs[i]]][,pat[,i]+1]
 s<-rowSums(pat);W<-L*dnorm(t)*h
 do.call(rbind,lapply(0:max(s),function(v){w<-rowSums(W[,s==v,drop=FALSE]);m<-sum(w);e<-sum(w*t)/m
  c(total=v,theta=e,SD=sqrt(sum(w*(t-e)^2)/m),mass=m)}))}
worst<-0
for(id in unique(paste(f$fixture,f$model))){
 g<-f[paste(f$fixture,f$model)==id,];J<-nrow(g)
 grid<-lapply(c(.5,.25),rule)
 P<-lapply(grid,function(q)lapply(1:J,function(j)prob(g$model[1],g$a[j],unlist(g[j,c("b1","b2","b3")]),q$t)))
 for(m in 1:(2^J-1)){
  mask<-bitwAnd(m,2^(0:(J-1)))>0
  r<-lapply(1:2,function(i)post(P[[i]],mask,grid[[i]]$t,grid[[i]]$h))
  worst<-max(worst,abs(r[[1]][,2:3]-r[[2]][,2:3]))
  out[[length(out)+1]]<-data.frame(fixture=g$fixture[1],model=g$model[1],mask=m,r[[2]])
 }}
stopifnot(worst<1e-10)
out<-do.call(rbind,out);for(k in c("theta","SD","mass"))out[[k]]<-formatC(out[[k]],digits=15,format="g")
write.csv(out,a[2],row.names=FALSE,quote=FALSE);cat("rows",nrow(out),"quadrature_change",worst,R.version.string,"\n")
