# Base R only. All 1024 patterns of five separated items under PCM and GRM (slope 1): exact MLE, MAP and maximum of
# log L + log(I)/2 inside (-6, 6), in the log domain, without a probability floor. Usage: Rscript patterns.R PATTERNS.csv
b<-outer(c(-4.5,-4.5,-4.5,4.5,4.5),c(-.5,.25,.75),"+");X<-as.matrix(expand.grid(rep(list(0:3),5)));G<-seq(-6,6,.01);out<-NULL
lse<-function(v){m<-max(v);m+log(sum(exp(v-m)))}
lp<-function(M,t)t(apply(b,1,function(d)if(M=="PCM"){e<-c(0,cumsum(t-d));e-lse(e)}else{u<-t-d
 c(plogis(-u[1],log.p=TRUE),plogis(u[1:2],log.p=TRUE)+plogis(-u[2:3],log.p=TRUE)+log(-expm1(u[2:3]-u[1:2])),plogis(u[3],log.p=TRUE))}))
sc<-function(M,t)if(M=="PCM"){p<-exp(lp(M,t));outer(-c(p%*%0:3),0:3,"+")}else t(apply(b,1,function(d){u<-t-d;c(0,plogis(-u))-c(plogis(u),0)}))
inf<-function(M,t){p<-exp(lp(M,t));if(M=="PCM")sum(p%*%(0:3)^2-(p%*%0:3)^2)else sum(1-rowSums(p^3))/3}
for(M in c("PCM","GRM")){L<-lapply(G,lp,M=M);I<-sapply(G,inf,M=M)
 for(n in 1:nrow(X)){k<-cbind(1:5,X[n,]+1);g<-function(t)sum(sc(M,t)[k]);f<-function(t)sum(lp(M,t)[k])+.5*log(inf(M,t))
  mle<-if(all(X[n,]==0)||all(X[n,]==3))NA else uniroot(g,c(-40,40),tol=1e-13)$root
  map<-uniroot(function(t)g(t)-t,c(-40,40),tol=1e-13)$root
  i<-which.max(sapply(L,function(m)sum(m[k]))+.5*log(I));wle<-if(i%in%c(1,length(G)))NA else optimize(f,G[c(i-1,i+1)],maximum=TRUE,tol=1e-10)$maximum
  out<-rbind(out,data.frame(model=M,pattern=paste(X[n,],collapse=""),mle=sprintf("%.12g",mle),map=sprintf("%.12g",map),wle=sprintf("%.9g",wle)))}}
write.csv(out,commandArgs(TRUE)[1],row.names=FALSE,quote=FALSE)
