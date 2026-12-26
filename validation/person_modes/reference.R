# Base R only, no package and no code shared with the application. Usage: Rscript reference.R FIXTURE.csv MODES.csv TOTALS.csv
# MLE: the score is written as an expectation over all outcome patterns, sum P(pattern) D(pattern). Slopes are dyadic, so D is
# exact, and positive and negative D are summed separately in logs: nothing cancels however small the information is.
# RSM totals: every response pattern is enumerated and integrated over theta ~ N(0, sigma^2) on the model's own scale.
a<-commandArgs(TRUE);f<-read.csv(a[1]);lse<-function(v){m<-max(v);m+log(sum(exp(v-m)))};fmt<-function(v)sprintf("%.16g",v)
root<-function(h){lo<- -1;hi<-1;while(h(lo)<0)lo<-2*lo;while(h(hi)>0)hi<-2*hi;uniroot(h,c(lo,hi),tol=1e-15,maxiter=9999)$root}
out<-NULL
for(s in unique(f$set)){g<-f[f$set==s&!is.na(f$x),];M<-g$model[1];n<-nrow(g);b<-lapply(1:n,function(j)unlist(g[j,paste0("b",seq_len(g$C[j]-1))]))
 if(M=="GRM"){
  sl<-sg<-ct<-c();for(j in 1:n){if(g$x[j]>0){sl<-c(sl,g$a[j]);sg<-c(sg,1);ct<-c(ct,b[[j]][g$x[j]])};if(g$x[j]<g$C[j]-1){sl<-c(sl,g$a[j]);sg<-c(sg,-1);ct<-c(ct,b[[j]][g$x[j]+1])}}
  pat<-as.matrix(expand.grid(rep(list(0:1),length(sl))));D<-as.vector(pat%*%(sg*sl))
  h<-function(t){v<- -sg*sl*(t-ct);L<-as.vector(pat%*%plogis(v,log.p=TRUE)+(1-pat)%*%plogis(-v,log.p=TRUE));lse(L[D>0]+log(D[D>0]))-lse(L[D<0]+log(-D[D<0]))}
  info<-function(t)sum(sapply(1:n,function(j){u<-g$a[j]*(t-b[[j]]);up<-c(1,plogis(u),0);lo<-c(0,plogis(-u),1);w<-up*lo
   K<-length(up);p<-ifelse(up[-K]<.5,up[-K]-up[-1],lo[-1]-lo[-K]);g$a[j]^2*sum((w[-K]-w[-1])^2/p)}))
 }else{
  pat<-as.matrix(expand.grid(lapply(g$C,function(c)0:(c-1))));S<-as.vector(pat%*%g$a);K<-Reduce(`+`,lapply(1:n,function(j)-g$a[j]*c(0,cumsum(b[[j]]))[pat[,j]+1]))
  D<-sum(g$a*g$x)-S;h<-function(t){L<-S*t+K;lse(L[D>0]+log(D[D>0]))-lse(L[D<0]+log(-D[D<0]))}
  info<-function(t){L<-S*t+K;o<-outer(S,S,"-")^2;w<-exp(L-lse(L));if(length(S)<=300)sum(w*(o%*%w))/2 else sum(w*(S-sum(w*S))^2)}
 }
 t<-root(h);w<-NA_real_
 if(M!="GRM"){lim<-if(M=="RSM")10 else 6
  mom<-function(t){L<-S*t+K;p<-exp(L-lse(L));m<-sum(p*S);c(m,sum(p*(S-m)^2),sum(p*(S-m)^3))}
  obj<-function(t){L<-S*t+K;sum(g$a*g$x)*t-lse(L)+.5*log(mom(t)[2])};e<-function(t){m<-mom(t);sum(g$a*g$x)-m[1]+.5*m[3]/m[2]}
  G<-seq(-lim,lim,.004);v<-sapply(G,obj);i<-which.max(v);if(i>1&&i<length(G))w<-uniroot(e,G[c(i-1,i+1)],tol=1e-15)$root}
 out<-rbind(out,data.frame(set=s,model=M,theta=fmt(t),SE=fmt(info(t)^-.5),wle=fmt(w),wle_SE=fmt(if(is.na(w))NA_real_ else info(w)^-.5)))}
write.csv(out,a[2],row.names=FALSE,quote=FALSE)
tot<-NULL;delta<-c(-1.5,-.25,.5,2);tau<-c(-1.25,.25,1);gl<-{k<-1:19;q<-k/sqrt(4*k^2-1);A<-matrix(0,20,20);A[cbind(k,k+1)]<-q;A[cbind(k+1,k)]<-q;eigen(A,symmetric=TRUE)}
for(sig in c(.4,1.7,3)){lo<-seq(-14,13.75,.25);z<-c(outer(gl$values/8,lo+.125,"+"));w<-rep(gl$vectors[1,]^2*.25,length(lo))*dnorm(z);t<-sig*z
 P<-lapply(delta,function(d){e<-cbind(0,sapply(1:3,function(k)k*t-cumsum(d+tau)[k]));e<-exp(e-apply(e,1,max));e/rowSums(e)})
 for(m in 1:15){o<-which(bitwAnd(m,2^(0:3))>0);pat<-as.matrix(expand.grid(rep(list(0:3),length(o))));L<-matrix(1,length(t),nrow(pat));for(i in seq_along(o))L<-L*P[[o[i]]][,pat[,i]+1]
  for(v in 0:(3*length(o))){q<-rowSums(L[,rowSums(pat)==v,drop=FALSE])*w;k<-sum(q);e<-sum(q*t)/k;tot<-rbind(tot,data.frame(sigma=sig,mask=m,total=v,theta=fmt(e),SD=fmt(sqrt(sum(q*(t-e)^2)/k))))}}}
write.csv(tot,a[3],row.names=FALSE,quote=FALSE);cat("modes",nrow(out),"totals",nrow(tot),R.version.string,"\n")
