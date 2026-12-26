# Base R only. 3PL marginal likelihood by composite 10-point Gauss-Legendre quadrature with panels of width 1/4 on [-9, 9], analytic score,
# free cold start with nlminb. No code shared with Python, another quadrature family. Usage: Rscript calibration.R DATA.csv POINTS.csv CASE OUT.csv
A<-commandArgs(TRUE);X<-as.matrix(read.csv(A[1],header=FALSE));X[X<0]<-NA;P<-read.csv(A[2]);p0<-P$value[P$case==A[3]];J<-ncol(X)
k<-1:9;m<-matrix(0,10,10);m[cbind(k,k+1)]<-m[cbind(k+1,k)]<-k/sqrt(4*k^2-1);e<-eigen(m,symmetric=TRUE);w<-1/4
q<-c(outer(e$values*w/2,seq(-9+w/2,9,w),"+"));lw<-rep(log(e$vectors[1,]^2*w),length(q)/10)+dnorm(q,log=TRUE)
o<-(!is.na(X)&X==1)*1;z<-(!is.na(X)&X==0)*1;i<-1:J
f<-function(p){a<-p[i];b<-p[J+i];c<-p[2*J+i];n<-length(q);u<-sweep(outer(q,b,"-"),2,a,"*");C<-rep(c,each=n);s<-plogis(u);r<-plogis(-u)
 Pr<-C+(1-C)*s;L<-o%*%t(log(Pr))+z%*%t(plogis(-u,log.p=TRUE)+rep(log1p(-c),each=n));L<-sweep(L,2,lw,"+");M<-apply(L,1,max);W<-exp(L-M);S<-rowSums(W);W<-W/S
 n1<-t(W)%*%o;n0<-t(W)%*%z;d<-n1*(1-C)*s*r/Pr-n0*s
 list(l=sum(M+log(S)),g=c(colSums(d*outer(q,b,"-")),-a*colSums(d),colSums(n1*r/Pr)-colSums(n0)/(1-c)))}
h<-f(p0);on<-p0[2*J+i]==0;free<-c(rep(TRUE,2*J),!on)
share<-colMeans(X,na.rm=TRUE);st<-c(rep(1,J),-qlogis(share),rep(.15,J))
go<-function(s)nlminb(s,function(p)-f(p)$l,function(p)-f(p)$g,lower=c(rep(.05,J),rep(-12,J),rep(0,J)),upper=c(rep(40,J),rep(12,J),rep(.95,J)),control=list(iter.max=800,eval.max=1000,rel.tol=1e-13,x.tol=1e-12))
r<-go(st);for(n in 1:6){s<-go(r$par);up<-r$objective-s$objective;r<-s;if(up<1e-9)break}      # restart: a stop is not a maximum
cat(sprintf("%s,%.8f,%.3e,%.3e,%.8f,%.3e,%s\n",A[3],h$l,max(abs(h$g[free]))/nrow(X),if(any(on))max(h$g[!free])/nrow(X) else NA,-r$objective,max(abs(r$par-p0)),r$convergence),file=A[4],append=TRUE)
