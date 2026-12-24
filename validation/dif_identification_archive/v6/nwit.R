# Independent R check: shifted grid h=1/9, Kronecker recursion, SVD + a-priori FP bounds (IEEE, libm <=4 ulp) + Weyl.
K<-as.integer(commandArgs(TRUE)[1]);n<-as.integer(commandArgs(TRUE)[2]);eps<-2^-52
a0<-c(.85,1.25,1.4,.9,1.05,.8,1.3,1,1.5,.95)[1:n];b0<-c(-1.6,-1.2,-.8,-.1,.1,.7,1,1.3,1.6,-.6)[1:n]
g<-rep(.12,n);u<-rep(if(K==4).92 else 1,n)
z<-(seq(-110,109)+.5)/9;w<-dnorm(z)/9;Qb<-2*20/(exp(2*pi*9)-1)*1.01+1e-30
fac<-lapply(1:n,function(j){l<-plogis(a0[j]*(z-b0[j]));q<-plogis(-a0[j]*(z-b0[j]));v<-l*q*(u[j]-g[j])
 list(p0=(1-g[j])*q+(1-u[j])*l,p1=g[j]*q+u[j]*l,d=list(v*(z-b0[j]),-a0[j]*v,q,l)[1:K])})
tab<-function(sub=0,k=0,ab=FALSE){Q<-matrix(1,1,length(z))
 for(j in 1:n){if(j==sub){d<-fac[[j]]$d[[k]];f0<-if(ab)abs(d) else -d;f1<-if(ab)abs(d) else d}else{f0<-fac[[j]]$p0;f1<-fac[[j]]$p1}
  Q<-rbind(sweep(Q,2,f0,"*"),sweep(Q,2,f1,"*"))};Q}
p<-as.vector(tab()%*%w);stopifnot(all(p>0));N<-n*K
D<-sapply(1:N,function(c)tab((c-1)%/%K+1,(c-1)%%K+1)%*%w);Ea<-sapply(1:N,function(c)tab((c-1)%/%K+1,(c-1)%%K+1,TRUE)%*%w)
dD<-4000*eps*Ea+Qb;dp<-4000*eps*p+Qb;r<-dp/p;stopifnot(max(r)<.5)
X<-D/sqrt(p);dX<-dD/sqrt(p*(1-r))+abs(D)/sqrt(p)*(1/sqrt(1-r)-1)+4*eps*abs(X)
sv<-svd(X,0,0)$d;lb<-min(sv)-sqrt(sum(dX^2))-100*nrow(X)*N*eps*max(sv)
Py<-matrix(readBin(sprintf("Jn%d_%d.bin",K,n),"double",N*N),N);Jr<-crossprod(X)
cat(K,n,"sigma_min",signif(min(sv),5),"|dX|_F",signif(sqrt(sum(dX^2)),3),"lower bound",signif(lb,5),"full rank",lb>0,
 "lam_min(R)",signif(min(sv)^2,6),"rel|J_R-J_py|",signif(max(abs(Jr-Py))/max(abs(Py)),3),"\n")
