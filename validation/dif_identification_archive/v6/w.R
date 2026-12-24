# Independent R certificate: shifted trapezoid grid (h=1/9, half-node offset), Kronecker recursion,
# SVD of X=diag(p)^(-1/2) D with a-priori floating-point bounds (IEEE-754, libm exp <=4 ulp) + Weyl.
K<-as.integer(commandArgs(TRUE)[1]);eps<-2^-52
a0<-c(.85,1.25,1.1,1.4,.9,1.05,1.2,.8,1.3,1,1.5,.95)[-c(3,7)];b0<-c(-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1,1.3,1.6,-.6)[-c(3,7)]
stopifnot(length(unique(a0))==10,length(unique(b0))==10)
z<-(seq(-110,109)+.5)/9;w<-dnorm(z)/9;g<-rep(0,10);u<-rep(1,10)
Qb<-2*10/(exp(2*pi*9)-1)*1.01+1e-30      # TW Thm 5.1, strip |Im z|<1 (a_max=1.5<pi/2), M<=10; tail<=1e-30
fac<-lapply(1:10,function(j){l<-plogis(a0[j]*(z-b0[j]));q<-plogis(-a0[j]*(z-b0[j]));v<-l*q*(u[j]-g[j])
 list(p0=(1-g[j])*q+(1-u[j])*l,p1=g[j]*q+u[j]*l,d=list(v*(z-b0[j]),-a0[j]*v,q,l)[1:K])})
tab<-function(sub=0,k=0,ab=FALSE){Q<-matrix(1,1,length(z))
 for(j in 1:10){if(j==sub){d<-fac[[j]]$d[[k]];f0<-if(ab)abs(d) else -d;f1<-if(ab)abs(d) else d}else{f0<-fac[[j]]$p0;f1<-fac[[j]]$p1}
  Q<-rbind(sweep(Q,2,f0,"*"),sweep(Q,2,f1,"*"))};Q}
p<-as.vector(tab()%*%w);stopifnot(all(p>0))
D<-sapply(1:(10*K),function(c)tab((c-1)%/%K+1,(c-1)%%K+1)%*%w)
Ea<-sapply(1:(10*K),function(c)tab((c-1)%/%K+1,(c-1)%%K+1,TRUE)%*%w)
dD<-4000*eps*Ea+Qb;dp<-4000*eps*p+Qb;r<-dp/p;stopifnot(max(r)<.5)
X<-D/sqrt(p);dX<-dD/sqrt(p*(1-r))+abs(D)/sqrt(p)*(1/sqrt(1-r)-1)+4*eps*abs(X)
sv<-svd(X,0,0)$d;n<-ncol(X);lb<-min(sv)-sqrt(sum(dX^2))-100*nrow(X)*n*eps*max(sv)
Py<-matrix(readBin(sprintf("J%d.bin",K),"double",n*n),n);Jr<-crossprod(X)
cat(K,"n",n,"min p",signif(min(p),4),"sigma_min",signif(min(sv),6),"|dX|_F",signif(sqrt(sum(dX^2)),3),
 "certified lower bound",signif(lb,6),"full rank",lb>0,"lam_min(R)",signif(min(sv)^2,8),
 "max|J_R-J_py|/max|J|",signif(max(abs(Jr-Py))/max(abs(Py)),3),"\n")
