# Independent R check at the wall witness points: shifted grid, Kronecker recursion, SVD + a-priori FP bounds (IEEE, libm <=4ulp).
W<-commandArgs(TRUE)[1];eps<-2^-52
a0<-c(.85,1.25,1.4,.9,1.05,.8,1.3,1,1.5,.95);b0<-c(-1.6,-1.2,-.8,-.1,.1,.7,1,1.3,1.6,-.6);g<-rep(0,10);u<-rep(1,10)
if(W=="W1"){a0[1]<-.1;a0[2]<-5};if(W=="W2"){b0[6]<-6;b0[1]<--6};if(W=="W3")g[4]<-.5
st<-max(a0)>1.5;h<-if(st)1/45 else 1/9;dd<-if(st).3 else 1;nz<-round(12.2/h)
z<-(seq(-nz,nz-1)+.5)*h;w<-dnorm(z)*h;Qb<-2*20/(exp(2*pi*dd/h)-1)*1.01+1e-30
fac<-lapply(1:10,function(j){l<-plogis(a0[j]*(z-b0[j]));q<-plogis(-a0[j]*(z-b0[j]));v<-l*q*(u[j]-g[j])
 list(p0=(1-g[j])*q+(1-u[j])*l,p1=g[j]*q+u[j]*l,d=list(v*(z-b0[j]),-a0[j]*v,q,l))})
tab<-function(sub=0,k=0,ab=FALSE){Q<-matrix(1,1,length(z))
 for(j in 1:10){if(j==sub){d<-fac[[j]]$d[[k]];f0<-if(ab)abs(d) else -d;f1<-if(ab)abs(d) else d}else{f0<-fac[[j]]$p0;f1<-fac[[j]]$p1}
  Q<-rbind(sweep(Q,2,f0,"*"),sweep(Q,2,f1,"*"))};Q}
p<-as.vector(tab()%*%w);stopifnot(all(p>0))
D<-sapply(1:40,function(c)tab((c-1)%/%4+1,(c-1)%%4+1)%*%w);Ea<-sapply(1:40,function(c)tab((c-1)%/%4+1,(c-1)%%4+1,TRUE)%*%w)
dD<-4000*eps*Ea+Qb;dp<-4000*eps*p+Qb;r<-dp/p;stopifnot(max(r)<.5)
X<-D/sqrt(p);dX<-dD/sqrt(p*(1-r))+abs(D)/sqrt(p)*(1/sqrt(1-r)-1)+4*eps*abs(X)
sv<-svd(X,0,0)$d;lb<-min(sv)-sqrt(sum(dX^2))-100*nrow(X)*40*eps*max(sv)
Py<-matrix(readBin(sprintf("J%s.bin",W),"double",1600),40);Jr<-crossprod(X)
cat(W,"minp",signif(min(p),3),"sigma_min",signif(min(sv),5),"|dX|_F",signif(sqrt(sum(dX^2)),3),"lower bound",signif(lb,5),
 "full rank",lb>0,"lam_min(R)",signif(min(sv)^2,6),"max|J_R-J_py|/max|J|",signif(max(abs(Jr-Py))/max(abs(Py)),3),"\n")
