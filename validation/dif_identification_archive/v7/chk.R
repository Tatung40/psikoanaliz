# Independent R recomputation (Gauss-Hermite 121 nodes, direct 4096-pattern enumeration) of n*KL and holdout lambda at two wall points.
gh=function(n){i=1:(n-1);M=matrix(0,n,n);M[cbind(i,i+1)]=sqrt(i/2);M[cbind(i+1,i)]=sqrt(i/2);e=eigen(M,symmetric=TRUE);list(x=e$values*sqrt(2),w=e$vectors[1,]^2)}
q=gh(121);A0=c(.85,1.25,1.10,1.40,.90,1.05,1.20,.80,1.30,1.00,1.50,.95);B0=c(-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1,1.3,1.6,-.6)
G0=ifelse(1:12%in%c(1,3,7),0,.12);U0=ifelse(1:12%in%c(2,3,8),1,.92);MU=c(0,-.5,.5);SD=c(1,1.2,.9)
X=as.matrix(expand.grid(rep(list(0:1),12)))
lawd=function(par,g){th=MU[g]+SD[g]*q$x;E=matrix(1,4096,121);Dl=list()
 P=lapply(1:12,function(j){L=plogis(par[j,1]*(th-par[j,2]));list(p=par[j,3]+(par[j,4]-par[j,3])*L,L=L)})
 for(j in 1:12)E=E*(X[,j]%o%P[[j]]$p+(1-X[,j])%o%(1-P[[j]]$p))
 p=drop(E%*%q$w)
 for(j in 1:12){a=par[j,1];b=par[j,2];gg=par[j,3];u=par[j,4];L=P[[j]]$L;v=(u-gg)*L*(1-L);s=2*X[,j]-1
  R=E/(X[,j]%o%P[[j]]$p+(1-X[,j])%o%(1-P[[j]]$p))
  for(d in list(v*(th-b),-a*v,1-L,L))Dl[[length(Dl)+1]]=drop((R*(s%o%d))%*%q$w)}
 z=q$x;Dl$mu=drop(E%*%(q$w*z/SD[g]));Dl$sd=drop(E%*%(q$w*(z*z-1)/SD[g]));list(p=p,D=do.call(cbind,Dl))}
tr=cbind(A0,B0,G0,U0)
run=function(name,j,col,val,free,x){par=tr;par[j,col]=val;par[j,free]=x
 L0=lapply(1:3,function(g)lawd(tr,g));Lq=lapply(1:3,function(g)lawd(par,g))
 kl=sum(sapply(1:3,function(g)sum(L0[[g]]$p*log(L0[[g]]$p/Lq[[g]]$p))))
 # H1 chart: delta = M3 a,b in F1,F2 (cols 9,10 of group design), nuisance = 48 common + M7 a,b F1,F2 + latent F1,F2
 J=function(g,D){M=matrix(0,4096,60);M[,5:52]=D[,1:48]
   if(g>1){M[,52+2*(g-2)+1:2]=D[,25:26];M[,5+24:25]=0;M[,2*(g-2)+1:2]=D[,9:10];M[,56+2*(g-2)+1:2]=D[,49:50]};M}
 Ms=lapply(1:3,function(g)J(g,Lq[[g]]$D));F=Reduce(`+`,lapply(1:3,function(g)crossprod(Ms[[g]]/sqrt(Lq[[g]]$p))))/3
 W=solve(F[5:60,5:60],F[5:60,1:4]);beta=0;S=0
 for(g in 1:3){psi=(Ms[[g]][,1:4]-Ms[[g]][,5:60]%*%W)/Lq[[g]]$p;m=colSums(psi*L0[[g]]$p);beta=beta+m/3;S=S+(crossprod(psi*sqrt(L0[[g]]$p))-m%o%m)/3}
 cat(sprintf("%-9s n*KL=%.4f lambda=%.3e\n",name,400*kl,1800*drop(beta%*%solve(S,beta))))}
d=jsonlite::fromJSON("kl.json")
run("M11 u=.5",11,4,.5,1:3,d[["M11 u=.5"]]$point);run("M1 a=5",1,1,5,2:4,d[["M1 a=5"]]$point);run("M1 g=.5",1,3,.5,c(1,2,4),d[["M1 g=.5"]]$point)
