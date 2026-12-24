# Moving z quadrature. Aggregate complete-data moments separately at each node.
source("audit.R")
one=function(row,g,K){
 v=readBin(sprintf("pt%d_%d.bin",row,g),numeric(),n=1e6,endian="little")
 pars=matrix(v[3:50],12,4,byrow=TRUE)
 a=pars[,1];b=pars[,2];c0=pars[,3];u=pars[,4];w=u-c0
 data=matrix(v[-(1:50)],ncol=13,byrow=TRUE)
 f=data[,1];Y=data[,-1];ny=nrow(Y)
 p=4+12*(K-2);N=p+32
 base=matrix(0,N,12*K)
 for(j in 1:12){
  i=(j-1)*K
  ab=if(j==7 && g>0)24+2*(g-1) else 2*(j-1)
  base[p+ab+1:2,i+1:2]=diag(2)
  if(j==3 && g>0)base[2*(g-1)+1:2,i+1:2]=diag(2)
  for(k in 3:K)base[4+(j-1)*(K-2)+k-2,i+k]=1
 }
 z=(-351:351)/27;tm=v[1]+sqrt(v[2])*z
 L=plogis(sweep(outer(b,tm,function(x,y)y-x),1,a,"*"))
 F=plogis(sweep(outer(b,tm,"-"),1,a,"*"))
 P=sweep(L,1,u,"*")+sweep(F,1,c0,"*")
 Q=sweep(L,1,1-u,"*")+sweep(F,1,1-c0,"*")
 joint=sweep(exp(Y%*%log(P)+(1-Y)%*%log(Q)),2,dnorm(z)/27,"*")
 marginal=rowSums(joint)
 post=joint/marginal
 J=matrix(0,N,N);S=matrix(0,ny,N)
 for(t in seq_along(z)){
  l=L[,t];ff=F[,t];G=w*l*ff
  r=tm[t]-b
  deriv=rbind(G*r,-a*G,ff,-l)[1:K,]
  # derivatives wrt mean and sd via -sum b and -z sum b
  A=base
  if(g>0){
   id=p+28+2*(g-1)
   A[id+1,seq(2,12*K,K)]=-1
   A[id+2,seq(2,12*K,K)]=-z[t]
  }
  gamma=post[,t]*f
  moment=crossprod(gamma,Y)
  y1=as.vector(moment);y0=sum(gamma)-y1
  # avoid subtracting small probabilities from one
  y0=as.vector(crossprod(gamma,1-Y))
  dc=y1/P[,t]-y0/Q[,t]
  dc2=y1/P[,t]^2+y0/Q[,t]^2
  e=G*(1-2*l)
  diagblock=matrix(0,12*K,12*K)
  for(j in 1:12){
   ix=(j-1)*K+seq_len(K)
   v1=c(r[j],-a[j],0,0)
   v2=c(0,0,-1,-1)
   T=e[j]*tcrossprod(v1)+l[j]*ff[j]*(tcrossprod(v1,v2)+tcrossprod(v2,v1))
   T[1,2]=T[2,1]=T[1,2]-G[j]
   diagblock[ix,ix]=dc[j]*T[1:K,1:K]-dc2[j]*tcrossprod(deriv[,j])
  }
  # Posterior-weighted score outer product through 12 binary sufficient columns
  U=sweep(Y,2,P[,t],"/")-sweep(1-Y,2,Q[,t],"/")
  D=matrix(0,12,12*K)
  D[cbind(rep(1:12,each=K),1:(12*K))]=as.vector(deriv)
  M=tcrossprod(D,A)
  S=S+(U*post[,t])%*%M
  J=J+crossprod(M,crossprod(U,U*gamma)%*%M)+A%*%tcrossprod(diagblock,A)
 }
 list(L=sum(f*log(marginal)),gap=sum(f*log(f/sum(f)/marginal)),s=colSums(f*S),h=crossprod(S,f*S)-J)
}
for(row in c(45,44,77,76)){
 K=if(row<76)3 else 4
 x=lapply(0:2,function(g)one(row,g,K))
 agg=function(nm)Reduce("+",lapply(x,"[[",nm))
 H=agg("h")/2000
 p=4+12*(K-2);j=seq_len(p)
 B=H[j,-j]
 Schur=H[j,j]-B%*%solve(H[-j,-j],t(B))
 writeBin(c(agg("L"),agg("gap"),agg("s")/2000,as.vector(H),as.vector(Schur)),sprintf("r%d.bin",row),endian="little")
 cat(row,agg("L"),min(eigen(Schur,symmetric=TRUE,only.values=TRUE)$values),cost(),"\n")
}
