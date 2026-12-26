suppressMessages(library(mirt))
stopifnot(getRversion()=="4.6.1",packageVersion("mirt")=="1.48")
rd=function(n)as.matrix(read.csv(n,header=FALSE))
p=rd("steep.csv")
a=p[,1]; b=p[,2]; g=p[,3]
for(method in c("MLE","MAP")){
 tab=rd(paste0(method,".modes"))
 check=function(row){
   y=row[seq_along(a)]
   f=function(t){
     s=plogis(a*(t-b));P=g+(1-g)*s;D=a*(1-g)*s*(1-s)
     sum((y-P)*D/(P*(1-P)))-(method=="MAP")*t
   }
   root=uniroot(f,c(-6,6),tol=1e-12,check.conv=TRUE)$root
   s=plogis(a*(root-b));P=g+(1-g)*s
   D=a*(1-g)*s*(1-s)
   I=if(method=="MAP")(f(root-1e-5)-f(root+1e-5))/2e-5 else sum(D^2/(P*(1-P)))
   c(abs(root-row[length(a)+1]),abs(1/sqrt(I)-row[length(a)+2]))
 }
 print(list(method=method,rows=nrow(tab),maxima=apply(apply(tab,1,check),1,max)))
}
# Paired direct moment calculation, fixed items and quadrature only.
B=matrix(0,61,61);i=1:60;B[cbind(i,i+1)]=B[cbind(i+1,i)]=sqrt(i)
e=eigen(B,symmetric=TRUE);q=e$values;w=e$vectors[1,]^2
for(tag in c("b2ML","b3MAP","b4MAP")){
 k=as.integer(substr(tag,2,2));p=rd(paste0(tag,".par"))
 x=rd(paste0(tag,".x"));J=ncol(x);dat=as.data.frame(x)
 type=paste0(k,"PL");sv=mirt(dat,1,type,pars="values")
 for(j in 1:J){
  id=sv$item==names(dat)[j]
  v=c(p[j,1],-prod(p[j,1:2]),p[j,3:4])
  for(i in 1:4)sv$value[id & sv$name==c("a1","d","g","u")[i]]=v[i]
 }
 obj=suppressWarnings(mirt(dat,1,type,pars=sv,TOL=NaN,verbose=FALSE))
 obj@Model$Theta=matrix(q);obj@Internals$Prior=list(w)
 M=M2(obj,calcNull=FALSE,quadpts=61,use_dentype_estimate=TRUE)$M2
 sets=c(as.list(seq_len(J)),combn(J,2,simplify=FALSE))
 product=function(S,mat=P)if(!length(S))rep(1,nrow(mat)) else apply(mat[,S,drop=FALSE],1,prod)
 P=sapply(1:J,function(j)p[j,3]+(p[j,4]-p[j,3])*plogis(p[j,1]*(q-p[j,2])))
 moments=function(S)sum(w*product(S))
 mu=sapply(sets,moments)
 dif=sapply(sets,function(S)mean(product(S,x)))-mu
 Xi=sapply(sets,function(A)sapply(sets,function(C)moments(union(A,C))))-tcrossprod(mu)
 exact=package=NULL;gap=0;numeric_gap=0
 for(j in 1:J){
  a=p[j,1];d=-a*p[j,2];g=p[j,3];u=p[j,4]
  z=plogis(a*q+d);D=(u-g)*z*(1-z)
  item=extract.item(obj,j)
  dp=mirt:::dP(item,matrix(q))[,1:k,drop=FALSE]
  gap=max(gap,abs(dp[,1]-q*D),abs(dp[,2]-D))
  for(h in 1:2){
   plus=minus=item;plus@par[h]=item@par[h]+1e-5;minus@par[h]=item@par[h]-1e-5
   prob=function(it)mirt:::ProbTrace(it,matrix(q))[,2]
   numeric_gap=max(numeric_gap,abs((prob(plus)-prob(minus))/2e-5-D*if(h==1)q else 1))
  }
  # Nonzero asymptote chart scalings do not change the column span.
  analytic=cbind(q*D,D,1-z,z)[,1:k,drop=FALSE]
  A=t(sapply(sets,function(S)if(j %in% S)w*product(setdiff(S,j)) else rep(0,61)))
  exact=cbind(exact,A%*%analytic)
  package=cbind(package,A%*%dp)
 }
 statistic=function(D){
  stopifnot(qr(D)$rank==ncol(D))
  H=qr.Q(qr(D),complete=TRUE)[,(ncol(D)+1):nrow(D),drop=FALSE]
  r=crossprod(H,dif)
  drop(nrow(x)*crossprod(r,solve(crossprod(H,Xi%*%H),r)))
 }
 print(list(tag=tag,derivative=gap,FD=numeric_gap,M2=M,reconstructed=statistic(package),analytic=statistic(exact)),digits=16)
}
