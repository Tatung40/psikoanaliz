# Run from parent scratch, source only the definitions of Stage A.
src=readLines("stage_a.R")
eval(parse(text=src[seq_len(grep("^handle=file",src)-1)]))
dyn.load("paired_q/stream.dll")
xof=function(bytes){
 v=.C("xof",bytes,as.integer(length(bytes)),out=raw(64),ok=integer(1))
 stopifnot(v$ok==1)
 v$out
}
stream=function(K,replicate,g,i){
 xof(c(charToRaw("psikoanaliz/1bac8eb4/U1/null/v1"),
 writeBin(as.integer(c(1,K,1,1000,replicate,g,i)),raw(),size=4,endian="big")))
}
uniformBox=function(d){
 x=box(0,1)
 for(j in rev(seq_along(d)))x=scaleI(add(box(as.numeric(d[j])),x),1/256)
 x
}
invert=function(P,bytes){
 # Directed cumulative sums, explicit MSB-first ordering.
 idx=1+as.numeric(as.matrix(expand.grid(rep(list(0:1),12)))%*%2^(11:0))
 l=cumsum(P[[1]][idx]);u=cumsum(P[[2]][idx])
 low=l*(1-2^-39)-1e-280;high=u*(1+2^-39)+1e-280
 low[4096]=high[4096]=1
 vapply(bytes,function(raw){
  for(k in c(16,32,64)){
   t=uniformBox(raw[1:k])
   i=findInterval(t[[1]],high)
   if(i<4096 && low[i+1]>t[[2]])return(i)
  }
  stop("CDF ambiguity")
 },integer(1))
}
replay=function(K,r,g){
 P=lawtable(K,g,1,1000)$P
 invert(P,lapply(1:1000,function(i)stream(K,r,g,i)))
}
# Independent interval lower bound using the dual normal.
verifyProjection=function(F,x,z,l,h,d,A){
 stopifnot(all(z[1:d]==0),all(z>=l),all(z<=h))
 m=audit(F)[1]
 v=subt(box(matrix(z)),box(matrix(x)))
 grad=mm(F,v)
 obj=scaleI(mm(Tbox(v),grad),.5)
 normal=-as.numeric(mid(grad))
 for(i in (d+1):length(x)){
  if(normal[i]<0 && z[i]!=l[i])normal[i]=0
  if(normal[i]>0 && z[i]!=h[i])normal[i]=0
 }
 e=flat(add(grad,box(matrix(normal))))
 e2=total(mul(e,e))
 gap=divI(e2,box(2*m))
 dist=divI(trans(box(e2[[2]]),3),box(m))
 stopifnot(scaleI(mul(mul(dist,dist),mul(dist,dist)),A^3)[[2]]<=1)
 c(obj[[2]],subt(obj,gap)[[1]],dist[[2]])
}
screenU=function(f,p,s,a,n){
 stopifnot(sum(f)==s)
 freq=rat(f,s)
 v=total(mul(p,p))
 V=add(subt(v,scaleI(total(mul(p,mul(p,p))),2)),mul(v,v))
 u=add(subt(rat(sum(f*(f-1)),s*(s-1)),scaleI(total(mul(freq,p)),2)),v)
 tau=divI(mul(trans(box(n),2),trans(scaleI(V,2),3)),box(a))
 stopifnot(V[[1]]>0,diff(unlist(u))<=1/a,diff(unlist(tau))<=1/a)
 c(unlist(u),unlist(tau),u[[2]]<=tau[[1]])
}
# Rebind the Stage A integrator to supplied physical inputs without changing the integration rule.
pointTable=function(K,params,mu,sd){
 L=1
 aa=box(params[,1]);bb=box(params[,2]);gg=box(params[,3]);uu=box(params[,4])
 grid=adaptive(params,mu,sd)
 k=grid[3];N=k*grid[4]
 z=rat((-N):N,k);theta=add(box(mu),mul(z,inflate(sd,sd)))
 pick=function(x,i)lapply(x,function(y)y[i])
 part=src[grep("^ wt=divI",src)[1]:(grep("^ list\\(P=P,J=J",src)[1]-1)]
 part=gsub("703","length(z[[1]])",part,fixed=TRUE)
 part=gsub("),27))","),k))",part,fixed=TRUE)
 part=gsub("2^-58","2^-90",part,fixed=TRUE)
 part=gsub("flat(mm(","flat(blockmm(",part,fixed=TRUE)
 eval(parse(text=part))
 list(P=P,J=J,D=G)
}
# Work on physical coordinates, d=-a*b. Logit derivatives use chain rule.
gridscore=function(params,mu,sd,Y,count,z,lw,native){
 K=ncol(params)
 a=params[,1];b=params[,2];g=params[,3];u=if(K==3)rep(1,12) else params[,4]
 th=if(native)z else mu+sd*z
 if(native)lw=lw+z^2/2-((th-mu)/sd)^2/2
 w=exp(lw-max(lw));w=w/sum(w)
 eta=sweep(outer(th,a),2,-a*b,'+')
 L=plogis(eta);F=plogis(-eta)
 P=sweep(L,2,u,'*')+sweep(F,2,g,'*')
 B=sweep(F,2,1-g,'*')+sweep(L,2,1-u,'*')
 lik=exp(Y%*%t(log(P))+(1-Y)%*%t(log(B)))
 marginal=drop(lik%*%w)
 post=sweep(sweep(lik,2,w,'*'),1,count/marginal,'*')
 E=crossprod(post,Y)/P-crossprod(post,1-Y)/B
 D=sweep(E*L*F,2,u-g,'*')
 S=rbind(colSums(D*th)-b*colSums(D),-a*colSums(D),colSums(F*E))
 if(K==4)S=rbind(S,colSums(L*E))
 latent=if(native){
    Z=cbind((z-mu)/sd^2,(z-mu)^2/sd^3)
    drop(crossprod(colSums(post)-sum(count)*w,Z))
 }else drop(crossprod(D%*%a,cbind(1,z)))
 list(ll=sum(count*log(marginal)),score=c(S,latent),prob=marginal)
}
# Across participants rows, columns are projected physical scores.
covariance=function(scores){
 n=sum(sapply(scores,function(x)nrow(x[[1]])))
 C=Z=NULL
 for(X in scores){
   m=nrow(X[[1]])
   v=mm(box(matrix(1,1,m)),X)
   H=subt(X,mm(box(matrix(1,m,1)),divI(v,box(m))))
   B=mul(mm(Tbox(H),H),rat(m,n*(m-1)))
   C=if(is.null(C))B else add(C,B)
   Z=if(is.null(Z))v else add(Z,v)
 }
 list(C=C,Z=divI(Z,trans(box(n),3)))
}
blockmm=function(a,b){
 Reduce(add,lapply(seq(1,nrow(b[[1]]),4096),function(i){
  j=i:min(i+4095,nrow(b[[1]]))
  mm(lapply(a,function(x)x[,j,drop=FALSE]),lapply(b,function(x)x[j,,drop=FALSE]))
 }))
}
adaptive=function(params,mu,sd){
 a=params[,1];v=inflate(sd,sd);stopifnot(min(a)>0,v[[1]]>0)
 av=scaleI(v,max(a));s=min(.5,divI(box(1.5),av)[[1]])
 while(scaleI(av,s)[[2]]>1.5)s=s*(1-2^-48)
 D=max(mx(subt(box(mu),box(params[,2]))))
 C=inflate(1,max(1,a,add(box(D),scaleI(v,s))[[2]],v[[2]],total(box(a))[[2]],divI(box(2),v)[[2]]))[[2]]
 piI=trans(box(0),5);k=27;L=13
 repeat{
  den=subt(trans(scaleI(scaleI(piI,2*k),s),1),box(1))
  e=divI(scaleI(trans(scaleI(mul(box(s),box(s)),.5),1),8*C),den)[[2]]
  if(e<=2^-91)break
  k=k+1
 }
 repeat{
  t=scaleI(mul(add(box(L),rat(1,L)),divI(trans(box(-L*L/2),1),trans(scaleI(piI,2),3))),4*C)[[2]]
  if(t<=2^-91)break
  L=L+1
 }
 c(s,C,k,L,e,t)
}
retained=function(g){
 f=file("m1_3_1_h0/R.bin","rb");on.exit(close(f))
 seek(f,2579008*(g-1))
 get=function(n)list(readBin(f,numeric(),n),readBin(f,numeric(),n))
 list(P=get(4096),D=lapply(get(4096*38),matrix,4096),J=lapply(get(38*38),matrix,38))
}
source("paired_q/solve_q.R")
args=commandArgs(TRUE)
if(args[1]=='replay'){
 for(g in 1:3)writeBin(replay(as.integer(args[2]),as.integer(args[3]),g),
 paste0(args[4],g),size=4,endian="little")
}else if(args[1]=='fixture'){
 stopifnot(paste(sprintf("%02x",as.integer(xof(charToRaw('abc'))[1:16])),collapse='')=='483366601360a8771c6863080cc4114d')
 P=rat(rep(1,4096),4096)
 stopifnot(invert(P,list(as.raw(c(128,1,rep(0,62)))))==2048)
 F=box(matrix(c(2,-1,-1,2),2))
 print(verifyProjection(F,c(1,0),c(0,0),c(-2,0),c(2,1),1,900))
 print(verifyProjection(F,c(-1,0),c(0,.5),c(-2,0),c(2,1),1,900))
 print(screenU(c(2,2),box(c(.5,.5)),4,300,3000))
 }else if(args[1]=='numeric'){
  p=readBin(args[2],numeric(),n=1e6)
  K=as.integer(p[1]);n=as.integer(p[2]);q=as.integer(p[3]);mu=p[4];sd=p[5]
  i=5
  take=function(k){j=i+seq_len(k);i<<-i+k;p[j]}
  params=matrix(take(12*K),12,K,byrow=TRUE)
  Y=matrix(take(12*n),n,12,byrow=TRUE)
  count=take(n);z=take(q);lw=take(q)
  stopifnot(i==length(p))
  v=gridscore(params,mu,sd,Y,count,z,lw,q==61)
  writeBin(c(v$ll,v$score,v$prob),args[3])
 }else if(args[1]=='retained'){
  for(K in 3:4){
   n=12*K+12
   a=readBin(paste0('paired_q/F',K,'.bin'),numeric(),2*n*n)
   F=list(matrix(a[1:(n*n)],n,n,byrow=TRUE),matrix(a[n*n+1:(n*n)],n,n,byrow=TRUE))
   x=rep(0,n)
   l=rep(-Inf,n);h=-l
   j=4+seq_len(12*(K-2));l[j]=0;h[j]=.5
   print(verifyProjection(F,x,x,l,h,4,300*K))
   C=lapply(F,function(a)a[-(1:4),-(1:4)])
   B=lapply(F,function(a)a[-(1:4),1:4])
   m=audit(C)[1]
   X=solve(mid(C),mid(B))
   e=mx(subt(mm(C,box(X)),B))
   rad=sqrt(colSums(e^2))*(1+2^-38)/m+1e-270
   W=add(box(t(X)),box(-rad,rad))
   T=bindI(list(box(diag(4)),neg(W)))
   V=mm(mm(T,F),Tbox(T))
   print(c(K,sqrt(sum(mx(subt(V,box(mid(V))))^2))*(1+2^-38),(3000-300*K)^(-.75)))
  }
 }else if(args[1]=='candidate'){
 source("paired_q/candidate.R")
 candidate(args[2],args[3])
 }else if(args[1]=='facts'){
  stopifnot(as.character(getRversion())=='4.6.1',as.character(packageVersion("mirt"))=='1.48')
  x=readBin(args[2],numeric(),n=2000)
  K=x[1];role=x[2];converged=x[3];n=x[4]
  stopifnot(converged %in% 0:1, n==K*12+8+4*role)
  if(!converged)cat("nonconvergence") else {
   z=x[4+seq_len(n)]
   lower=x[4+n+seq_len(n)];upper=x[4+2*n+seq_len(n)]
   wall=any(z<lower|z>upper)|any(abs(z-lower)<=1e-6 & lower!=0)|any(abs(upper-z)<=1e-6 & upper!=1)
   wall=wall|any(lower==0 & is.infinite(upper) & z^2<=2e-6)
   if(wall)cat('wall') else cat('ok')
  }
 }else if(args[1]=="pipeline"){
  source("paired_q/candidate.R")
  stopifnot(as.character(getRversion())=='4.6.1',as.character(packageVersion("mirt"))=='1.48')
  tab=pointTable(4,cbind(rep(1,12),rep(0,12),rep(0,12),rep(1,12)),0,1)
  stopifnot(tab$P[[1]][1]<=tab$P[[2]][4096],tab$P[[1]][4096]<=tab$P[[2]][1])
  c0=covariance(list(box(rbind(diag(4),-diag(4))+1),box(rbind(diag(4),-diag(4))-1)))
  stopifnot(all(c0$C[[1]]<=diag(4)*2/7),all(c0$C[[2]]>=diag(4)*2/7),all(c0$Z[[1]]<=0),all(c0$Z[[2]]>=0))
  print(c(tab$P[[1]][1],tab$P[[2]][1],c0$C[[1]][1],c0$C[[2]][1]))
 }else if(args[1]=='adaptive'){
  for(v in c(1.2733150993264468,2.5)){
   par=cbind(rep(1.75,12),rep(0,12),rep(.1,12),rep(.9,12))
   tab=pointTable(4,par,0,v)
   writeLines(paste(sprintf("%.17g",c(adaptive(par,0,v),tab$P[[1]][1],tab$P[[2]][1])),collapse=" "))
  }
 }else stop("unknown verification")
