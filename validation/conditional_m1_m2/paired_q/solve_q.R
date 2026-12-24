shape=function(x,n,p){
 for(z in x) stopifnot(is.matrix(z),all(dim(z)==c(n,p)),all(is.finite(z)))
 stopifnot(all(x[[1]]<=x[[2]]))
 x
}
rawmul=mul
mul=function(x,y){
  a=x[[1]];b=y[[1]]
  stopifnot(identical(dim(a),dim(x[[2]])),identical(dim(b),dim(y[[2]])))
  if(is.matrix(a) && is.matrix(b))stopifnot(identical(dim(a),dim(b)))
  if(is.matrix(a) && !is.matrix(b))stopifnot(length(b) %in% c(1,nrow(a)))
  d=if(is.matrix(a))dim(a) else dim(b)
  ans=rawmul(x,y)
  if(!is.null(d))ans=lapply(ans,function(z){stopifnot(length(z)==prod(d));dim(z)=d;z})
  ans
}
rawmm=mm
mm=function(x,y){
  stopifnot(is.matrix(x[[1]]),is.matrix(y[[1]]),ncol(x[[1]])==nrow(y[[1]]))
  shape(rawmm(x,y),nrow(x[[1]]),ncol(y[[1]]))
}
subI=function(x,r,c)lapply(x,function(a)a[r,c,drop=FALSE])
normUp=function(x)trans(box(total(flat(mul(x,x)))[[2]]),3)[[2]]
radiusUp=function(x)normUp(subt(x,box(mid(x))))
# Unverified triangular solves propose X. Verified residual and positive
# minimum bound give a norm bound on each solution error. Enclose the
# correction with Cholesky triangular factors and their own residual.
project=function(A,B){
  n=nrow(A[[1]]);m=audit(A)[1]
  L=chol(mid(A))
  X=box(backsolve(L,forwardsolve(t(L),mid(B))))
  R=subt(B,mm(A,X))
  H=box(backsolve(L,diag(n)))
  E=subt(box(diag(n)),mm(Tbox(H),mm(A,H)))
  stopifnot(op(E)<1)
  G=mm(Tbox(H),R)
  # A^{-1}=H (Id-E)^{-1} H'. Charge the remaining Neumann series.
  a=op(E)
  rate=divI(box(a),subt(box(1),box(a)))
  rem=sapply(1:4,function(j)mul(rate,box(max(mx(subI(G,1:n,j)))))[[2]])
  W=matrix(rep(rem,each=n),n,4)
  corrected=add(X,mm(H,add(G,box(-W,W))))
  e=sapply(1:4,function(j)divI(box(normUp(subI(R,1:n,j))),box(m))[[2]])
  U=matrix(rep(e,each=n),n,4)
  coarse=add(X,box(-U,U))
  shape(box(pmax(corrected[[1]],coarse[[1]]),pmin(corrected[[2]],coarse[[2]])),n,4)
}
cert=function(C,Z){
 shape(C,4,4);shape(Z,1,4)
 stopifnot(all(C[[1]]<=t(C[[2]])))
 spec=audit(C)
 L=chol(mid(C))
 x=box(backsolve(L,forwardsolve(t(L),t(mid(Z)))))
 r=subt(Tbox(Z),mm(C,x))
 base=mm(Tbox(x),add(Tbox(Z),r))
 gap=divI(box(normUp(r)^2*(1+2^-48)+1e-280),box(spec[1]))
 Q=box(base[[1]][1,1],add(base,gap)[[2]][1,1])
 stopifnot(Q[[1]]>0)
 tail4=function(v)mul(add(box(1),v),trans(neg(v),1))
 lo=tail4(box(Q[[2]]/2))[[1]];hi=tail4(box(Q[[1]]/2))[[2]]
 list(Q=unlist(Q),tail=c(lo,hi),lower=spec[1],cond=spec[3],residual=normUp(r),gap=gap[[2]])
}
