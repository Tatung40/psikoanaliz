source('audit.R')
# Eliminate u, solve reduced nonnegative system by projected gradient.
# Only interval evaluations of feasible witnesses enter the certificate.
sq=function(x) mul(x,x)
absup=function(x) pmax.int(abs(x[[1]]),abs(x[[2]]))
sumI=function(x) Reduce(add,x)
dotI=function(x,y) sumI(Map(mul,x,y))
normI=function(x) sumI(lapply(x,sq))
cdf=function(x) scaleI(add(box(1),trans(divI(x,trans(box(2),3)),4)),.5)
surv=function(x) cdf(neg(trans(box(x),3)))
for(t in c(2,4.5)){
 for(d in c(1,2,4,0)){
  v=if(d==0)add(surv(t-1),surv(if(t==2)9 else 16)) else if(d==1)scaleI(surv(t),2) else scaleI(trans(box(-t/2),1),if(d==2)1 else 1+t/2)
  if(d==0){
   old=if(t==2)0.16000515196308 else .03071608581153
   new=if(t==2)0.16000515196309 else old
   stopifnot((v[[1]]>old+5e-15)==(t==2),v[[1]]>=new-5e-15,v[[2]]<=new+5e-15)
  }
  cat("anchor",d,t,unlist(v),"\n")
 }
}
for(m in c(2,6))for(p in list(c(1,NA),c(1,1),c(3,1))){
 x=c(p,rep(NA,m-2))/100
 expected=if(is.na(p[2]))c(m,NA) else if(p[1]==1)c(m,m) else c(max(m,3*(m-1)),m)
 a=p.adjust(x,'holm',n=m)
 stopifnot(all(is.na(a)==is.na(x)),max(abs(a[1:2]-expected/100),na.rm=TRUE)<=1e-12)
}
stopifnot(!any((-2:2)^2>=9),surv(9)[[1]]>0)
for(m in c(12,24))for(s in c(-1,1))for(x in c(-1,1)){
 # Physical e1 graph at either orientation. Feasible primal and dual.
 r=rat(7*s,10);u=if(s*x>0)rat(100*x,149) else box(x)
 w=if(s*x>0)box(0) else neg(mul(r,u))
 b=if(s*x>0)neg(mul(r,u)) else box(0)
 stopifnot(w[[1]]>=0,b[[2]]<=0)
 hi=add(sq(subt(box(x),u)),sq(add(mul(r,u),w)))
 lo=subt(scaleI(mul(b,r),-2*x),add(sq(b),sq(mul(r,b))))
 lr=subt(box(1),box(lo[[1]],hi[[2]]))
 exact=if(s*x>0)rat(100,149) else box(1)
 stopifnot(lr[[1]]<=exact[[1]],lr[[2]]>=exact[[2]],diff(unlist(lr))<1e-12)
}
cat('sign, Holm, zero trap OK\n')
# Noncentral upper tails via MPFR erf, positive central tail recurrence.
tailI=function(offset,a,v2,t,d){
 lam=divI(v2,sq(a))
 h=add(divI(subt(box(t),offset),a),lam)
 y=lapply(h,function(v)pmax(0,v))
 x=trans(y,3)
 Q=scaleI(cdf(neg(x)),2)
 step=mul(mul(x,trans(scaleI(y,-.5),1)),trans(divI(box(2),trans(box(0),5)),3))
 df=1
 if(d==4){Q=add(Q,step);df=3;step=divI(mul(step,y),box(df))}
 w=trans(scaleI(lam,-.5),1);mass=ans=box(0)
 for(j in 1:16){
  ans=add(ans,mul(w,Q));mass=add(mass,w)
  Q=add(Q,step);df=df+2;step=divI(mul(step,y),box(df))
  w=divI(mul(w,lam),box(2*j))
 }
 box(ans[[1]],add(ans,subt(box(1),mass))[[2]])
}
run=function(d,m,n){
 began=cpu();count=gap=0
 i=seq_len(m);j=seq_len(d);H=diag(m)+1/(3*m)
 R=outer(i,j,function(i,j)(-1)^(i+j)/(i+j))
 y=(-1)^i/i;ell=ifelse(i%%2==0,-2,0);Y=as.vector(y-H%*%ell)
 Yi=lapply(i,function(k)subt(rat((-1)^k,k),add(box(ell[k]),rat(sum(ell),3*m))))
 Rij=function(k,j)rat((-1)^(k+j),k+j)
 tolist=function(V)lapply(seq_len(nrow(V)),function(k)box(V[k,]))
 witness=function(X,null=FALSE){
  r=if(null)matrix(0,m,d) else R
  N=ncol(X);a=matrix(Y,m,N)-r%*%X
  G=solve(diag(m)+tcrossprod(r))
  L=H%*%G%*%H;z=H%*%G%*%a
  W=matrix(0,m,N)
  for(step in 1:100)W[]=pmax(0,W+.55*(z-L%*%W))
  b=G%*%(a-H%*%W);U=X+crossprod(r,b)
  V=matrix(pmax(0,-H%*%b),m,N)
  # Verify exact candidate b = -H^{-1}V with nonnegative dyadic V.
  vi=tolist(V);wi=tolist(W);xx=tolist(X);ui=tolist(U)
  offset=divI(sumI(vi),box(4*m));meanW=divI(sumI(wi),box(3*m))
  bi=lapply(vi,function(v)subt(offset,v))
  ri=lapply(i,function(k){
   res=subt(Yi[[k]],add(wi[[k]],meanW))
   if(null)res else subt(res,dotI(lapply(j,function(a)Rij(k,a)),ui))
  })
  ki=lapply(j,function(a)if(null)box(0) else dotI(lapply(i,function(k)Rij(k,a)),bi))
  primal=add(normI(Map(subt,xx,ui)),normI(ri))
  dual=subt(subt(scaleI(dotI(bi,Yi),2),normI(bi)),add(scaleI(dotI(ki,xx),2),normI(ki)))
  loose=rep(list(box(-75)),m)
  lk=lapply(j,function(a)if(null)box(0) else dotI(lapply(i,function(k)Rij(k,a)),loose))
  dl=subt(subt(scaleI(dotI(loose,Yi),2),normI(loose)),add(scaleI(dotI(lk,xx),2),normI(lk)))
  pl=add(normI(xx),normI(lapply(Yi,function(x)subt(x,rat(400,3)))))
  stopifnot(all(dl[[2]]<=dual[[1]]),all(primal[[2]]<=pl[[1]]),all(dual[[1]]<=primal[[2]]))
  count<<-count+N;gap<<-max(gap,subt(primal,dual)[[2]])
  list(dual=dual,primal=primal,u=ui,k=ki,r=ri,b=bi)
 }
 q=witness(matrix(0,d,1),TRUE)
 emit=function(t,res,n){
  stopifnot(res[[1]]>=0,res[[2]]<=1,res[[2]]>=res[[1]])
  cat("result",d,m,n,t,unlist(res),count,gap,cpu()-began,cost()[2],"\n")
 }
 if(d==1){
  # Symmetric argument brackets for both tails of a convex sublevel interval.
  signT=function(v){
   z=witness(matrix(v,1))
   b=add(sq(box(v)),box(q$dual[[1]],q$primal[[2]]))
   subt(b,box(z$dual[[1]],z$primal[[2]]))
  }
  stopifnot(all(signT(c(-4,4))[[1]]>4.5),signT(0)[[2]]<2)
  for(t in c(2,4.5)){
   a=c(0,0);b=c(4,4)
   for(step in 1:34){
    mid=(a+b)/2
    v=signT(mid*c(-1,1))
    inside=v[[2]]<t;outside=v[[1]]>=t
    a[inside]=mid[inside];b[outside]=mid[outside]
   }
   emit(t,total(cdf(neg(box(a,b)))),0)
  }
  return(invisible(NULL))
 }
 v=c(100,-75,61,-52)[j];V=sum(v*v)
 along=function(x)divI(dotI(x,lapply(v,box)),trans(box(V),3))
 perp=function(x)subt(normI(x),sq(along(x)))
 X=outer(v/sqrt(V),seq(-4+4/n,4-4/n,length.out=n))
 z=witness(X)
 rows=lapply(i,function(k)lapply(j,function(a)Rij(k,a)))
 projected=lapply(rows,function(x){
  b=divI(dotI(x,lapply(v,box)),box(V))
  Map(function(y,a)subt(y,scaleI(b,a)),x,v)
 })
 beta=sumI(lapply(projected,normI))
 base=subt(q$dual,add(normI(z$u),normI(z$r)))
 ub=add(subt(q$primal,scaleI(dotI(z$b,Yi),2)),add(normI(z$b),normI(z$k)))
 vu=perp(lapply(j,function(k)dotI(lapply(rows,function(row)row[[k]]),z$r)))
 vk=perp(z$k)
 for(reps in if(d==4 && m==24)c(1,8) else 1){
  if(reps==8){
   frob=sumI(lapply(projected,function(a)sumI(lapply(projected,function(b)sq(dotI(a,b))))))
   beta=trans(frob,3)
  }
  a=subt(box(1),beta);stopifnot(a[[1]]>0)
  lift=function(x)lapply(x,rep,each=reps)
  ends=seq(-4,4,length.out=n*reps+1)
  l=box(head(ends,-1));h=box(tail(ends,-1));s=box(l[[1]],h[[1]])
  weights=subt(cdf(h),cdf(l));stopifnot(all(weights[[1]]>0))
  lower=add(lift(base),scaleI(mul(lift(along(z$u)),s),2))
  top=function(x)add(lift(ub),add(sq(x),scaleI(mul(x,lift(along(z$k))),2)))
  upper=if(reps==1)top(s) else box(pmax(top(l)[[2]],top(h)[[2]]))
  for(t in c(2,4.5)){
   pa=tailI(lower,a,lift(vu),t,d)
   pb=tailI(upper,box(1),lift(vk),t,d)
   emit(t,box(total(mul(weights,pa))[[1]],subt(box(1),total(mul(weights,subt(box(1),pb))))[[2]]),n*reps)
  }
 }
}
for(d in c(1,2,4))for(m in c(12,24)){
 guard()
 run(d,m,4096)
}
cat("total",cost(),"\n")
