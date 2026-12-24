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
  print(c(d,t,unlist(v)))
 }
}
run=function(d,m,n){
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
  # Negative feasible dual objectives are valid. Intersect with the
  # independent zero witness for checking, keep original cuts unchanged.
  zero=add(normI(xx),normI(Yi))
  stopifnot(all(pmax(0,dual[[1]])<=pmin(primal[[2]],zero[[2]])))
  list(dual=dual,primal=primal,u=ui,k=ki)
 }
 q=witness(matrix(0,d,1),TRUE)
 h=4/n;idx=t(as.matrix(expand.grid(rep(list(1:n),d))))
 X=(2*idx-1-n)*h
 sol=witness(X);xx=tolist(X);base=normI(xx)
 lower=subt(subt(add(base,q$dual),sol$primal),scaleI(sumI(lapply(sol$u,function(z)box(absup(z)))),2*h))
 upper=add(subt(add(base,q$primal),sol$dual),add(box(d*h*h),scaleI(sumI(lapply(Map(add,xx,sol$k),function(z)box(absup(z)))),2*h)))
 stopifnot(all(lower[[1]]<=upper[[2]]))
 mass=Reduce(mul,lapply(xx,function(x)subt(cdf(add(x,box(h))),cdf(subt(x,box(h))))))
 stopifnot(all(mass[[1]]>0))
 certain=function(mask)if(any(mask))total(box(mass[[1]][mask])) else box(0)
 do.call(rbind,lapply(c(2,4.5),function(t){
   p=certain(lower[[1]]>=t);v=subt(box(1),certain(upper[[2]]<t))
   c(d,m,t,p[[1]],v[[2]],max(subt(sol$primal,sol$dual)[[2]]),n^d+1)
 }))
}
cat('d,m,t,lo,hi,gap,projections\n',file='r_m2.csv')
for(d in c(1,2,4))for(m in c(12,24)){
 guard()
 w=run(d,m,if(d==1)32 else if(d==2)16 else 8)
 for(j in 1:2)cat(paste(sprintf('%.17g',w[j,]),collapse=','),'\n',file='r_m2.csv',append=TRUE,sep='')
 print(cost())
}
