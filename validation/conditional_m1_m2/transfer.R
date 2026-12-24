source("audit.R")
for(q in c(10,20,40)){
 k=7+ceiling(q/14); A=ceiling(sqrt(120+2*q))
 stopifnot(32*2^(-8*k)+2^(-A^2/2)<=2^(-58-(q-10)/2))
}
for(d in c(1,2,4)) for(m in c(12,24)){
 J=diag(d+m)
 W=J/2
 C=J
 C[1,1]=15/16
 Wq=W%*%solve(C)
 S=1.25*J-Wq%*%W
 stopifnot(max(abs(Wq-W))<=(1+8/15)/16,max(abs(S-J))<=(1+(8/15)^2)/16)
 C[1,1]=0
 stopifnot(inherits(try(solve(C),silent=TRUE),"try-error"))
}
for(n in c(1024,2^20)){
 x=1/32
 f=function(v)-v^2*(v-2)^2+v^2*(3-v)/8
 stopifnot(n*x*x/2==(n*x)^2/(2*n),n*x*x/2>=.5,f(2)>f(0),-8+6/8<0)
 r=.5+1/1024
 stopifnot(.5/r-.5/(1-r)<0)
}
cat("schedule and traps OK\n")
jet=function(K,file){
 z=rat(-96:96,8)
 phi=divI(trans(scaleI(mul(z,z),-.5),1),trans(scaleI(trans(box(0),5),2),3))
 B=scaleI(phi,1/8)
 N=12*K+2
 g=rep(list(box(0)),N)
 h=rep(list(box(0)),N*N)
 for(j in 0:11){
  guard()
  ix=c(j*K+seq_len(K),N-1,N)
  a=rat(50+j,50)
  sd=rat(11,10)
  r=add(rat(7-2*j,10),mul(z,sd))
  l=logistic(mul(a,r))
  fail=subt(box(1),l)
  sign=if(j%%2==1)1 else -1
  B=mul(B,if(sign==1)l else fail)
  # derivative of log success or log failure at g=0, 1-u=0
  F=if(sign==1)fail else neg(l)
  varD=divI(z,scaleI(sd,2))
  e=list(r,neg(a),box(0))
  if(K==4)e=c(e,list(box(0)))
  e=c(e,list(a,mul(a,varD)))
  t=lapply(e,function(x)mul(x,F))
  t[[3]]=if(sign==1)divI(fail,l) else box(-1)
  if(K==4)t[[4]]=if(sign==1)box(-1) else divI(l,fail)
  for(i in seq_along(ix)){
   g[[ix[i]]]=add(g[[ix[i]]],t[[i]])
   for(b in i:length(ix)){
    pos=ix[i]+N*(ix[b]-1)
    asym=function(k) k>=3 && k<=K
    if(asym(i) && asym(b)) v=neg(mul(t[[i]],t[[b]]))
    else if(asym(i) || asym(b)){
      u=if(asym(i))i else b
      w=if(asym(i))b else i
      v=if(u==3 && sign==1)neg(mul(t[[u]],e[[w]])) else if(u==4 && sign==-1)mul(t[[u]],e[[w]]) else box(0)
    } else {
      dd=box(0)
      if(i==1 && b==2)dd=box(-1)
      if(i==1 && b==K+1)dd=box(1)
      if(i==1 && b==K+2)dd=varD
      if(i==K+2)dd=neg(divI(mul(a,varD),scaleI(mul(sd,sd),2)))
      v=subt(mul(F,dd),mul(mul(l,fail),mul(e[[i]],e[[b]])))
    }
    h[[pos]]=add(h[[pos]],v)
   }
  }
 }
 avg=function(x,b)add(total(mul(B,x)),box(-b*2^-58,b*2^-58))
 p=avg(box(1),1)
 stopifnot(p[[1]]>0,diff(unlist(p))<=1e-10)
 emit=function(i,j,x)cat(paste(c(K,i,j,sprintf("%.17g",unlist(x))),collapse=","),"\n",sep="",file=file)
 emit(0,0,p)
 s=lapply(g,function(x)divI(avg(x,128),p))
 for(i in 1:N){
  emit(i,0,s[[i]])
  for(j in i:N){
   dd=add(h[[i+N*(j-1)]],mul(g[[i]],g[[j]]))
   emit(i,j,subt(mul(s[[i]],s[[j]]),divI(avg(dd,8192),p)))
  }
 }
}
out=file("transfer_r.csv","wt")
for(K in 3:4)jet(K,out)
close(out)
print(cost())
