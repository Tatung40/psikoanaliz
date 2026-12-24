# Retained point verification, arithmetic only. Run from conditional_m1_m2.
src=readLines("stage_a.R")
eval(parse(text=src[seq_len(grep("^handle=file",src)[1]-1)]))
radius=function(x) pmax(abs(mid(x)-x[[1]]),abs(x[[2]]-mid(x)))*(1+2^-48)+1e-295
normal=function(x,l,u,s) if(x==u)min(s,0) else if(x==l)max(s,0) else s
stopifnot(all(mapply(normal,c(0,0,1,1,.5),0,1,c(-1,1,1,-1,-1))==c(0,1,0,-1,-1)))
stopifnot(subt(box(.002),subt(box(4.99,5),box(5)))[[1]]>1e-5,normal(5,.1,5,.002)==0)
L=plogis(0)
stopifnot(all(c(0,-2*L*(1-L),1-L,L,2*L*(1-L),-2*L*(1-L))==c(0,-.5,.5,.5,.5,-.5)))

one=box(1)
jet=function(A,B,op){
  p=A[[1]]; d=A[[2]]; h=A[[3]]
  q=B[[1]]; e=B[[2]]; f=B[[3]]
  list(op(p,q),add(op(d,q),op(p,e)),add(add(op(h,q),op(p,f)),scaleI(op(d,e),2)))
}
ray=function(tag,g,common=NULL){
  inp=readBin(paste0("local_stationarity/",tag,g,".bin"),double(),3677,endian="little")
  stopifnot(length(inp)==3677,all(is.finite(inp)))
  X=inp[1:38]; V=inp[39:76]; r=inp[77]
  Y=matrix(inp[-(1:77)],300,12,byrow=TRUE)
  stopifnot(max(abs(V))<=1,all(Y %in% 0:1),r>0)
  getB=function(i)add(box(X[i]),box(-r,r))
  if(g==0)stopifnot(all(c(X[37:38],V[37:38])==c(0,1,0,0)))
  mu=if(g==0)box(0) else getB(37)
  sd=if(g==0)one else getB(38)
  stopifnot(mx(mu)<=1,sd[[1]]>0,sd[[2]]<=1.5)
  n=34L; z=rat((-14*n):(14*n),n)
  wt=divI(trans(scaleI(mul(z,z),-.5),1),scaleI(trans(scaleI(trans(box(0),5),2),3),n))
  err=2^-84
  if(!is.null(common)){
    z=box(common[1:201]);wt=trans(box(common[202:402]),1);err=0
  }
  theta=add(mu,mul(sd,z)); dt=add(box(V[37]),scaleI(z,V[38]))
  half=function(offset){
    Z=box(matrix(0,length(z[[1]]),1))
    A=list(add(Z,one),Z,Z)
    for(j in offset+1:6){
      i=3*j-2
      a=getB(i); b=getB(i+1); cc=getB(i+2)
      stopifnot(a[[1]]>0,a[[2]]<=2,mx(b)<=2,X[i+2]>=0,X[i+2]<=.5)
      cc=box(max(0,cc[[1]]),min(.5,cc[[2]]))
      x=subt(theta,b); dx=subt(dt,box(V[i+1]))
      eta=mul(a,x)
      e1=add(scaleI(x,V[i]),mul(a,dx));e2=scaleI(dx,2*V[i])
      L=logistic(eta);F=logistic(neg(eta))
      D=mul(mul(L,F),e1)
      dd=add(mul(mul(D,subt(F,L)),e1),mul(mul(L,F),e2))
      # Propagate the complementary response first.
      gap=subt(one,cc)
      q=mul(gap,F)
      dq=neg(add(scaleI(F,V[i+2]),mul(gap,D)))
      hq=subt(scaleI(D,2*V[i+2]),mul(gap,dd))
      U=jet(A,list(q,dq,hq),times)
      B=jet(A,list(add(cc,mul(gap,L)),neg(dq),neg(hq)),times)
      A=Map(function(x,y)bindI(list(x,y)),U,B)
    }
    A
  }
  idx=cbind(1+Y[,1:6]%*%2^(0:5),1+Y[,7:12]%*%2^(0:5))
  mix=function(x,y)mm(Tbox(times(x,wt)),y)
  J=lapply(jet(half(0),half(6),mix),function(z)add(lapply(z,function(t)t[idx]),box(-err,err)))
  D=divI(J[[2]],J[[1]])
  total(subt(mul(D,D),divI(J[[3]],J[[1]])))
}
if(sys.nframe()==0)for(tag in c("3-2","3-3")){
  val=Reduce(add,lapply(0:2,function(g)ray(tag,g)))
  cat(tag,unlist(val),"\n")
  stopifnot(val[[2]]<0)
}
