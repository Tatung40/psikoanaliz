# Independent moving-node propagation. Responses enumerated in two groups.
source("audit.R")
Tbox=function(x)lapply(x,t)
flat=function(x)lapply(x,as.vector)
mid=function(x)(x[[1]]+x[[2]])/2
mx=function(x)pmax(abs(x[[1]]),abs(x[[2]]))
# Center-radius enclosure, including accumulation error, no inverse trusted.
radius=function(x) (x[[2]]-x[[1]])*(1+2^-48)+1e-295
mm=function(x,y){
 a=mid(x);b=mid(y)
 stopifnot(ncol(a)<=4096,ncol(a)==nrow(b))
 C=a%*%b
 R=radius(x)%*%mx(y)+abs(a)%*%radius(y)
 err=(R+abs(a)%*%abs(b)*2^-39)*(1+2^-39)+1e-275
 inflate(C-err,C+err)
}
# Vector or rectangular array broadcast row weights.
times=function(x,y) lapply(mul(x,y),function(v)matrix(v,nrow(x[[1]])))
bindI=function(xs)lapply(1:2,function(h)do.call(cbind,lapply(xs,"[[",h)))
grp=function(row,g,K){
 raw=readBin(sprintf("pt%d_%d.bin",row,g),numeric(),n=1e6,endian="little")
 item=matrix(raw[3:50],12,4,byrow=TRUE)
 z=rat(-351:351,27)
 theta=add(box(raw[1]),mul(z,trans(box(raw[2]),3)))
 wt=divI(trans(scaleI(mul(z,z),-.5),1),scaleI(trans(scaleI(trans(box(0),5),2),3),27))
 # Grow pattern tables recursively, carrying latent derivatives of each half.
 half=function(ix){
   P=box(matrix(1,703,1)); U=box(matrix(0,703,1)); D=list()
   for(i in ix){
     a=box(item[i,1]);v=subt(theta,box(item[i,2]))
     L=logistic(mul(a,v));F=logistic(neg(mul(a,v)))
     lo=box(item[i,3]);hi=box(item[i,4])
     A=mul(mul(L,F),subt(hi,lo))
     yes=add(mul(hi,L),mul(lo,F))
     no=add(mul(subt(box(1),hi),L),mul(subt(box(1),lo),F))
     grow=function(x)bindI(list(times(x,no),times(x,yes)))
     diff=function(t){r=times(P,t);bindI(list(neg(r),r))}
     U=add(grow(U),diff(mul(a,A)))
     D=c(lapply(D,grow),lapply(list(mul(A,v),neg(mul(A,a)),F,neg(L))[1:K],diff))
     P=grow(P)
   }
   list(p=P,u=U,d=D)
 }
 A=half(1:6); B=half(7:12)
 integrate=function(x,y) flat(mm(Tbox(x),times(y,wt)))
 finish=function(x)add(x,box(-2^-58,2^-58))
 P=finish(integrate(A$p,B$p))
 stopifnot(min(P[[1]])>0,length(P[[1]])==4096)
 mass=total(P);stopifnot(mass[[1]]<=1,mass[[2]]>=1)
 D=c(lapply(A$d,integrate,y=B$p),lapply(B$d,function(b)integrate(A$p,b)))
 mu=add(integrate(A$u,B$p),integrate(A$p,B$u))
 sd=add(integrate(times(A$u,z),B$p),integrate(A$p,times(B$u,z)))
 D=lapply(c(D,list(mu,sd)),finish)
 for(d in D){
   h=total(d);stopifnot(h[[1]]<=0,h[[2]]>=0)
 }
 G=bindI(D)
 J=mm(Tbox(G),bindI(lapply(D,divI,y=P)))
 # chart maps, selecting group-specific item 7 and adding two item 3 shifts
 p=4+12*(K-2);Bmat=matrix(0,12*K+2,p+32)
 for(j in 1:12){
   id=(j-1)*K
   h=if(j==7 && g>0)24+2*(g-1) else 2*(j-1)
   Bmat[id+1:2,p+h+1:2]=diag(2)
   if(j==3 && g>0)Bmat[id+1:2,2*(g-1)+1:2]=diag(2)
   Bmat[id+3:K,4+(j-1)*(K-2)+seq_len(K-2)]=diag(K-2)
 }
 if(g>0)Bmat[12*K+1:2,p+28+2*(g-1)+1:2]=diag(2)
 list(J=mm(box(t(Bmat)),mm(J,box(Bmat))),minimum=min(P[[1]]))
}

op=function(x) max(rowSums(mx(x)))*(1+2^-40)+1e-270
audit=function(A){
 n=nrow(A[[1]])
 M=mid(A)
 V=backsolve(chol(M),diag(n))
 # V' A V close to identity -> lower >= (1-r)/||V||^2
 D=subt(mm(box(t(V)),mm(A,box(V))),box(diag(n)))
 r=op(D)
 lo=(1-r)/op(mm(box(t(V)),box(V)))*(1-2^-40)
 hi=op(A)
 cond=hi/lo*(1+2^-40)
 stopifnot(r<1,lo>0,cond<=1e8)
 c(lo,hi,cond,min(eigen(M,symmetric=TRUE,only.values=TRUE)$values))
}
for(row in c(45,77,44,76)){
 K=if(row<76)3 else 4
 v=lapply(0:2,function(g)grp(row,g,K))
 J=times(Reduce(add,list(scaleI(v[[1]]$J,3),v[[2]]$J,v[[3]]$J)),rat(1,5))
 p=4+12*(K-2); i=seq_len(p)
 full=audit(J)
 B=lapply(J,function(a)a[i,-i]);C=lapply(J,function(a)a[-i,-i])
 reg=audit(C)
 X=solve(mid(C),t(mid(B)))
 # Direct solve residual bound rather than completed square
 err=subt(mm(C,box(X)),Tbox(B))
 rho=sqrt(sum(mx(err)^2))/reg[1]*(1+2^-39)+1e-270
 delta=rho*sqrt(sum(mx(B)^2))*(1+2^-39)+1e-270
 S=subt(lapply(J,function(a)a[i,i]),mm(B,box(X)))
 S=add(S,box(-delta,delta))
 sch=audit(S)
 writeBin(c(unlist(J),unlist(S)),sprintf("fr%d.bin",row),endian="little")
 cat(row,min(sapply(v,"[[","minimum")),full,reg,sch,cost(),"\n")
}
