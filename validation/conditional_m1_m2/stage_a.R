# Independent Stage A replication. No response sampling.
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

lawtable=function(K,g,L,n){
 aa=rat(c(85,125,110,140,90,105,120,80,130,100,150,95),100)
 bb=rat(c(-16,-12,-4,-8,-1,1,4,7,10,13,16,-6),10)
 gg=rat(ifelse(L>0 & (1:12 %in% c(1,3,7)),0,12),100)
 uu=rat(ifelse(K==3 | (L>0 & (1:12 %in% c(2,3,8))),100,92),100)
 if(L>1 && g==3){
  h=if(L %in% c(2,4))mul(rat(2,5),trans(rat(1000,n),3)) else rat(3,5)
  v=mul(box(as.numeric(1:12==3)),h)
  if(L<4)bb=add(bb,v) else aa=add(aa,v)
 }
 pick=function(x,i)lapply(x,function(y)y[i])
 z=rat(-351:351,27)
 theta=add(rat(c(0,-1,1)[g],2),mul(z,rat(c(10,12,9)[g],10)))
 wt=divI(trans(scaleI(mul(z,z),-.5),1),scaleI(trans(scaleI(trans(box(0),5),2),3),27))
 # Grow pattern tables recursively, carrying latent derivatives of each half.
 half=function(ix){
   P=box(matrix(1,703,1)); U=box(matrix(0,703,1)); D=list()
   for(i in ix){
     a=pick(aa,i);v=subt(theta,pick(bb,i))
     L=logistic(mul(a,v));F=logistic(neg(mul(a,v)))
     lo=pick(gg,i);hi=pick(uu,i)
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
 if(L>1)return(list(P=P))
 D=c(lapply(A$d,integrate,y=B$p),lapply(B$d,function(b)integrate(A$p,b)))
 mu=add(integrate(A$u,B$p),integrate(A$p,B$u))
 sd=add(integrate(times(A$u,z),B$p),integrate(A$p,times(B$u,z)))
 D=lapply(c(D,list(mu,sd)),finish)
 for(d in D){
   h=total(d);stopifnot(h[[1]]<=0,h[[2]]>=0)
 }
 G=bindI(D)
 J=mm(Tbox(G),bindI(lapply(D,divI,y=P)))

 list(P=P,J=J)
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

futility=function(P,s,k){
 # R first half varies fastest, M5+M6 are bits 4 and 5
 cell=function(j)lapply(P,function(x)as.vector(matrix(x,64)[16*j+1:16,]))
 den=box(1)
 for(i in 1:s)den=mul(den,rat(s,i))
 den=mul(den,trans(box(-s),1))
 w=trans(scaleI(Reduce(add,lapply(0:3,cell)),-s),1)
 cdf=function(j){
  u=scaleI(mul(cell(j),w),s)
  # sequentially update CDF at 0..k
  F=box(rep(1,k+1))
  for(i in seq_along(u[[1]])){
   a=lapply(u,function(z)z[i])
   G=lapply(F,function(z)c(0,z[1:k]))
   F=add(mul(F,subt(box(1),a)),mul(G,a))
  }
  lapply(F,function(z)z[k+1])
 }
 min(1,divI(add(cdf(1),cdf(2)),den)[[2]])
}
profileA=function(J,p){
 i=seq_len(p)
 B=lapply(J,function(z)z[i,-i,drop=FALSE])
 C=lapply(J,function(z)z[-i,-i,drop=FALSE])
 a=audit(C)
 W=t(solve(mid(C),t(mid(B))))
 D=subt(B,mm(box(W),C))
 T=box(cbind(diag(p),-W))
 e=sum(mx(D)^2)/a[1]*(1+2^-39)+1e-270
 S=add(mm(mm(T,J),Tbox(T)),box(-e,e))
 list(S=S,stat=c(a,audit(S)))
}
chart=function(K,G,j,f,vals){
 ng=length(G)
 # Label actual absolute levels, separately attach tested deviations
 use=function(i,h)i %in% c(3,7) && (h==2 || f!=1)
 lab=function(r){
   ids=unlist(lapply(1:12,function(i)sapply(1:2,function(h)
     paste(i,h,if((i!=j || (f==2 && h==2)) && use(i,h))r else 1,sep='_'))))
   if(r>1)c(ids,paste0(c('mu','sigma'),r)) else ids
 }
 keys=unique(unlist(lapply(1:ng,lab)))
 tested=switch(f+1,c(1,2),2,1)
 d=length(tested)*(ng-1);m=12*(K-2);p=d+m+length(keys)
 sr=rat(c(10,12,9)[G[1]],10)
 each=function(r){
   mat=matrix(0,12*K+2,p)
   l=lab(r)
   for(i in 1:12){
    off=(i-1)*K
    for(h in 1:2){
     mat[off+h,d+m+match(l[2*i-2+h],keys)]=1
     if(r>1 && i==j && h %in% tested)
       mat[off+h,(r-2)*length(tested)+match(h,tested)]=1
    }
    for(h in 3:K)mat[off+h,d+(i-1)*(K-2)+h-2]=1
   }
   if(r>1) for(h in 1:2)mat[12*K+h,d+m+match(l[24+h],keys)]=1
   L=rep(list(box(1)),12*K+2)
   for(i in 0:11){L[[i*K+1]]=divI(box(1),sr);L[[i*K+2]]=sr}
   L[[12*K+1]]=sr;L[[12*K+2]]=sr
   M=times(box(mat),flat(bindI(L)))
   mm(Tbox(M),mm(vals[[G[r]]]$J,M))
 }
 F=times(Reduce(add,lapply(1:ng,each)),rat(1,ng))
 S=profileA(F,d+m);E=profileA(F,d)
 for(x in list(F,S$S,E$S))saveBox(x)
 c(p,d,audit(F),S$stat,E$stat)
}
handle=file('stage_r.bin','wb')
saveBox=function(x)writeBin(unlist(lapply(x,function(y)if(is.matrix(y))t(y) else y)),handle,endian='little')
cache=list();rec=list();bounds=list()
for(K in 3:4)for(L in 0:5)for(n in c(1000,8000)){
 s=if(n==1000)100 else 400
 vals=list()
 for(g in 1:3){
  key=paste(K,g,if(g==3)L else min(1,L),if(g==3 && L %in% c(2,4))n else 1000)
  if(is.null(cache[[key]])){
   cache[[key]]=lawtable(K,g,if(g==3)L else min(1,L),n)
   saveBox(cache[[key]]$P)
  }
  vals[[g]]=cache[[key]]
 }
 small=list()
 for(G in list(1:3,1:2,c(1,3),2:3)){
   k=sum(4^(1:8)<=s*length(G))
   ub=box(1)
   for(g in G){
    key=paste(g,k)
    if(is.null(small[[key]]))small[[key]]=futility(vals[[g]]$P,s,k)
    ub=mul(ub,box(small[[key]]))
   }
   tag=paste(K,L,n,paste(G,collapse=''),sep='-')
   bounds[[tag]]=min(1,ub[[2]])
   if(n==1000 && L<=1)for(j in c(3,7))for(f in 0:2)
     rec[[paste(tag,j,f,sep='-')]]=chart(K,G,j,f,vals)
 }
}
close(handle)
stopifnot(length(rec)==96,length(bounds)==96)
lines=function(x) vapply(names(x),function(i)paste(c(i,sprintf("%.17g",x[[i]])),collapse=" "),character(1))
writeLines(c(lines(rec),lines(bounds),paste('cost',paste(cost(),collapse=' '))),'stage_r.txt')
print(c(max(unlist(bounds)),cost()))
