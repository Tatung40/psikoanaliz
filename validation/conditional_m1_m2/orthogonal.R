# Import only interval helpers. Never evaluate the previous experiment loop.
source("audit.R")
for(e in parse(file="fisher.R")){
 if(is.call(e) && identical(e[[1]],as.name("=")) &&
    as.character(e[[2]]) %in% c("Tbox","mid","mx","radius","mm","op","audit"))
    eval(e,globalenv())
}
for(row in as.numeric(commandArgs(trailingOnly=TRUE))){
 p=if(row==45)16 else 28
 n=p+32
 v=readBin(sprintf("fr%d.bin",row),numeric(),n=2*(n*n+p*p),endian="little")
 S=lapply(0:1,function(k)matrix(v[2*n*n+k*p*p+seq_len(p*p)],p,p))
 i=1:4
 B=lapply(S,function(x)x[i,-i])
 C=lapply(S,function(x)x[-i,-i])
 a=audit(C)
 W=t(solve(mid(C),t(mid(B))))
 R=subt(mm(box(W),C),B)
 err=sum(mx(R)^2)/a[1]*(1+2^-39)+1e-270
 T=box(cbind(diag(4),-W))
 J=add(mm(mm(T,S),Tbox(T)),box(-err,err))
 if(row==77){
   # Lift the same staged elimination back to the full Fisher matrix.
   F=lapply(0:1,function(k)matrix(v[k*n*n+seq_len(n*n)],n,n))
   h=seq_len(p)
   lift=cbind(diag(p),-t(solve(mid(F)[-h,-h],mid(F)[-h,h])))
   V=mid(T)%*%lift
   stopifnot(all(V[,i]==diag(4)))
   N=lapply(F,function(x)x[-i,-i])
   rem=mm(box(V),lapply(F,function(x)x[,-i]))
   err=sum(mx(rem)^2)/audit(N)[1]*(1+2^-39)+1e-270
   J=add(mm(mm(box(V),F),box(t(V))),box(-err,err))
 }
 b=audit(J)
 writeBin(c(unlist(J),a,b,err),sprintf("orth%d.bin",row),endian="little")
}
