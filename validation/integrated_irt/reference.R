# base-R cold optimisation and covariance, then mirt EAP at the same point
start=proc.time()
suppressMessages(library(mirt))
stopifnot(getRversion()=="4.6.1", packageVersion("mirt")=="1.48")
B=matrix(0,61,61);i=1:60;B[cbind(i,i+1)]=B[cbind(i+1,i)]=sqrt(i);e=eigen(B,symmetric=TRUE);q=e$values;# Christoffel weights via normalized probabilist Hermites
A=0;H=1;S=1
for(i in 1:60){tmp=(q*H-sqrt(i-1)*A)/sqrt(i); A=H; H=tmp; S=S+H^2}
lw=-log(S); stopifnot(abs(sum(exp(lw))-1)<1e-12)
verify=function(tag){rd=function(n)as.matrix(read.csv(paste0(tag,".",n),header=FALSE));x=rd("x");p=rd("par");V=rd("cov");E=rd("eap");J=ncol(x);N=nrow(x);k=as.integer(substr(tag,2,2));ty=substr(tag,1,1);map=grepl("MAP",tag);O=x>=0;Y=x*O
ix=switch(ty,c=rbind(rep(1,J),1+1:J,0,0),f=rbind(0,1:J,0,0),t(sapply(1:4,function(h)if(h<=k)(h-1)*J+1:J else rep(0,J))));m=max(ix);kd=sapply(1:m,function(i)which(ix==i,arr.ind=TRUE)[1,1])
full=function(v){f=rbind(rep(1,J),0,0,1);f[ix>0]=v[ix[ix>0]];f}
core=function(v){f=full(v);a=f[1,];b=f[2,];c=f[3,];d=f[4,];S=function(g)sapply(1:J,g);P=S(function(j)c[j]+(d[j]-c[j])*plogis(a[j]*(q-b[j])));Q=S(function(j)1-d[j]+(d[j]-c[j])*plogis(-a[j]*(q-b[j])));L=Y%*%t(log(P))+(O-Y)%*%t(log(Q));L=sweep(L,2,lw,"+");u=apply(L,1,max);W=exp(L-u);s=rowSums(W);W=W/s
D=(t(W)%*%Y)/P-(t(W)%*%(O-Y))/Q;G=S(function(j){z=plogis(a[j]*(q-b[j]));w=(d[j]-c[j])*z*(1-z);c(sum(D[,j]*w*(q-b[j])),-a[j]*sum(D[,j]*w),sum(D[,j]*(1-z)),sum(D[,j]*z))});o=sum(u+log(s))
if(map){if(ty!="f"){o=o+sum(dlnorm(a,0,.5,TRUE));G[1,]=G[1,]-1/a-4*log(a)/a};if(ty!="c"&&k!=2){o=o+sum(dnorm(b,0,2,TRUE));G[2,]=G[2,]-b/4};if(k>2){o=o+sum(dbeta(c,2,8,log=TRUE));G[3,]=G[3,]+1/c-7/(1-c)};if(k>3){o=o+sum(dbeta(d,8,2,log=TRUE));G[4,]=G[4,]+7/d-1/(1-d)}}
g=numeric(m);for(h in 1:4)for(j in 1:J)if(ix[h,j])g[ix[h,j]]=g[ix[h,j]]+G[h,j];list(o=o,g=g,ll=sum(u+log(s)))}
jac=function(v,scale=1e-4){H=sapply(1:m,function(i){h=scale*max(.1,abs(v[i]));f=function(s){w=v;w[i]=w[i]+s*h;core(w)$g};(f(-1)-f(1))/(2*h)});(H+t(H))/2}
st=c(1,0,.15,.9)[kd];st[ix[2,]]=-qlogis(colSums(Y)/colSums(O));
lo=c(.1,-6,.0001,.5001)[kd]; hi=c(5,6,.4999,.9999)[kd]
retained=identical(Sys.getenv("READ_RETAINED"),"1")
if(retained){
 # Only written after nlminb code 0, score, PD and condition checks. Never refit.
 Pold=rd("Rpar"); v=numeric(m); v[ix[ix>0]]=Pold[ix>0]; o=list(convergence=0)
 stopifnot(max(abs(Pold-full(v)))<1e-12)
}else{
o=nlminb(st,function(v)-core(v)$o,function(v)-core(v)$g,lower=lo,upper=hi,
         control=list(eval.max=2000,iter.max=1000,rel.tol=1e-12))
stopifnot(o$convergence==0); v=o$par
for(iter in 1:8){
 z=core(v); if(max(abs(z$g))/N < 1e-10)break
 step=solve(jac(v),z$g)
 for(h in 0:26){
  y=v+step*2^-h
  if(all(y>lo & y<hi) && core(y)$o>=z$o)break
 }
 stopifnot(all(y>lo & y<hi),core(y)$o>=z$o)
 v=y
}
 }
sc=max(abs(core(v)$g))/N
if(retained){
 C=rd("Rcov");s=sqrt(diag(C));stopifnot(sc<=1e-9,min(eigen(C,symmetric=TRUE)$values)>0)
}else{
I1=jac(v);I2=jac(v,5e-5);I=(4*I2-I1)/3
K=I/sqrt(outer(diag(I),diag(I)))
stopifnot(all(is.finite(v)),all(v>lo & v<hi),sc<=1e-9,
          min(eigen(I,symmetric=TRUE)$values)>0,kappa(I,exact=TRUE)<=1e8,kappa(K,exact=TRUE)<=1e8,
          max(abs(I1-I2)/sqrt(outer(diag(I),diag(I))))<=.001)
C=solve(I);s=sqrt(diag(C))
if(!retained)write.table(full(v),paste0(tag,".Rpar"),sep=",",row.names=FALSE,col.names=FALSE)
if(!retained)write.table(C,paste0(tag,".Rcov"),sep=",",row.names=FALSE,col.names=FALSE)
}
d=as.data.frame(replace(x,x<0,NA));names(d)=paste0("I",1:J);it=c("2PL","2PL","3PL","4PL")[k];pv=mirt(d,1,it,pars="values");for(j in 1:J)for(n in 1:4){w=pv$item==names(d)[j]&pv$name==c("a1","d","g","u")[n];pv$value[w]=if(n==2)-p[j,1]*p[j,2]else p[j,n]}
F=suppressWarnings(mirt(d,1,it,pars=pv,TOL=NaN,verbose=FALSE));R=fscores(F,method="EAP",full.scores.SE=TRUE,quadpts=241,theta_lim=c(-9,9))
# mirt fixed-item evaluation only. The independent optimization above does not use p.
stopifnot(max(abs(coef(F,simplify=TRUE)$items[,1:2]-cbind(p[,1],-p[,1]*p[,2])))<1e-10)
meta=jsonlite::read_json(paste0(tag,".json"))
rec=list(convergence=o$convergence,score=sc,parameter=max(abs(full(v)-t(p))),
         LL=abs(meta$LogLik-core(v)$ll), objective=abs(meta[["Ama\u00e7"]]-core(v)$o),
         SE=max(abs(sqrt(diag(V))/s-1)),covariance=max(abs(V-C)/outer(s,s)),
         EAP=max(abs(R[,1]-E[,1])),SD=max(abs(R[,2]-E[,2])))
rec$passed=with(rec,parameter<=1e-7 && SE<=1e-5 && covariance<=1e-5 &&
               EAP<=1e-6 && SD<=1e-6 && LL<=1e-6 && objective<=1e-6)
rec
}
failed=FALSE
for(tag in commandArgs(TRUE)){
 v=tryCatch(verify(tag),error=function(e)list(passed=FALSE,error=conditionMessage(e)))
 cat(tag,jsonlite::toJSON(v,auto_unbox=TRUE,digits=16),"\n")
 jsonlite::write_json(v,paste0(tag,if(Sys.getenv("READ_RETAINED")=="1") ".checked" else ".Rjson"),digits=16,auto_unbox=TRUE)
 if(!isTRUE(v$passed))failed=TRUE
}
print(proc.time()-start)
if(failed)quit(status=1)
