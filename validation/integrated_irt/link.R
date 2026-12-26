suppressPackageStartupMessages(library(equateIRT))
stopifnot(as.character(packageVersion("equateIRT"))=="2.5.2",getRversion()=="4.6.1")
rd=function(p)as.matrix(read.csv(p,header=FALSE))
co=vars=list()
for(tag in c("x2ML","y2ML")){
  P=rd(paste0(tag,".Rpar"))
  V=rd(paste0(tag,".Rcov"))
  J=ncol(P); stopifnot(J==9)
  ix=c(J+1:J,1:J);cf=t(P[c(2,1),])
  rownames(cf)=paste0("I",0:(J-1))
  co[[tag]]=cf;vars[[tag]]=V[ix,ix]
}
m=modIRT(coef=unname(co),var=unname(vars),names=c("X","Y"),ltparam=FALSE,lparam=FALSE,display=FALSE)
# Preserve direc body exactly, recording the native optimizer termination.
f=equateIRT::direc
scope=new.env(parent=environment(f))
scope$nlminb=function(...){
 z=stats::nlminb(...);scope$code=z$convergence;z
}
environment(f)=scope
for(method in c("Haebara","Stocking-Lord")){
 scope$code=NULL
 z=f(m,which=c("X","Y"),method=method,D=1,nq=30)
 print(list(method,scope$code,z$A,z$B,z$varAB),digits=15)
 jsonlite::write_json(list(code=scope$code,A=z$A,B=z$B,V=unname(z$varAB)),paste0(method,".link"),
    auto_unbox=TRUE,digits=16,matrix="rowmajor")
}
