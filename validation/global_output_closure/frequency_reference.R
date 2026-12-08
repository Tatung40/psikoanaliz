args<-commandArgs(TRUE);root<-args[1];dir.create(root,recursive=TRUE,showWarnings=FALSE)
suppressPackageStartupMessages({library(equate);library(jsonlite)})
stopifnot(as.character(packageVersion("equate"))=="2.0.9")
save<-function(x,n)write_json(x,file.path(root,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
P<-outer(0:7,0:7,function(i,j)2+(3*i+5*j+i*j)%%7);fx<-2+(0:7*3+1)%%7;fy<-3+(0:7*5+2)%%9
sgtab<-function(P){rows<-data.frame(x=rep(rep(0:7,8),as.vector(P)),y=rep(rep(0:7,each=8),as.vector(P)));freqtab(rows,scales=list(0:7,0:7))}
egtab<-function(f)freqtab(rep(0:7,f),scales=0:7)
set.seed(2026120755)
S<-matrix(rmultinom(1,300,as.vector(P/sum(P))),8,8);F<-as.numeric(rmultinom(1,300,fx/sum(fx)));G<-as.numeric(rmultinom(1,300,fy/sum(fy)))
XY<-sgtab(S);X<-egtab(F);Y<-egtab(G);popSG<-sgtab(P);popX<-egtab(fx);popY<-egtab(fy)
out<-list(versions=list(R=R.version.string,equate=as.character(packageVersion("equate"))),population=list(P=P,fx=fx,fy=fy),new_outer_counts=list(SG=S,fx=F,fy=G),profiles=list())
for(name in c("SG_linear","SG_equipercentile","EG_equipercentile")){
 out$profiles[[name]]<-tryCatch({
  paired<-substr(name,1,2)=="SG";type<-if(name=="SG_linear")"linear"else"equipercentile"
  point<-if(paired)equate(XY,type=type,boot=FALSE)$concordance$yx else equate(X,Y,type=type,boot=FALSE)$concordance$yx
  truth<-if(paired)equate(popSG,type=type,boot=FALSE)$concordance$yx else equate(popX,popY,type=type,boot=FALSE)$concordance$yx
  set.seed(2026120756)
  bt<-if(paired)equate::bootstrap(XY,reps=64,args=list(z=list(type=type,boot=FALSE)),eqs=TRUE)else equate::bootstrap(X,Y,reps=64,args=list(z=list(type=type,boot=FALSE)),eqs=TRUE)
  set.seed(2026120756)
  draws<-lapply(1:64,function(k)if(paired)list(x=unclass(equate:::sample.freqtab(XY,sum(XY))))else list(x=as.numeric(equate:::sample.freqtab(X,sum(X))),y=as.numeric(equate:::sample.freqtab(Y,sum(Y)))))
  list(design=if(paired)"SG"else"EG",type=type,point=point,truth=truth,SEE=bt$se,point_draws=bt$eqs,draws=draws)
 },error=function(e)list(error=conditionMessage(e)))
}
out$CPU_seconds<-unname(sum(proc.time()[1:2]));out$new_item_calibrations<-0;save(out,"RAW_REFERENCE.json")
