args<-commandArgs(TRUE);d<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
save<-function(x,f)write_json(x,file.path(d,f),auto_unbox=TRUE,digits=NA,matrix="rowmajor",dataframe="columns")
start<-proc.time()[1]+proc.time()[2]
cfg<-fromJSON(file.path(d,"input.json"));dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE)
Theta<-matrix(read.csv(file.path(d,"scores.csv"))$theta);K<-ncol(dat)
sv<-mirt(dat,1,itemtype="nominal",pars="values",verbose=FALSE)
for(i in seq_len(K))for(n in names(cfg$coef)){ix<-which(sv$item==names(dat)[i]&sv$name==n);if(length(ix)==1L)sv$value[ix]<-cfg$coef[[n]][i]}
sv$value[sv$name=="a1"]<-1;sv$est[sv$name=="a1"]<-FALSE;sv$est[sv$name=="ak3"]<-TRUE
out<-list(mirt=as.character(packageVersion("mirt")),R=R.version.string,new_calibrations=0,cases=list())
for(cond in c("complete","partial")){
 x<-dat
 if(cond=="partial"){z<-as.matrix(x);z[((row(z)-1)*ncol(z)+col(z))%%17==0]<-NA;x<-as.data.frame(z);names(x)<-names(dat)}
 fit<-mirt(x,1,itemtype="nominal",pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
 stopifnot(max(abs(mod2values(fit)$value-sv$value))<=1e-12)
 # Original frozen G2 convention: scalar path, default mincell.X2 untouched.
 # In pinned1.48 the tables path pools but the scalar path does not.
 tab<-itemfit(fit,fit_stats="X2",Theta=Theta,group.bins=10,group.fun=mean,na.rm=FALSE,return.tables=FALSE)
 pooled<-lapply(seq_len(K),function(j)itemfit(fit,fit_stats="X2",Theta=Theta,group.bins=10,group.fun=mean,na.rm=FALSE,return.tables=TRUE,which.items=j))
 save(pooled,paste0("R_DEFAULT_TABLE_DIAGNOSTIC_",cond,".json"))
 # Never expose reference p/df as independently validated outputs.
 out$cases[[cond]]<-list(X2=as.numeric(tab$X2),center_drift=max(abs(mod2values(fit)$value-sv$value)))
}
out$CPU_seconds<-unname(proc.time()[1]+proc.time()[2]-start)
save(out,"R_RAW.json")
