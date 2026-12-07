root<-commandArgs(TRUE)[1];start<-proc.time()
suppressPackageStartupMessages({library(equate);library(jsonlite)})
stopifnot(as.character(packageVersion("equate"))=="2.0.9")
cases<-fromJSON(file.path(root,"PILOT_INPUT.json"),simplifyVector=FALSE);out<-list()
for(c in cases){
 fx<-as.numeric(unlist(c$fx));fy<-as.numeric(unlist(c$fy))
 x<-freqtab(rep(0:(length(fx)-1),fx),scales=0:(length(fx)-1));y<-freqtab(rep(0:(length(fy)-1),fy),scales=0:(length(fy)-1))
 e<-equate(x,y,type="linear",boot=FALSE)
 out[[length(out)+1]]<-list(cell=c$cell,rep=c$rep,point=e$concordance$yx,SEE=e$concordance$se)
}
write_json(list(version=as.character(packageVersion("equate")),API="equate::equate(type=linear,boot=FALSE)",cases=out,CPU_seconds=unname(sum((proc.time()-start)[1:2])),dataset_pairs=128,itemcalibrations=0,bootstrap=0),file.path(root,"R_RAW.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
