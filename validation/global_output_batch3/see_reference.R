args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(equate);library(jsonlite)})
stopifnot(as.character(packageVersion("equate"))=="2.0.9")
out<-list()
for(n in c("ctt_eg","ctt_eg_unequal")){
 d<-read.csv(paste0("validation/equating/fixtures/",n,".csv"))
 ky<-if(n=="ctt_eg")25 else 20
 fx<-freqtab(d$score[d$form=="X"],scales=0:20)
 fy<-freqtab(d$score[d$form=="Y"],scales=0:ky)
 e<-equate(fx,fy,type="linear",boot=FALSE)
 stopifnot(is.numeric(e$concordance$se),length(e$concordance$se)==21,all(is.finite(e$concordance$se)))
 out[[n]]<-list(fx=as.numeric(fx),fy=as.numeric(fy),score=as.numeric(e$concordance$x),
 yx=as.numeric(e$concordance$yx),SEE=as.numeric(e$concordance$se))
}
write_json(list(version=as.character(packageVersion("equate")),R=R.version.string,
 API='equate::equate(type="linear",boot=FALSE)$concordance$se',fixtures=out),root,digits=NA,auto_unbox=TRUE)
