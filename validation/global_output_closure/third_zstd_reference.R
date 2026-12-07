args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(sirt);library(jsonlite)})
stopifnot(packageVersion("sirt")==numeric_version("4.2-133"))
start<-proc.time();input<-fromJSON(file.path(root,"INPUTS.json"),simplifyVector=FALSE)
records<-list()
for(g in input$groups){
 theta<-unlist(g$theta);score<-unlist(g$score);tau<-unlist(g$tau)
 dat<-matrix(score,ncol=1,dimnames=list(NULL,"pooled"))
 fit<-sirt::pcm.fit(b=matrix(cumsum(tau),nrow=1),theta=theta,dat=dat)$itemfit
 records[[g$id]]<-list(infit=fit$infit[1],outfit=fit$outfit[1],infit_ZSTD=fit$infit.t[1],outfit_ZSTD=fit$outfit.t[1],n=sum(!is.na(score)))
}
out<-list(API="sirt::pcm.fit",sirt=as.character(packageVersion("sirt")),TAM=as.character(packageVersion("TAM")),
 source_commit="38c78c42f204a5107a2a290075573dbc7c3a3b6a",groups=records,
 scope="Given fixed person measures; descriptive Wilson-Hilferty residual transformation, NOT calibrated normal p-values",
 CPU_seconds=unname(sum((proc.time()-start)[1:2])),new_item_calibrations=0,new_person_scores=0,MC=0)
write_json(out,file.path(root,"R_RAW.json"),digits=NA,auto_unbox=TRUE)
cat("THIRD_ZSTD_R=",toJSON(list(groups=length(records),CPU_seconds=out$CPU_seconds,new_fits=0),auto_unbox=TRUE),"\n",sep="")
