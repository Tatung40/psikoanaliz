
args<-commandArgs(TRUE);d<-args[1];case<-args[2]
suppressPackageStartupMessages({library(TAM);library(jsonlite)})
stopifnot(gsub("-",".",as.character(packageVersion("TAM")))=="4.3.25")
long<-read.csv(file.path(d,"long.csv"),stringsAsFactors=FALSE,check.names=FALSE)
fac<-if(case=="four_facet")c("rater","facet1")else"rater"
key<-do.call(paste,c(long[c("person",fac)],sep="\r"));rows<-unique(data.frame(key=key,long[c("person",fac)],stringsAsFactors=FALSE));items<-sort(unique(long$item))
resp<-matrix(NA_real_,nrow(rows),length(items),dimnames=list(NULL,items))
resp[cbind(match(key,rows$key),match(long$item,items))]<-long$score
facets<-rows[fac];for(f in fac)facets[[f]]<-factor(facets[[f]])
form<-as.formula(paste("~ item +",paste(fac,collapse=" + "),if(case=="interaction_bias")"+ item:rater + step"else"+ step"))
ctrl<-list(nodes=seq(-6,6,length.out=61),maxiter=3000,conv=1e-7,convD=1e-7,progress=FALSE,acceleration="none")
write_json(list(TAM=as.character(packageVersion("TAM")),CDM=as.character(packageVersion("CDM")),formula=deparse(form),controls=ctrl,constraint="items",case=case),file.path(d,"CONFIG.json"),digits=NA,auto_unbox=TRUE)
t<-proc.time()
ans<-tryCatch({
 mod<-tam.mml.mfr(resp=resp,facets=facets,pid=rows$person,formulaA=form,constraint="items",control=ctrl,verbose=FALSE)
 saveRDS(mod,file.path(d,"RAW_TAM.rds"))
 write.csv(mod$xsi.facets,file.path(d,"ITEM_PARAMETERS.csv"),row.names=FALSE)
 s<-list(converged=mod$iter<ctrl$maxiter,iterations=mod$iter,logLik=-mod$ic$deviance/2,npars=mod$ic$Npars,mean=as.numeric(mod$beta[1]),variance=as.numeric(mod$variance[1]))
 s
},error=function(e)list(converged=FALSE,error=conditionMessage(e)))
ans$CPU_seconds<-unname(sum((proc.time()-t)[1:2]));ans$elapsed_seconds<-unname((proc.time()-t)[3]);ans$new_calibrations<-1
write_json(ans,file.path(d,"RAW_DIAGNOSTICS.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
