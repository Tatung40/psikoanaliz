args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
reports<-list()
for(model in c("GRM","PCM","GPCM")){
 folder<-file.path(root,model);dat<-read.csv(file.path(folder,"calibration_data.csv"),check.names=FALSE)
 x<-read.csv(file.path(folder,"responses.csv"),check.names=FALSE)[1:34,,drop=FALSE]
 stopifnot(!anyNA(x));all<-rbind(dat,x);p<-fromJSON(file.path(folder,"parameters.json"))
 type<-if(model=="GRM")"graded" else "gpcm"
 sv<-mirt(all,1,itemtype=type,pars="values",verbose=FALSE)
 for(j in seq_len(ncol(all))){
  idx<-which(sv$item==names(all)[j])
  put<-function(name,val){kk<-idx[sv$name[idx]==name];stopifnot(length(kk)==1);sv$value[kk]<<-val}
  a<-p$discrimination[j];put("a1",a)
  if(model=="GRM"){for(k in 1:3)put(paste0("d",k),-a*p$thresholds[j,k])}
  else{dd<-c(0,cumsum(-a*p$steps[j,]));for(k in 0:3)put(paste0("d",k),dd[k+1])}
 }
 fit<-mirt(all,1,itemtype=type,pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
 stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
 evaluate<-function(q)fscores(fit,method="EAPsum",full.scores=TRUE,full.scores.SE=TRUE,quadpts=q,theta_lim=c(-10,10),max_theta=10,mean=0,cov=matrix(1),verbose=FALSE)
 coarse<-evaluate(2001);fine<-evaluate(4001);pick<-nrow(dat)+seq_len(nrow(x))
 stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
 write.csv(data.frame(row=seq_len(nrow(x)),sum=rowSums(x),theta=coarse[pick,1],uncertainty=coarse[pick,2]),file.path(folder,"R_EAPsum.csv"),row.names=FALSE)
 reports[[model]]<-list(quadrature_delta=max(abs(fine[pick,1:2]-coarse[pick,1:2])),parameters_preserved=TRUE,item_calibrations=0)
}
write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),API="mirt::fscores EAPsum; no response.pattern recursion",models=reports,item_calibrations=0,Monte_Carlo=0),file.path(root,"R_EAPsum_report.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
