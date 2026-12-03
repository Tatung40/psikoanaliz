args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
for(model in c("GRM","PCM","GPCM","NRM")){
 folder<-file.path(root,model);dat<-read.csv(file.path(folder,"calibration_data.csv"),check.names=FALSE)
 x<-as.matrix(read.csv(file.path(folder,"responses.csv"),check.names=FALSE));p<-fromJSON(file.path(folder,"parameters.json"))
 type<-switch(model,GRM="graded",PCM="gpcm",GPCM="gpcm",NRM="nominal")
 cache<-list()
 for(method in c("ML","WLE")){
  scores<-read.csv(file.path(folder,paste0("R_",method,".csv")))
  rows<-scores$row;se<-rep(NA_real_,length(rows))
  keys<-apply(!is.na(x[rows,,drop=FALSE]),1,paste0,collapse="")
  for(key in unique(keys)){
   ii<-which(keys==key);cols<-which(!is.na(x[rows[ii[1]],]));sub<-dat[,cols,drop=FALSE]
   if(is.null(cache[[key]])){
    sv<-mirt(sub,1,itemtype=type,pars="values",verbose=FALSE)
    for(j in seq_along(cols)){
     idx<-which(sv$item==names(sub)[j]);orig<-cols[j]
     put<-function(name,val){kk<-idx[sv$name[idx]==name];stopifnot(length(kk)==1);sv$value[kk]<<-val}
     if(model=="NRM"){put("a1",1);for(k in 0:3){put(paste0("ak",k),p$slopes[orig,k+1]);put(paste0("d",k),p$intercepts[orig,k+1])}}
     else{a<-p$discrimination[orig];put("a1",a)
      if(model=="GRM"){for(k in 1:3)put(paste0("d",k),-a*p$thresholds[orig,k])}
      else{dd<-c(0,cumsum(-a*p$steps[orig,]));for(k in 0:3)put(paste0("d",k),dd[k+1])}
     }
    }
    fit<-mirt(sub,1,itemtype=type,pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
    stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
    cache[[key]]<-list(fit=fit,sv=sv)
   }
   fixed<-cache[[key]];ok<-ii[is.finite(scores$theta[ii])]
   if(length(ok))se[ok]<-1/sqrt(testinfo(fixed$fit,matrix(scores$theta[ok],ncol=1)))
   stopifnot(max(abs(mod2values(fixed$fit)$value-fixed$sv$value))<1e-12)
  }
  write.csv(data.frame(row=rows,uncertainty=se),file.path(folder,paste0("R_expected_",method,".csv")),row.names=FALSE)
 }
}
write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),API="mirt::testinfo at frozen fscores theta; observed-item subsets",item_calibrations=0,fscores_reexecutions=0,parameters_preserved=TRUE,source_finding="fscores.internal.R response.pattern recursion omits expected.info in mirt1.48; original curvature outputs retained"),file.path(root,"R_expected_report.json"),auto_unbox=TRUE,pretty=TRUE)
