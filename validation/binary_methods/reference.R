args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
manifest<-fromJSON(file.path(root,"manifest.json"),simplifyVector=FALSE)
for(case in manifest){
 folder<-file.path(root,case$model);dat<-read.csv(file.path(folder,"calibration_data.csv"),check.names=FALSE)
 x<-as.matrix(read.csv(file.path(folder,"responses.csv"),check.names=FALSE));p<-read.csv(file.path(folder,"items.csv"))
 sv<-mirt(dat,1,itemtype=if(case$model=="1PL")"2PL" else case$model,pars="values",verbose=FALSE)
 sv$value[sv$name=="a1"]<-p$a;sv$value[sv$name=="d"]<- -p$a*p$b
 if("g"%in%sv$name)sv$value[sv$name=="g"]<-p$c
 if("u"%in%sv$name)sv$value[sv$name=="u"]<-p$d
 fit<-mirt(dat,1,itemtype=if(case$model=="1PL")"2PL" else case$model,pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
 stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
 write.csv(sapply(seq_len(ncol(dat)),function(i)probtrace(extract.item(fit,i),matrix(c(-2,0,2)))[,2]),file.path(folder,"R_probability.csv"),row.names=FALSE)
 records<-list()
 for(method in c("EAP","MAP","ML","WLE","EAPsum")){
  # EAPsum's public R path forbids missing data. Never substitute EAP.
  rows<-if(method=="EAPsum")which(rowSums(is.na(x))==0) else which(rowSums(!is.na(x))>0)
  sx<-x[rows,,drop=FALSE]
  scorefit<-mirt(sx,1,itemtype=if(case$model=="1PL")"2PL" else case$model,pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
  stopifnot(max(abs(mod2values(scorefit)$value-sv$value))<1e-12)
  evaluate<-function(q,expected=FALSE){
   base<-list(object=scorefit,method=method,full.scores=TRUE,full.scores.SE=TRUE,verbose=FALSE,
       quadpts=q,theta_lim=c(-10,10),max_theta=if(method%in%c("EAP","EAPsum"))10 else 6,expected.info=expected,
       mean=0,cov=matrix(1),leave_missing=TRUE,append_response.pattern=FALSE)
   if(method%in%c("MAP","ML","WLE"))base<-c(base,list(gradtol=1e-8,iterlim=300))
   do.call(fscores,base)
  }
  outcome<-tryCatch({
   z<-evaluate(2001,method%in%c("ML","WLE"))
   write.csv(data.frame(row=rows,theta=z[,1],uncertainty=z[,2]),file.path(folder,paste0("R_",method,".csv")),row.names=FALSE)
   delta<-NULL
   if(method%in%c("EAP","EAPsum")){fine<-evaluate(4001);delta<-max(abs(fine[,1:2]-z[,1:2]))}
   default_gap<-NULL
   if(method=="WLE"){default<-evaluate(2001,FALSE);write.csv(data.frame(row=rows,theta=default[,1],uncertainty=default[,2]),file.path(folder,"R_WLE_default.csv"),row.names=FALSE);default_gap<-max(abs(default[,2]-z[,2]))}
   list(executed=TRUE,rows=rows,quadrature_delta=delta,default_WLE_curvature_gap=default_gap)
  },error=function(e)list(executed=FALSE,error=conditionMessage(e)))
  records[[method]]<-outcome
 }
 write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),parameters_preserved=TRUE,new_item_calibrations=0,methods=records),
 file.path(folder,"R_report.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
}
