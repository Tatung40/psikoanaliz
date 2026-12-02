# Correct public fscores expected-information reference for observed-item subsets.
# Original full-form missing SEs are preserved, never interpreted as matched SEs.
args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
for(model in c("1PL","2PL","3PL","4PL")){
 folder<-file.path(root,model);x<-as.matrix(read.csv(file.path(folder,"responses.csv"),check.names=FALSE));p<-read.csv(file.path(folder,"items.csv"))
 diagnostics<-list()
 for(method in c("ML","WLE")){
  old<-read.csv(file.path(folder,paste0("R_",method,".csv")))
  write.csv(old,file.path(folder,paste0("R_",method,"_original_full_form.csv")),row.names=FALSE)
  for(row in which(rowSums(is.na(x))>0 & rowSums(!is.na(x))>0)){
   keep<-which(!is.na(x[row,]));part<-p[keep,,drop=FALSE]
   # Other complete archived patterns provide a legal data container; items stay fixed.
   dat<-rbind(x[1:34,keep,drop=FALSE],x[row,keep,drop=FALSE])
   type<-if(model=="1PL")"2PL"else model
   sv<-mirt(dat,1,itemtype=type,pars="values",verbose=FALSE)
   sv$value[sv$name=="a1"]<-part$a;sv$value[sv$name=="d"]<- -part$a*part$b
   if("g"%in%sv$name)sv$value[sv$name=="g"]<-part$c
   if("u"%in%sv$name)sv$value[sv$name=="u"]<-part$d
   fit<-mirt(dat,1,itemtype=type,pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
   stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
   z<-fscores(fit,method=method,full.scores=TRUE,full.scores.SE=TRUE,expected.info=TRUE,
              max_theta=6,theta_lim=c(-6,6),verbose=FALSE,gradtol=1e-8,iterlim=300)
   codes<-attr(z,"converge_info_code")
   if(is.null(codes))codes<-rep(1L,nrow(z))
   diagnostics[[paste(method,row,sep="_")]]<-list(row=row,observed_items=keep,code=tail(codes,1))
   old[old$row==row,c("theta","uncertainty")]<-z[nrow(dat),1:2]
  }
  write.csv(old,file.path(folder,paste0("R_",method,".csv")),row.names=FALSE)
 }
 write_json(list(reason="R expected.info=TRUE computes full-form testinfo even when response is missing; use public fixed observed-item submodels",new_item_calibrations=0,diagnostics=diagnostics),
 file.path(folder,"R_observed_subset_recovery.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
}
