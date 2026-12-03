args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
for(model in c("GRM","PCM","GPCM","NRM")){
 folder<-file.path(root,model);dat<-read.csv(file.path(folder,"calibration_data.csv"),check.names=FALSE)
 x<-as.matrix(read.csv(file.path(folder,"responses.csv"),check.names=FALSE));p<-fromJSON(file.path(folder,"parameters.json"))
 type<-switch(model,GRM="graded",PCM="gpcm",GPCM="gpcm",NRM="nominal")
 records<-list()
 evaluate<-function(cols,pat,method){
  sub<-dat[,cols,drop=FALSE]
  sv<-mirt(sub,1,itemtype=type,pars="values",verbose=FALSE)
  for(j in seq_along(cols)){
   idx<-which(sv$item==names(sub)[j]);orig<-cols[j]
   put<-function(name,val){ii<-idx[sv$name[idx]==name];stopifnot(length(ii)==1);sv$value[ii]<<-val}
   if(model=="NRM"){
    put("a1",1)
    for(k in 0:3){put(paste0("ak",k),p$slopes[orig,k+1]);put(paste0("d",k),p$intercepts[orig,k+1])}
   }else{
    a<-p$discrimination[orig];put("a1",a)
    if(model=="GRM"){for(k in 1:3)put(paste0("d",k),-a*p$thresholds[orig,k])}
    else{dd<-c(0,cumsum(-a*p$steps[orig,]));for(k in 0:3)put(paste0("d",k),dd[k+1])}
   }
  }
  fit<-mirt(sub,1,itemtype=type,pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
  stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
  z<-fscores(fit,method=method,response.pattern=pat,full.scores=TRUE,full.scores.SE=TRUE,
      append_response.pattern=FALSE,max_theta=6,theta_lim=c(-6,6),mean=0,cov=matrix(1),
      expected.info=method%in%c("ML","WLE"),gradtol=1e-8,iterlim=300,verbose=FALSE)
  stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
  z
 }
 for(method in c("MAP","ML","WLE")){
  rows<-which(rowSums(!is.na(x))>0);z<-matrix(NA_real_,length(rows),2)
  keys<-apply(!is.na(x[rows,,drop=FALSE]),1,paste0,collapse="")
  for(key in unique(keys)){
   ii<-which(keys==key);cols<-which(!is.na(x[rows[ii[1]],]))
   a<-evaluate(cols,x[rows[ii],cols,drop=FALSE],method);z[ii,]<-a[,1:2,drop=FALSE]
  }
  write.csv(data.frame(row=rows,theta=z[,1],uncertainty=z[,2]),file.path(folder,paste0("R_",method,".csv")),row.names=FALSE)
  records[[method]]<-list(executed=TRUE,rows=rows)
 }
 write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),parameters_preserved=TRUE,item_calibrations=0,methods=records),file.path(folder,"R_report.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
}
