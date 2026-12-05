suppressPackageStartupMessages({library(equateIRT);library(jsonlite)})
stopifnot(as.character(packageVersion("equateIRT"))=="2.5.2")
root<-commandArgs(TRUE)[1]
for(d in list.dirs(root,recursive=FALSE))tryCatch({
 f<-file.path(d,"INPUT.json");if(!file.exists(f))next
 x<-read_json(f,simplifyVector=FALSE);J<-as.integer(x$J);fixed<-x$case=="1PL_fixed";three<-x$case=="3PL"
 co<-list();vars<-list()
 for(k in 1:2){
  v<-unlist(x$centers[[k]]);V<-do.call(rbind,lapply(x$covariances[[k]],unlist))
  if(fixed){cf<-matrix(v,ncol=1);ix<-seq_len(J)}
  else if(three){cf<-cbind(v[2*J+seq_len(J)],v[J+seq_len(J)],v[seq_len(J)]);ix<-c(2*J+seq_len(J),J+seq_len(J),seq_len(J))}
  else{cf<-cbind(v[J+seq_len(J)],v[seq_len(J)]);ix<-c(J+seq_len(J),seq_len(J))}
  rownames(cf)<-unlist(x$anchors);co[[k]]<-cf;vars[[k]]<-V[ix,ix]
 }
 m<-modIRT(coef=co,var=vars,names=c("X","Y"),ltparam=FALSE,lparam=FALSE,display=FALSE)
 # This is the documented native variance API, with exact physical block order and full within-form cross-covariances.
 write_json(list(coef=co,var=vars,package=as.character(packageVersion("equateIRT")),full_joint_ML=TRUE,cross_form="Independent disjoint cohorts; package documented block diagonal"),file.path(d,"R_INPUT.json"),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
 result<-list();methods<-if(fixed)"mean-mean"else c("Haebara","Stocking-Lord")
 for(method in methods){
  started<-proc.time()[3];z<-direc(m,which=c("X","Y"),method=method,D=1,nq=30)
  key<-switch(method,"mean-mean"="mean (A=1)","Haebara"="haebara","Stocking-Lord"="stocking-lord")
  result[[key]]<-list(A=z$A,B=z$B,covariance=unname(z$varAB),SE=sqrt(diag(z$varAB)),partial=unname(z$partial),seconds=unname(proc.time()[3]-started),optimizer_code=NULL,optimizer_diagnostic="direc API does not retain nlminb termination; independently verify objective stationarity, do not claim a returned convergence code")
 }
 write_json(list(passed=TRUE,methods=result),file.path(d,"R_RAW.json"),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
},error=function(e)write_json(list(passed=FALSE,error=conditionMessage(e)),file.path(d,"R_RAW.json"),auto_unbox=TRUE))
