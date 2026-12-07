# New person quantities only; all saved item calibrations/covariances reused.
args<-commandArgs(TRUE);root<-args[1];start<-proc.time()
suppressPackageStartupMessages({library(TAM);library(jsonlite)})
stopifnot(packageVersion("TAM")==numeric_version("4.3-25"))
save<-function(x,n)write_json(x,file.path(root,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
tryCatch({
 if(file.exists(file.path(root,"TAM_FIXED_OBJECT.rds")))fixed<-readRDS(file.path(root,"TAM_FIXED_OBJECT.rds")) else {
  old<-fromJSON(file.path(root,"NATIVE_RAW.json"));v<-old$center
  x<-as.matrix(read.csv(file.path(root,"data.csv"),header=FALSE));X<-as.matrix(read.csv(file.path(root,"design.csv"),header=FALSE))
  L<-ncol(x);D<-ncol(X);K<-3;P<-D+2;A<-array(0,c(L,4,P));B<-array(0,c(L,4,1));C<-rbind(diag(2),-c(1,1));T<-rbind(c(0,0),-apply(C,2,cumsum))
  for(j in 1:L)for(k in 0:3){A[j,k+1,1:D]<- -k*X[j,];A[j,k+1,D+1:2]<-T[k+1,];B[j,k+1,1]<-k}
  colnames(x)<-paste0("C",1:L);dimnames(A)<-list(colnames(x),as.character(0:3),paste0("coef",1:P))
  mu<-v[length(v)-1];variance<-exp(v[length(v)])
  fixed<-TAM::tam.mml(resp=x,A=A,B=B,xsi.fixed=cbind(1:P,v[1:P]),beta.fixed=matrix(c(1,1,mu),1),beta.inits=matrix(c(1,1,mu),1),
   variance.fixed=matrix(c(1,1,variance),1),est.variance=TRUE,userfct.variance=function(x)matrix(variance,1),constraint="cases",verbose=FALSE,
   control=list(nodes=seq(-6,6,length.out=61),snodes=0,maxiter=1,acceleration="none",progress=FALSE))
  saveRDS(fixed,file.path(root,"TAM_FIXED_OBJECT.rds"))
 }
 w<-TAM::tam.wle(fixed,progress=FALSE)
 save(list(EAP=as.numeric(fixed$person$EAP),SD=as.numeric(fixed$person$SD.EAP),WLE=as.numeric(w$theta),SE=as.numeric(w$error),
   API="TAM4.3-25::tam.wle and fixed-object person EAP/SD.EAP; no item calibration",new_item_calibrations=0,
   CPU_seconds=unname(sum((proc.time()-start)[1:2]))),"R_PERSON_RAW.json")
},error=function(e)save(list(error=conditionMessage(e),CPU_seconds=unname(sum((proc.time()-start)[1:2]))),"R_PERSON_FAILURE.json"))
