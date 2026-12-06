
suppressPackageStartupMessages({library(plink);library(numDeriv);library(jsonlite)})
stopifnot(gsub("-",".",as.character(packageVersion("plink")))=="1.5.1")
root<-"validation-output/master/pcm_link";t<-proc.time()
tryCatch({
 ps<-lapply(c("X","Y"),function(f)fromJSON(file.path(root,f,"Python_INFORMATION.json")))
 rs<-lapply(c("X","Y"),function(f)fromJSON(file.path(root,f,"R_INFORMATION.json")))
 p<-lapply(ps,function(z)as.numeric(z$center));J<-8L
 mats<-lapply(p,function(v)cbind(a=1,matrix(v,J,3,byrow=TRUE)))
 pm<-as.poly.mod(J,"gpcm",list(seq_len(J)));pars<-as.irt.pars(list(X=mats[[1]],Y=mats[[2]]),common=cbind(seq_len(J),seq_len(J)),cat=list(rep(4,J),rep(4,J)),poly.mod=list(pm,pm),grp.names=c("X","Y"))
 z<-plink(pars,base.grp=2,D=1,method="MM")
 lc<-link.con(z);if(is.list(lc))lc<-lc[[1]];ab<-as.numeric(lc[1,]);names(ab)<-c("A","B")
 v<-unlist(p);B<-function(v)mean(v[24+seq_len(24)])-mean(v[seq_len(24)])
 # The exact unrounded PCM moment functional; differentiating rounded plink constants would be invalid.
 D<-matrix(jacobian(B,v),nrow=1);V<-matrix(0,48,48);V[1:24,1:24]<-rs[[1]]$covariance;V[25:48,25:48]<-rs[[2]]$covariance
 vb<-as.numeric(D%*%V%*%t(D));stopifnot(ab["A"]==1,abs(ab["B"]-B(v))<=1e-5,max(abs(D-c(rep(-1/24,24),rep(1/24,24))))<=1e-8,vb>0)
 write_json(list(passed=TRUE,A=ab["A"],B=B(v),plink_B=ab["B"],SE_B=sqrt(vb),var_B=vb,Jacobian=unname(D),Jacobian_gap=max(abs(D-c(rep(-1/24,24),rep(1/24,24)))),CPU_seconds=unname(sum((proc.time()-t)[1:2])),full_form_ML_covariance=TRUE,independent_cohorts=TRUE,package=as.character(packageVersion("plink")),no_package_SE_API_claim=TRUE,no_interval_coverage_claim=TRUE),file.path(root,"R_MEAN_RAW.json"),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
},error=function(e)write_json(list(passed=FALSE,error=conditionMessage(e)),file.path(root,"R_MEAN_RAW.json"),auto_unbox=TRUE))
