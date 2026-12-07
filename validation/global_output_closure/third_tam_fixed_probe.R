# One fixed-parameter TAM API compatibility probe, no optimizer and no new calibration.
args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(TAM);library(jsonlite)})
stopifnot(packageVersion("TAM")==numeric_version("4.3-25"))
save<-function(x,n)write_json(x,file.path(root,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
dir.create(root,recursive=TRUE,showWarnings=FALSE)
tryCatch({
 archived<-fromJSON("validation/global_output_closure/MASTER_MFRM_ARCHIVED_EVIDENCE.json")$proof
 point<-archived[["POINT.json"]];v<-point$point;levels<-point$levels
 raw<-read.csv("examples/mfrm/four_facet.csv",stringsAsFactors=FALSE)
 contexts<-expand.grid(item=levels$item,rater=levels$rater,facet1=levels$facet1,stringsAsFactors=FALSE)
 contexts<-contexts[order(contexts$item,contexts$rater,contexts$facet1),]
 persons<-sort(unique(raw$person_id));key<-function(x)apply(x,1,paste,collapse="|")
 ci<-match(key(raw[,c("item_id","rater_id","task_id")]),key(contexts))
 resp<-matrix(NA_real_,length(persons),nrow(contexts));resp[cbind(match(raw$person_id,persons),ci)]<-raw$score
 stopifnot(nrow(resp)==250,ncol(resp)==24,all(is.finite(resp)))
 colnames(resp)<-paste0("C",seq_len(ncol(resp)))
 contrast<-function(n)rbind(diag(n-1),-rep(1,n-1))
 X<-do.call(cbind,lapply(names(levels),function(name)contrast(length(levels[[name]]))[match(contexts[[name]],levels[[name]]),,drop=FALSE]))
 D<-ncol(X);K<-3;P<-D+K-1;A<-array(0,c(24,4,P));B<-array(0,c(24,4,1))
 T<-rbind(rep(0,K-1),-apply(contrast(K),2,cumsum))
 for(j in 1:24)for(k in 0:3){A[j,k+1,1:D]<- -k*X[j,];A[j,k+1,D+1:(K-1)]<-T[k+1,];B[j,k+1,1]<-k}
 dimnames(A)<-list(colnames(resp),as.character(0:3),paste0("coef",1:P))
 mu<-v[length(v)-1];variance<-exp(v[length(v)]);nodes<-seq(-6,6,length.out=61)
 fixed_args<-list(resp=resp,A=A,B=B,xsi.fixed=cbind(1:P,v[1:P]),
  beta.fixed=matrix(c(1,1,mu),nrow=1),variance.fixed=matrix(c(1,1,variance),nrow=1),
  est.variance=TRUE,constraint="cases",verbose=FALSE,
  control=list(nodes=nodes,snodes=0,maxiter=1,acceleration="none",progress=FALSE))
 baseline<-do.call(TAM::tam.mml,fixed_args)
 ridge_drift<-as.numeric(baseline$variance)-variance
 save(list(requested_variance=variance,returned_variance=as.numeric(baseline$variance),
  drift=ridge_drift,source="TAM::tam_mml_mstep_regression enforces variance.fixed then adds eps=1e-10",
  fixed_parameter_invariant_violated=abs(ridge_drift)>1e-12,new_calibrations=0),"FIXED_VARIANCE_RAW.json")
 # Documented userfct.variance imposes the intended exact all-fixed constraint.
 # No installed namespace or target likelihood is patched.
 fixed<-do.call(TAM::tam.mml,c(fixed_args,list(userfct.variance=function(x)matrix(variance,nrow=1))))
 drift<-max(abs(c(fixed$xsi$xsi-v[1:P],as.numeric(fixed$beta)-mu,as.numeric(fixed$variance)-variance)))
 tau<-c(v[D+1:(K-1)],-sum(v[D+1:(K-1)]));cum<-c(0,cumsum(tau));difficulty<-as.numeric(X%*%v[1:D]);prob<-array(0,c(24,4,61))
 for(j in 1:24){
  z<-outer(nodes-difficulty[j],0:3);z<-sweep(z,2,cum,"-");mx<-apply(z,1,max);p<-exp(z-mx);p<-p/rowSums(p);prob[j,,]<-t(p)
 }
 probability_gap<-max(abs(fixed$rprobs-prob));ll<- -fixed$ic$deviance/2
 existing<-archived[["Native_INFORMATION.json"]]$TAM_uniform61$logLik
 ll_gap<-abs(ll-existing);nodegap<-max(abs(as.numeric(fixed$theta)-nodes))
 gates<-list(fixed_parameter_drift=drift<=1e-12,probability=probability_gap<=1e-10,likelihood=ll_gap<=1e-6,nodes=nodegap<=1e-12)
 save(list(passed=all(unlist(gates)),gates=gates,TAM=as.character(packageVersion("TAM")),API="TAM::tam.mml with documented A/B and all xsi/beta/variance fixed; one E-step only",
  logLik=ll,existing_native_finite_grid_logLik=existing,likelihood_gap=ll_gap,probability_gap=probability_gap,
  fixed_parameter_drift=drift,node_gap=nodegap,all_parameters_fixed=TRUE,convergence_claim=FALSE,
  new_calibrations=0,baseline_fixed_variance_ridge_drift=ridge_drift,fixed_constructor_calls=2,no_TAM_failed_configuration_repeated=TRUE),"RAW.json")
},error=function(e)save(list(passed=FALSE,error=conditionMessage(e),new_calibrations=0,convergence_claim=FALSE),"RAW.json"))
