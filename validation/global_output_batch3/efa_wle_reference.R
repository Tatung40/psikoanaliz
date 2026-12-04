args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
for(name in "EFA_fixed"){
 d<-file.path(root,name);dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE)
 cfg<-fromJSON(file.path(d,"settings.json"));pars<-read.csv(file.path(d,"evaluate_saved/parameters.csv"),check.names=FALSE)
 meta<-fromJSON(file.path(d,"evaluate_saved/metadata.json"));S<-as.matrix(meta$covariance)
 model<-mirt.model(cfg$syntax);sv<-mirt(dat,model,itemtype="gpcm",pars="values",verbose=FALSE)
 for(j in seq_len(ncol(dat))){
  idx<-which(sv$item==names(dat)[j])
  for(key in c("a1","a2")){
   dest<-idx[sv$name[idx]==key];stopifnot(length(dest)==1);sv$value[dest]<-pars[j,key]
  }
  # reference.R archives diff(d); native mirt needs cumulative category intercepts.
  increments<-as.numeric(unlist(pars[j,grep("^d",names(pars)),drop=FALSE],use.names=FALSE))
  cumulative<-c(0,cumsum(increments))
  for(cc in 0:(length(cumulative)-1)){
   dest<-idx[sv$name[idx]==paste0("d",cc)];stopifnot(length(dest)==1);sv$value[dest]<-cumulative[cc+1]
  }
  ak<-idx[grepl("^ak",sv$name[idx])];stopifnot(length(ak)==length(cumulative))
  sv$value[ak]<-0:(length(cumulative)-1);sv$est[ak]<-FALSE
 }
 for(j in 1:2)sv$value[sv$name==paste0("MEAN_",j)]<-0
 for(j in 1:2)for(k in 1:j){
  dest<-which(sv$name==paste0("COV_",j,k));if(!length(dest))dest<-which(sv$name==paste0("COV_",k,j))
  stopifnot(length(dest)==1);sv$value[dest]<-S[j,k]
 }
 sv$est<-FALSE # fixed-estimate reference: no triangular FREE loading mask, no optimization
 fit<-mirt(dat,model,itemtype="gpcm",pars=sv,TOL=NaN,SE=FALSE,quadpts=15,verbose=FALSE)
 drift<-max(abs(mod2values(fit)$value-sv$value));stopifnot(drift<=1e-12,!fit@Options$exploratory)
 group<-coef(fit,simplify=TRUE)$cov
 stopifnot(max(abs(group-S))<=1e-12)
 fsrc<-deparse(selectMethod(getFromNamespace("fscores.internal","mirt"),"SingleGroupClass"))
 stopifnot(any(grepl("rotateLambdas",fsrc,fixed=TRUE)),any(grepl("exploratory",fsrc,fixed=TRUE)))
 
 grid<-as.matrix(expand.grid(F1=c(-2,0,2),F2=c(-2,0,2)))
 write.csv(grid,file.path(d,"R_grid.csv"),row.names=FALSE)
 traces<-lapply(seq_len(ncol(dat)),function(j)unname(probtrace(extract.item(fit,j),grid)))
 write_json(traces,file.path(d,"R_probability.json"),digits=NA)
 mat<-function(x)do.call(rbind,lapply(x,unlist))
 expected<-fromJSON(file.path(d,"expected.json"),simplifyVector=FALSE)
 pp<-max(vapply(seq_along(traces),function(j) max(abs(traces[[j]]-mat(expected$probability[[j]]))),0.0))
 info<-lapply(seq_len(ncol(dat)),function(j)iteminfo(extract.item(fit,j),grid,multidim_matrix=TRUE))
 ii<-max(vapply(seq_along(info),function(j)max(vapply(seq_len(nrow(grid)),function(g)
  max(abs(info[[j]][[g]]-mat(expected$information[[j]][[g]]))),0.0)),0.0))
 stopifnot(pp<=1e-10,ii<=1e-8)
 write_json(list(probability_max=pp,information_max=ii,covariance_max=max(abs(group-S)),nonexploratory=!fit@Options$exploratory,actual_mirt=as.character(packageVersion("mirt")),rotation_branch_verified=TRUE),file.path(d,"preflight.json"),auto_unbox=TRUE,digits=NA)
 # Observational base::trace captures the Hessian returned by the actual
 # stats::nlm call. No objective, estimate, return value or package math is replaced.
 # mirt1.48's outer WLE branch does not forward return.acov to WLE.
 .GlobalEnv$.b2_capture<-list()
 trace("WLE",where=asNamespace("mirt"),print=FALSE,exit=quote({
  if(exists("estimate",inherits=FALSE)&&is.list(estimate)&&!is.null(estimate$hessian)){
   .GlobalEnv$.b2_capture[[length(.GlobalEnv$.b2_capture)+1L]]<-list(pattern=as.numeric(data[ID,]),theta=unname(estimate$estimate),hessian=unname(estimate$hessian),code=estimate$code)
  }
 }))
 ans<-tryCatch(
  fscores(fit,method="WLE",full.scores=TRUE,full.scores.SE=TRUE,rotate="none",quadpts=15,max_theta=6,theta_lim=c(-6,6),mean=rep(0,2),cov=S,gradtol=1e-9,steptol=1e-10,ndigit=15,iterlim=200,verbose=FALSE),
  finally=untrace("WLE",where=asNamespace("mirt")))
 codes<-attr(ans,"converge_info_code");if(is.null(codes))codes<-rep(1,nrow(ans))
 write.csv(as.data.frame(ans),file.path(d,"R_scores.csv"),row.names=FALSE)
 capture<-.GlobalEnv$.b2_capture
 write_json(capture,file.path(d,"R_actual_nlm_Hessians.json"),auto_unbox=TRUE,digits=NA)
 cv<-lapply(seq_len(nrow(dat)),function(i){
  match<-which(vapply(capture,function(z)identical(as.numeric(z$pattern),as.numeric(dat[i,])),TRUE))
  if(length(match)!=1L)return(matrix(NA_real_,2,2))
  record<-capture[[match]];stopifnot(max(abs(record$theta-ans[i,1:2]))<1e-10)
  value<-try(solve(record$hessian),silent=TRUE)
  if(inherits(value,"try-error"))return(matrix(NA_real_,2,2))
  stopifnot(max(abs(sqrt(diag(value))-ans[i,3:4]))<1e-8)
  value
 })
 tab<-do.call(rbind,lapply(seq_along(cv),function(i){
  g<-expand.grid(Row=1:2,Column=1:2);g$Person<-i;g$Value<-as.vector(cv[[i]]);g
 }))
 tab<-tab[order(tab$Person,tab$Row,tab$Column),];write.csv(tab,file.path(d,"R_covariance.csv"),row.names=FALSE)
 write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),API="mirt::fscores WLE; base::trace reads actual stats::nlm Hessian without changing calculation",rotation="none",source_exploratory=fit@Options$exploratory,nlm_ndigit=15,convergence_codes=as.integer(codes),parameter_drift=max(abs(mod2values(fit)$value-sv$value)),new_item_calibrations=0,Monte_Carlo=0),file.path(d,"R_report.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
}
