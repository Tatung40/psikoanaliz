# Independent Gaussian REML objective and optional glmmTMB; no duplicated Python engine.
args<-commandArgs(TRUE);folder<-args[1]
suppressPackageStartupMessages({library(jsonlite);library(lme4)})
cfg<-fromJSON(file.path(folder,"case.json"));d<-read.csv(file.path(folder,"data.csv"))
for(f in cfg$plan$facets)d[[f]]<-factor(d[[f]])
plan<-cfg$plan;terms<-plan$random_terms
X<-model.matrix(as.formula(paste("~1",paste(plan$fixed_terms,collapse="+"),sep=if(length(plan$fixed_terms))"+"else"")),d)
qrX<-qr(X);X<-X[,qrX$pivot[seq_len(qrX$rank)],drop=FALSE]
K<-lapply(terms,function(term){
 z<-interaction(d[strsplit(term,":",fixed=TRUE)[[1]]],drop=TRUE)
 outer(as.character(z),as.character(z),"==")*1
});K[[length(K)+1]]<-diag(nrow(d))
names(K)<-c(terms,plan$residual)
vc<-read.csv(file.path(folder,"variance.csv"));v<-setNames(vc$Variance,vc$source)[names(K)]
f<-function(v){
 V<-Reduce("+",Map("*",v,K));R<-chol(V);iv<-chol2inv(R)
 M<-crossprod(X,iv%*%X);Q<-iv-iv%*%X%*%solve(M,t(X)%*%iv)
 .5*((nrow(d)-ncol(X))*log(2*pi)+2*sum(log(diag(R)))+
     as.numeric(determinant(M,logarithm=TRUE)$modulus)+drop(crossprod(d$score,Q%*%d$score)))
}
exact<-f(v);objective_gap<-abs(exact+cfg$logLik)
result<-list(passed=objective_gap<=1e-6,exact_objective_gap=objective_gap,fixed_rank=ncol(X),
             glmmTMB_executed=FALSE,original699_changed=FALSE)
budget<-function(v){
 person<-unlist(plan$closure$p);fixed<-plan$fixed
 U<-R<-A<-0
 for(name in names(v)){
  fs<-unlist(plan$source_facets[[name]])
  value<-v[name]/prod(unlist(cfg$counts[setdiff(fs,person)]))
  if(name!=plan$residual&&"p"%in%fs&&all(fs%in%c(person,fixed)))U<-U+value
  else if(length(setdiff(fs,c(person,fixed)))){
   A<-A+value
   if("p"%in%fs)R<-R+value
  }
 }
 c("rho^2"=U/(U+R),"phi^2"=U/(U+A),relative_sem=sqrt(R),absolute_sem=sqrt(A))
}
expected<-unlist(cfg$coefficients[c("rho^2","phi^2","relative_sem","absolute_sem")])
if(length(expected)!=4L || !all(is.finite(expected))){
 # Retain independent objective evidence even when the G/D admissibility gate refuses.
 # This is still a failed registered coefficient case; no synthetic values or promotion.
 result$coefficient_refusal<-TRUE;result$passed<-FALSE
 write_json(result,file.path(folder,"R_RAW.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
 quit(status=1)
}
point_budget<-unname(budget(v));result$independent_budget_gap<-max(abs(point_budget-unname(expected)))
result$passed<-result$passed&&result$independent_budget_gap<=1e-8
if(cfg$gtheory){
 suppressPackageStartupMessages(library(gtheory))
 sources<-names(v);scaled<-v
 for(name in sources){
  facets<-plan$source_facets[[name]]
  divisor<-prod(unlist(cfg$counts[setdiff(facets,"p")]))
  scaled[name]<-v[name]/divisor
 }
 comp<-data.frame(source=ifelse(sources==plan$residual,"Residual",sources),var=as.numeric(scaled),n=1)
 class(comp)<-c("components","data.frame")
 answer<-gtheory::dstudy(comp,colname.objects="p")
 gaps<-abs(c(answer$generalizability,answer$dependability,answer$sem.rel,answer$sem.abs)-
             unlist(cfg$coefficients[c("rho^2","phi^2","relative_sem","absolute_sem")]))
 result$gtheory_gap<-max(gaps);result$gtheory_version<-as.character(packageVersion("gtheory"))
 result$passed<-result$passed&&max(gaps)<=1e-8
}
if(cfg$glmmTMB){
 suppressPackageStartupMessages(library(glmmTMB))
 formula<-as.formula(paste("score ~ 1 +",paste(c(plan$fixed_terms,paste0("(1|",terms,")")),collapse=" + ")))
 fit<-glmmTMB(formula,data=d,REML=TRUE,family=gaussian())
 components<-VarCorr(fit)$cond
 values<-setNames(vapply(components,function(x)unname(x[1,1]),0.),names(components))
 g<-v
 for(term in terms){
  name<-names(values)[vapply(names(values),function(n)setequal(strsplit(n,":",fixed=TRUE)[[1]],strsplit(term,":",fixed=TRUE)[[1]]),TRUE)]
  stopifnot(length(name)==1);g[term]<-values[name]
 }
 g[plan$residual]<-sigma(fit)^2
 gap<-max(abs(g-v));gate<-all(abs(g-v)<=2e-4+2e-4*abs(v))
 result$glmmTMB_executed<-TRUE;result$glmmTMB_variance_max_gap<-gap
 result$glmmTMB_budget_gap<-max(abs(unname(budget(g))-unname(expected)))
 result$passed<-result$passed&&result$glmmTMB_budget_gap<=2e-4
 result$glmmTMB_converged<-fit$fit$convergence==0&&isTRUE(fit$sdr$pdHess)
 result$passed<-result$passed&&gate&&result$glmmTMB_converged
 result$glmmTMB_version<-as.character(packageVersion("glmmTMB"))
}
write_json(result,file.path(folder,"R_RAW.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
if(!result$passed)quit(status=1)
