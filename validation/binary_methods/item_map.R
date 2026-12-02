args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48",requireNamespace("nloptr",quietly=TRUE))
grid<-read.csv(file.path(root,"integration.csv"))
manifest<-fromJSON(file.path(root,"map_manifest.json"),simplifyVector=FALSE)
for(case in manifest){
 if(Sys.getenv("COMMON_ONLY")=="1" && case$id!="1PL_common")next
 folder<-file.path(root,case$id);dat<-read.csv(file.path(folder,"data.csv"),check.names=FALSE);J<-ncol(dat)
 result<-tryCatch({
  fixed<-case$id=="1PL_fixed";common<-case$id=="1PL_common"
  mu<-if(common && Sys.getenv("COMMON_ONLY")=="1")-.25*(J-1)/J else 0
  sig<-if(common && Sys.getenv("COMMON_ONLY")=="1").5/sqrt(J) else .5
  constant<-if(common && Sys.getenv("COMMON_ONLY")=="1")J*dlnorm(1,0,.5,log=TRUE)-dlnorm(1,mu,sig,log=TRUE)else 0
  if(common && Sys.getenv("COMMON_ONLY")=="1"){
    z<-c(.1,.2,.5,1,2,5)
    original<-J*dlnorm(z,0,.5,log=TRUE);mapped<-dlnorm(z,mu,sig,log=TRUE)+constant
    g<-function(z,m,s)(-1-(log(z)-m)/s^2)/z
    h<-function(z,m,s)(1+(log(z)-m-1)/s^2)/z^2
    stopifnot(max(abs(original-mapped))<1e-10,max(abs(J*g(z,0,.5)-g(z,mu,sig)))<1e-10,max(abs(J*h(z,0,.5)-h(z,mu,sig)))<1e-10)
  }
  syntax<-paste0("F=1-",J,"\nPRIOR=(1-",J,",",if(fixed)"d,norm,0,2)" else paste0("a1,lnorm,",mu,",",format(sig,digits=17),")"))
  mod<-mirt.model(syntax);sv<-mirt(dat,mod,itemtype="2PL",pars="values",verbose=FALSE)
  sv$value[sv$name=="a1"]<-1;sv$value[sv$name=="d"]<-0
  if(fixed)sv$est[sv$name=="a1"]<-FALSE
  sv$lbound[sv$name=="a1"]<-.1;sv$ubound[sv$name=="a1"]<-5
  sv$lbound[sv$name=="d"]<- -30;sv$ubound[sv$name=="d"]<-30
  constraints<-if(common)list(sv$parnum[sv$name=="a1"]) else list()
  ai<-which(sv$name=="a1");di<-which(sv$name=="d")
  expand<-function(p,oa){
   full<-oa$longpars;full[oa$est]<-p
   getFromNamespace("longpars_constrain","mirt")(longpars=full,constrain=oa$constrain,nconstrain=oa$nconstrain)
  }
  ineq<-function(p,optim_args){v<-expand(p,optim_args);c(.1-v[ai],v[ai]-5,v[di]-6*v[ai],-v[di]-6*v[ai])}
  jac<-function(p,optim_args){
   zero<-p*0;base<-ineq(zero,optim_args)
   sapply(seq_along(p),function(j){u<-zero;u[j]<-1;ineq(u,optim_args)-base})
  }
  # Runtime preflight checks actual compressed mirt coordinates before each first M-step.
  checked<-FALSE
  audit_g<-function(p,optim_args){
   if(!checked){
    G<-jac(p,optim_args)
    stopifnot(max(abs(ineq(p+.001,optim_args)-ineq(p,optim_args)-G%*%rep(.001,length(p))))<1e-10)
    checked<<-TRUE
   }
   ineq(p,optim_args)
  }
  fit<-mirt(dat,mod,itemtype="2PL",pars=sv,constrain=constraints,quadpts=61,TOL=1e-8,
    SE=FALSE,verbose=FALSE,accelerate="none",optimizer="nloptr",
    technical=list(NCYCLES=1000,customTheta=matrix(grid$theta),customPriorFun=function(Theta,Etable)grid$weight),
    nloptr_args=list(eval_g_ineq=audit_g,eval_jac_g_ineq=jac,
      opts=list(algorithm="NLOPT_LD_SLSQP",xtol_rel=1e-10,maxeval=1000)))
  cf<-coef(fit,IRTpars=TRUE,simplify=TRUE)$items
  par<-data.frame(a=cf[,"a"],b=cf[,"b"])
  write.csv(par,file.path(folder,"R_items.csv"),row.names=FALSE)
  values<-mod2values(fit);write.csv(values,file.path(folder,"R_values.csv"),row.names=FALSE)
  list(executed=TRUE,converged=extract.mirt(fit,"converged"),iterations=extract.mirt(fit,"iterations"),
      logLik=extract.mirt(fit,"logLik"),logPrior=extract.mirt(fit,"logPrior")+constant,logPrior_native=extract.mirt(fit,"logPrior"),prior_normalization_constant=constant,
      R=R.version.string,mirt=as.character(packageVersion("mirt")),constraint_preflight=checked)
 },error=function(e)list(executed=FALSE,error=conditionMessage(e)))
 write_json(result,file.path(folder,"R_report.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
}
