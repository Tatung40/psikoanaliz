
args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite);library(numDeriv);library(nleqslv)})
stopifnot(as.character(packageVersion("mirt"))=="1.48",as.character(packageVersion("nleqslv"))=="3.3.7")
clock<-proc.time(); elapsed<-proc.time()[3]
for(name in c("M255_fixed","EFA_fixed")){
 d<-file.path(root,name);dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE)
 cfg<-fromJSON(file.path(d,"settings.json"));pars<-read.csv(file.path(d,"evaluate_saved/parameters.csv"),check.names=FALSE)
 meta<-fromJSON(file.path(d,"evaluate_saved/metadata.json"));S<-as.matrix(meta$covariance)
 sv<-mirt(dat,mirt.model(cfg$syntax),itemtype="gpcm",pars="values",verbose=FALSE)
 for(j in seq_len(ncol(dat))){
  idx<-which(sv$item==names(dat)[j])
  for(key in c("a1","a2"))sv$value[idx[sv$name[idx]==key]]<-pars[j,key]
  inc<-as.numeric(unlist(pars[j,grep("^d",names(pars)),drop=FALSE],use.names=FALSE));cum<-c(0,cumsum(inc))
  for(k in 0:(length(cum)-1))sv$value[idx[sv$name[idx]==paste0("d",k)]]<-cum[k+1]
  ak<-idx[grepl("^ak",sv$name[idx])];stopifnot(length(ak)==length(cum));sv$value[ak]<-0:(length(cum)-1)
 }
 for(j in 1:2)sv$value[sv$name==paste0("MEAN_",j)]<-0
 for(j in 1:2)for(k in 1:j){
  dest<-which(sv$name==paste0("COV_",j,k));if(!length(dest))dest<-which(sv$name==paste0("COV_",k,j))
  stopifnot(length(dest)==1);sv$value[dest]<-S[j,k]
 }
 sv$est<-FALSE
 fit<-mirt(dat,mirt.model(cfg$syntax),itemtype="gpcm",pars=sv,TOL=NaN,SE=FALSE,quadpts=15,verbose=FALSE)
 drift<-max(abs(mod2values(fit)$value-sv$value));stopifnot(drift<=1e-12,!fit@Options$exploratory)
 items<-lapply(seq_len(ncol(dat)),function(j)extract.item(fit,j))
 grid<-as.matrix(expand.grid(F1=c(-2,0,2),F2=c(-2,0,2)))
 write_json(lapply(items,function(it)unname(probtrace(it,grid))),file.path(d,"R_probability.json"),digits=NA)
 write_json(list(mirt=as.character(packageVersion("mirt")),nleqslv=as.character(packageVersion("nleqslv")),R=R.version.string,drift=drift,latent_covariance=coef(fit,simplify=TRUE)$cov,nonexploratory=!fit@Options$exploratory),file.path(d,"R_CONFIG.json"),digits=NA,auto_unbox=TRUE)
 records<-list()
 for(i in seq_len(nrow(dat))){
  if(proc.time()[3]-elapsed>1750)stop("Prospective WLE wall bound reached")
  y<-as.numeric(dat[i,]);obs<-which(is.finite(y)&y>=0)
  fun<-function(t){
   if(any(!is.finite(t))||any(abs(t)>6))stop("Outside original score domain")
   tt<-matrix(t,1,2);loss<-0;I<-matrix(0,2,2)
   for(j in obs){
    p<-as.numeric(probtrace(items[[j]],tt));stopifnot(all(is.finite(p)),all(p>0))
    loss<-loss-log(p[y[j]+1]);I<-I+iteminfo(items[[j]],tt,multidim_matrix=TRUE)
   }
   ev<-eigen(I,symmetric=TRUE,only.values=TRUE)$values
   stopifnot(min(ev)>0,max(ev)/min(ev)<=1e8)
   loss-.5*as.numeric(determinant(I,logarithm=TRUE)$modulus)
  }
  g<-function(t)numDeriv::grad(fun,t,method="Richardson",method.args=list(d=1e-3,eps=1e-4))
  rec<-tryCatch({
   z<-nleqslv(c(0,0),g,method="Newton",global="dbldog",control=list(maxit=200,ftol=1e-9,xtol=1e-10,allowSingular=FALSE))
   H<-numDeriv::hessian(fun,z$x,method="Richardson",method.args=list(d=1e-3,eps=1e-4))
   list(theta=z$x,code=z$termcd,message=z$message,iterations=z$iter,objective=fun(z$x),gradient=g(z$x),Hessian=H)
  },error=function(e)list(error=conditionMessage(e)))
  records[[i]]<-rec
  write_json(records,file.path(d,"R_ROOTS_RAW.json"),digits=NA,auto_unbox=TRUE,null="null",pretty=TRUE)
 }
 write_json(list(CPU_seconds=unname(sum((proc.time()-clock)[1:2])),elapsed_seconds=unname(proc.time()[3]-elapsed),calibrations=0,Monte_Carlo=0),file.path(d,"TIMING.json"),digits=NA,auto_unbox=TRUE)
}
