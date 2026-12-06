
args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite);library(numDeriv);library(nleqslv)})
stopifnot(as.character(packageVersion("mirt"))=="1.48",as.character(packageVersion("nleqslv"))=="3.3.7")
clock<-proc.time(); elapsed<-proc.time()[3]
for(name in c("M255_native_partial","EFA_native_complete","EFA_native_partial")){
 d<-file.path(root,name);prior<-read_json(file.path(d,"R_ROOTS_RAW.json"),simplifyVector=FALSE);stopifnot(length(prior)==32)
 dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE)
 responses<-read.csv(file.path(d,"responses.csv"),check.names=FALSE)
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
 write_json(list(mirt=as.character(packageVersion("mirt")),solver="nleqslv exact canonical Jacobian; physical root through theta6tanh(u), archived independent R seed",R=R.version.string,drift=drift,latent_covariance=coef(fit,simplify=TRUE)$cov,nonexploratory=!fit@Options$exploratory),file.path(d,"R_CONFIG.json"),digits=NA,auto_unbox=TRUE)
 records<-list()
 for(i in seq_len(nrow(responses))){
  if(proc.time()[3]-elapsed>110)stop("Prospective WLE wall bound reached")
  y<-as.numeric(responses[i,]);obs<-which(is.finite(y)&y>=0)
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
  # Independent R probability moments and determinant derivatives.
  moments<-function(t){
   tt<-matrix(t,1,2);II<-matrix(0,2,2);JJ<-array(0,c(2,2,2));KK<-array(0,c(2,2,2,2));gg<-c(0,0)
   for(j in obs){
    pp<-as.numeric(probtrace(items[[j]],tt));cc<-0:(length(pp)-1);mu<-sum(pp*cc);zz<-cc-mu
    vv<-sum(pp*zz^2);k3<-sum(pp*zz^3);k4<-sum(pp*zz^4)-3*vv^2
    aa<-as.numeric(pars[j,c("a1","a2")]);outer<-tcrossprod(aa)
    gg<-gg+aa*(mu-y[j]);II<-II+vv*outer
    for(u in 1:2){JJ[,,u]<-JJ[,,u]+k3*aa[u]*outer
     for(v in 1:2)KK[,,u,v]<-KK[,,u,v]+k4*aa[u]*aa[v]*outer}
   }
   inv<-solve(II);HH<-II
   for(u in 1:2){
    gg[u]<-gg[u]-.5*sum(diag(inv%*%JJ[,,u]))
    for(v in 1:2)HH[u,v]<-HH[u,v]-.5*(sum(diag(inv%*%KK[,,u,v]))-sum(diag(inv%*%JJ[,,v]%*%inv%*%JJ[,,u])))
   }
   list(g=gg,H=(HH+t(HH))/2)
  }
  g<-function(t)moments(t)$g
  rec<-tryCatch({
   seed<-as.numeric(unlist(prior[[i]]$theta));stopifnot(length(seed)==2,all(is.finite(seed)),max(abs(seed))<6-1e-4)
   from_u<-function(u)6*tanh(u)
   gu<-function(u){theta<-from_u(u);fun(theta);g(theta)}
   ju<-function(u){theta<-from_u(u);moments(theta)$H%*%diag(as.numeric(6*(1-tanh(u)^2)),2)}
   z<-nleqslv(atanh(seed/6),gu,jac=ju,method="Newton",global="dbldog",control=list(maxit=200,ftol=1e-9,xtol=1e-10,allowSingular=FALSE))
   z$par<-from_u(z$x)
   H<-moments(z$par)$H
   # Differentiate the actual R objective/gradient in affine coordinates.
   s<-pmax(abs(z$par),.1)
   gn<-numDeriv::grad(function(u)fun(z$par+s*u),c(0,0),method="Richardson",method.args=list(eps=1e-3))/s
   hn<-numDeriv::jacobian(function(u)g(z$par+s*u),c(0,0),method="Richardson",method.args=list(eps=1e-3))%*%diag(1/s)
   list(theta=z$par,code=z$termcd,message=z$message,iterations=z$iter,previous_PORT_code=prior[[i]]$code,
        objective=fun(z$par),gradient=g(z$par),Hessian=H,
        independent_gradient_error=max(abs(gn-g(z$par))),
        independent_Hessian_error=max(abs(hn-H))/max(1,max(abs(H))))
  },error=function(e)list(error=conditionMessage(e)))
  records[[i]]<-rec
  write_json(records,file.path(d,"R_EXACT_ROOTS_RAW.json"),digits=NA,auto_unbox=TRUE,null="null",pretty=TRUE)
 }
 write_json(list(CPU_seconds=unname(sum((proc.time()-clock)[1:2])),elapsed_seconds=unname(proc.time()[3]-elapsed),calibrations=0,Monte_Carlo=0),file.path(d,"TIMING.json"),digits=NA,auto_unbox=TRUE)
}
