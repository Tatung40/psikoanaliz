args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(numDeriv);library(jsonlite);library(mvtnorm)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),numDeriv=as.character(packageVersion("numDeriv")),mvtnorm=as.character(packageVersion("mvtnorm"))),file.path(root,"VERSIONS.json"),auto_unbox=TRUE)
coerce_values<-function(sv,template){
 original<-sv$value
 for(n in names(template))sv[[n]]<-switch(class(template[[n]])[1],numeric=as.numeric(sv[[n]]),integer=as.integer(sv[[n]]),logical=as.logical(sv[[n]]),character=as.character(sv[[n]]),stop("Unsupported column class"))
 attributes(sv)<-attributes(template);stopifnot(identical(sv$value,original));sv
}
group_ll<-function(items,nodes,mass,x,parameters){
 p<-lapply(seq_along(items),function(j){item<-items[[j]];slot(item,"par")<-parameters[[j]];probtrace(item,nodes)})
 logs<-matrix(0,nrow(x),nrow(nodes))
 for(j in seq_along(items))logs<-logs+t(log(p[[j]][,x[,j]+1L,drop=FALSE]))
 z<-sweep(logs,2L,log(mass),"+");mx<-apply(z,1L,max)
 sum(mx+log(rowSums(exp(z-mx))))
}
audit_prior<-NULL
for(case in if(Sys.getenv("B5_MIRT_ONLY")=="1")character()else c("1PL_common","2PL")){
 d<-file.path(root,case)
 tryCatch({
  dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE);sv<-read.csv(file.path(d,"R_values.csv"),check.names=FALSE);p<-read.csv(file.path(d,"R_items.csv"));K<-ncol(dat);common<-case=="1PL_common"
  grid<-read.csv(file.path(root,"integration.csv"));nodes<-matrix(grid$theta);mass<-grid$weight
  template<-mirt(dat,1,itemtype="2PL",pars="values",verbose=FALSE)
  sv<-coerce_values(sv,template);saved<-sv$value
  # Priors are removed ONLY from the frozen reference object's likelihood evaluation.
  # Posterior prior curvature below is actual stats::dlnorm, not upstream DerivativePriors.
  sv$prior.type<-"none";sv$prior_1<-sv$prior_2<-NA_real_
  constraints<-if(common)list(sv$parnum[sv$name=="a1"])else list()
  clean<-mirt(dat,1,itemtype="2PL",pars=sv,constrain=constraints,TOL=NaN,SE=FALSE,quadpts=61,verbose=FALSE,
   technical=list(customTheta=nodes,customPriorFun=function(Theta,Etable)mass))
  stopifnot(max(abs(mod2values(clean)$value-saved))<=1e-12)
  items<-lapply(seq_len(K),function(j)extract.item(clean,j));original<-lapply(items,function(item)slot(item,"par"))
  if(is.null(audit_prior)){
   derivative<-getFromNamespace("DerivativePriors","mirt");rows<-list()
   for(mu_sigma in list(c(0,.5),c(-.225,.158113883008419),c(.3,.8)))for(v in c(.2,.5,.927815519001692,1,1.64368566652517,2,4)){
    mu<-mu_sigma[1];s<-mu_sigma[2];f<-function(a)dlnorm(a,mu,s,log=TRUE)
    gn<-as.numeric(grad(f,v));hn<-as.numeric(hessian(f,v));g<- -(log(v)-mu)/(v*s*s)-1/v
    h<-(log(v)-mu-1)/(v*v*s*s)+1/(v*v)
    item<-items[[1]];pp<-slot(item,"par");pp[1]<-v;slot(item,"par")<-pp
    pt<-slot(item,"prior.type");pt[]<-0L;pt[1]<-2L;slot(item,"prior.type")<-pt
    z<-slot(item,"prior_1");z[1]<-mu;slot(item,"prior_1")<-z
    z<-slot(item,"prior_2");z[1]<-s;slot(item,"prior_2")<-z
    actual<-derivative(item,numeric(length(pp)),matrix(0,length(pp),length(pp)))
    rows[[length(rows)+1]]<-list(v=v,mu=mu,sigma=s,numeric_gradient=gn,numeric_Hessian=hn,correct_gradient=g,correct_Hessian=h,upstream_gradient=actual$grad[1],upstream_Hessian=actual$hess[1,1])
   }
   audit_prior<-list(version=as.character(packageVersion("mirt")),rows=rows,source=deparse(derivative),normal_numeric=as.numeric(hessian(function(b)dnorm(b,0,2,log=TRUE),.7)))
   write_json(audit_prior,file.path(root,"PRIOR_AUDIT.json"),auto_unbox=TRUE,digits=NA)
  }
  v<-if(common)c(p$a[1],p$b)else c(p$a,p$b)
  unpack<-function(v){a<-if(common)rep(v[1],K)else v[seq_len(K)];b<-if(common)v[-1]else v[K+seq_len(K)];list(a=a,b=b)}
  likelihood<-function(v){z<-unpack(v);pars<-lapply(seq_len(K),function(j){pp<-original[[j]];pp[1]<-z$a[j];pp[2]<- -z$a[j]*z$b[j];pp});group_ll(items,nodes,mass,as.matrix(dat),pars)}
  prior<-function(v)sum(dlnorm(unpack(v)$a,0,.5,log=TRUE))
  posterior<-function(v)likelihood(v)+prior(v)
  # Unchanged physical MAP objective; no parameter-density Jacobian.
  expected<-fromJSON(file.path(d,"expected.json"))$original
  likelihood_identity<-abs(likelihood(v)-expected$common_objective$R_logLik)
  posterior_identity<-abs(posterior(v)-expected$common_objective$R_logPosterior)
  stopifnot(max(likelihood_identity,posterior_identity)<=1e-6)
  H<-hessian(likelihood,v,method.args=list(d=.01,eps=.001,r=4))
  H2<-hessian(likelihood,v,method.args=list(d=.005,eps=.0005,r=4))
  z<-unpack(v);hp<-(log(z$a)-1)/(z$a^2*.25)+1/z$a^2
  P<-matrix(0,length(v),length(v));if(common)P[1,1]<-sum(hp)else diag(P)[seq_len(K)]<-hp
  info<- -H-P;direct<- -hessian(posterior,v,method.args=list(d=.01,eps=.001,r=4))
  C<-solve(info);e<-eigen(C,symmetric=TRUE)$values
  stopifnot(min(e)>0,max(e)/min(e)<=1e8)
  scale<-sqrt(abs(diag(info)));normgap<-function(A,B)max(abs(A-B)/outer(scale,scale))
  stability<-normgap(H,H2);direct_gap<-normgap(info,direct)
  stopifnot(stability<=.001,direct_gap<=.001)
  score<-max(abs(grad(posterior,v,method.args=list(d=.001,eps=.0001))))/nrow(dat);stopifnot(score<=1e-5)
  rmap<-function(v){z<-unpack(v);if(common)c(v[1],-z$a*z$b)else as.vector(rbind(z$a,-z$a*z$b))}
  J<-matrix(0,length(v),length(v))
  if(common){J[1,1]<-1;J[1+seq_len(K),1]<- -z$b;J[cbind(1+seq_len(K),1+seq_len(K))]<- -z$a}
  else for(j in seq_len(K)){J[2*j-1,j]<-1;J[2*j,j]<- -z$b[j];J[2*j,K+j]<- -z$a[j]}
  jerr<-max(abs(J-jacobian(rmap,v)));stopifnot(jerr<=1e-8)
  expand<-if(common){A<-matrix(0,2*K,K+1);A[seq_len(K),1]<-1;A[cbind(K+seq_len(K),1+seq_len(K))]<-1;A}else diag(2*K)
  final<-expand%*%C%*%t(expand)
  drift<-max(vapply(seq_len(K),function(j)max(abs(slot(items[[j]],"par")-original[[j]])),0.))
  center<-if(common)c(rep(v[1],K),v[-1])else v
  stopifnot(drift<=1e-12,max(abs(center-c(p$a,p$b)))<=1e-12)
  trace<-lapply(seq_len(K),function(j){item<-items[[j]];pp<-original[[j]];pp[1]<-p$a[j];pp[2]<- -p$a[j]*p$b[j];slot(item,"par")<-pp;unname(probtrace(item,matrix(c(-3,0,3))))})
  write_json(list(passed_preflight=TRUE,center=unname(center),covariance=unname(final),reduced_covariance=unname(C),likelihood_information=unname(-H),prior_information=unname(-P),posterior_information=unname(info),direct_information_gap=direct_gap,information_stability=stability,score_per_person=score,condition=max(e)/min(e),Jacobian=unname(J),Jacobian_gap=jerr,center_drift=drift,likelihood_identity=likelihood_identity,posterior_identity=posterior_identity,probability=trace,new_calibrations=0),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
 },error=function(e)write_json(list(passed_preflight=FALSE,error=conditionMessage(e)),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE))
}
d<-file.path(root,"MRasch2D")
tryCatch({
 py<-fromJSON(file.path(d,"Python.json"))
 if(!isTRUE(py$preflight)){write_json(list(executed=FALSE,reason="Native stationarity preflight failed; no reference/refit"),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE)}else{
  dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE);cfg<-fromJSON(file.path(d,"settings.json"));grid<-read.csv(file.path(d,"integration.csv"));nodes<-as.matrix(grid[,1:2]);weights<-grid$weight
  sv<-read.csv(file.path(d,"raw_parameters.csv"),check.names=FALSE);v<-as.numeric(py$center);K<-ncol(dat)
  mass<-function(rho){S<-matrix(c(1,rho,rho,1),2);z<-log(weights)+dmvnorm(nodes,sigma=S,log=TRUE)-dmvnorm(nodes,sigma=diag(2),log=TRUE);z<-z-max(z);exp(z)/sum(exp(z))}
  density<-function(obj,Theta){stopifnot(max(abs(Theta-nodes))<1e-12);mass(tanh(slot(obj,"par")[1]))}
  group<-createGroup(par=c(eta12=atanh(v[K+1])),est=TRUE,den=density,nfact=2,standardize=FALSE)
  syntax<-paste(vapply(1:2,function(q)paste0("F",q," = ",paste(which(cfg$pattern[,q]!=0),collapse=",")),""),collapse="\n")
  model<-mirt.model(syntax);template<-mirt(dat,model,itemtype="2PL",customGroup=group,pars="values",verbose=FALSE)
  sv<-coerce_values(sv,template);original_values<-sv$value
  clean<-mirt(dat,model,itemtype="2PL",customGroup=group,pars=sv,TOL=NaN,SE=FALSE,quadpts=15,verbose=FALSE,technical=list(customTheta=nodes,MAXQUAD=20000))
  stopifnot(max(abs(mod2values(clean)$value-original_values))<=1e-12,max(abs(unlist(extract.mirt(clean,"Prior"))-mass(v[K+1])))<=1e-12)
  items<-lapply(seq_len(K),function(j)extract.item(clean,j));original<-lapply(items,function(item)slot(item,"par"))
  fun<-function(v){pars<-lapply(seq_len(K),function(j){z<-original[[j]];z[3]<-v[j];z});group_ll(items,nodes,mass(v[K+1]),as.matrix(dat),pars)}
  meta<-fromJSON(file.path(d,"metadata.json"));identity<-abs(fun(v)-meta$logLik);stopifnot(identity<=1e-6)
  score<-max(abs(grad(fun,v,method.args=list(d=.001,eps=.0001))))/nrow(dat);stopifnot(score<=1e-5)
  H<-hessian(fun,v,method.args=list(d=.01,eps=.001,r=4));H2<-hessian(fun,v,method.args=list(d=.005,eps=.0005,r=4));info<- -H;C<-solve(info);e<-eigen(C,symmetric=TRUE)$values;stopifnot(min(e)>0,max(e)/min(e)<=1e8)
  scale<-sqrt(abs(diag(info)));stability<-max(abs(H-H2)/outer(scale,scale));stopifnot(stability<=.001)
  map<-function(v)c(v[seq_len(K)],atanh(v[K+1]));J<-diag(K+1);J[K+1,K+1]<-1/(1-v[K+1]^2)
  jerr<-max(abs(J-jacobian(map,v)));stopifnot(jerr<=1e-8)
  drift<-max(vapply(seq_len(K),function(j)max(abs(slot(items[[j]],"par")-original[[j]])),0.));stopifnot(drift<=1e-12)
  trace<-lapply(items,function(item)unname(probtrace(item,rbind(c(-2,-2),c(0,0),c(2,2)))))
  write_json(list(executed=TRUE,passed_preflight=TRUE,center=v,covariance=unname(C),information=unname(info),score_per_person=score,condition=max(e)/min(e),likelihood_identity=identity,information_stability=stability,Jacobian_gap=jerr,center_drift=drift,probability=trace,full_coordinates=K+1,latent_nuisance="rho12",new_calibrations=0),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
 }
},error=function(e)write_json(list(executed=TRUE,passed_preflight=FALSE,error=conditionMessage(e)),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE))
