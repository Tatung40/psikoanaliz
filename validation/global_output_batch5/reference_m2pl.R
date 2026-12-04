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
d<-file.path(root,"M2PL2D")
tryCatch({
 py<-fromJSON(file.path(d,"Python.json"))
 if(!isTRUE(py$preflight)){write_json(list(executed=FALSE,reason="Native stationarity preflight failed; no reference/refit"),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE)}else{
  dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE);cfg<-fromJSON(file.path(d,"settings.json"));grid<-read.csv(file.path(d,"integration.csv"));nodes<-as.matrix(grid[,1:2]);weights<-grid$weight
  sv<-read.csv(file.path(d,"raw_parameters.csv"),check.names=FALSE);v<-as.numeric(py$center);K<-ncol(dat)
  mass<-function(rho){S<-matrix(c(1,rho,rho,1),2);z<-log(weights)+dmvnorm(nodes,sigma=S,log=TRUE)-dmvnorm(nodes,sigma=diag(2),log=TRUE);z<-z-max(z);exp(z)/sum(exp(z))}
  density<-function(obj,Theta){stopifnot(max(abs(Theta-nodes))<1e-12);mass(tanh(slot(obj,"par")[1]))}
  group<-createGroup(par=c(eta12=atanh(v[2*K+1])),est=TRUE,den=density,nfact=2,standardize=FALSE)
  syntax<-paste(vapply(1:2,function(q)paste0("F",q," = ",paste(which(cfg$pattern[,q]!=0),collapse=",")),""),collapse="\n")
  model<-mirt.model(syntax);template<-mirt(dat,model,itemtype="2PL",customGroup=group,pars="values",verbose=FALSE)
  sv<-coerce_values(sv,template);original_values<-sv$value
  stopifnot(sum(sv$est)==length(v),length(v)==31)
  clean<-mirt(dat,model,itemtype="2PL",customGroup=group,pars=sv,TOL=NaN,SE=FALSE,quadpts=15,verbose=FALSE,technical=list(customTheta=nodes,MAXQUAD=20000))
  stopifnot(max(abs(mod2values(clean)$value-original_values))<=1e-12,max(abs(unlist(extract.mirt(clean,"Prior"))-mass(v[2*K+1])))<=1e-12)
  items<-lapply(seq_len(K),function(j)extract.item(clean,j));original<-lapply(items,function(item)slot(item,"par"))
  fun<-function(v){pars<-lapply(seq_len(K),function(j){z<-original[[j]];z[which(cfg$pattern[j,]!=0)]<-v[j];z[3]<-v[K+j];z});group_ll(items,nodes,mass(v[2*K+1]),as.matrix(dat),pars)}
  meta<-fromJSON(file.path(d,"metadata.json"));identity<-abs(fun(v)-meta$logLik);stopifnot(identity<=1e-6)
  score<-max(abs(grad(fun,v,method.args=list(d=.001,eps=.0001))))/nrow(dat);stopifnot(score<=1e-5)
  H<-hessian(fun,v,method.args=list(d=.01,eps=.001,r=4));H2<-hessian(fun,v,method.args=list(d=.005,eps=.0005,r=4));info<- -H;C<-solve(info);e<-eigen(C,symmetric=TRUE)$values;stopifnot(min(e)>0,max(e)/min(e)<=1e8)
  scale<-sqrt(abs(diag(info)));stability<-max(abs(H-H2)/outer(scale,scale));stopifnot(stability<=.001)
  map<-function(v)c(as.vector(rbind(v[seq_len(K)],v[K+seq_len(K)])),atanh(v[2*K+1]));J<-matrix(0,2*K+1,2*K+1)
  for(j in seq_len(K)){J[2*j-1,j]<-1;J[2*j,K+j]<-1};J[2*K+1,2*K+1]<-1/(1-v[2*K+1]^2)
  jerr<-max(abs(J-jacobian(map,v)));stopifnot(jerr<=1e-8)
  drift<-max(vapply(seq_len(K),function(j)max(abs(slot(items[[j]],"par")-original[[j]])),0.));stopifnot(drift<=1e-12)
  trace<-lapply(items,function(item)unname(probtrace(item,rbind(c(-2,-2),c(0,0),c(2,2)))))
  write_json(list(executed=TRUE,passed_preflight=TRUE,center=v,covariance=unname(C),information=unname(info),score_per_person=score,condition=max(e)/min(e),likelihood_identity=identity,information_stability=stability,Jacobian_gap=jerr,center_drift=drift,probability=trace,full_coordinates=2*K+1,latent_nuisance="rho12",new_calibrations=0),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
 }
},error=function(e)write_json(list(executed=TRUE,passed_preflight=FALSE,error=conditionMessage(e)),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE))
