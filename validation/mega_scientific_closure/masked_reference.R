args<-commandArgs(TRUE);root<-args[1];name<-args[2];d<-file.path(root,name)
suppressPackageStartupMessages({library(mirt);library(numDeriv);library(mvtnorm);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),numDeriv=as.character(packageVersion("numDeriv")),mvtnorm=as.character(packageVersion("mvtnorm"))),file.path(d,"VERSIONS.json"),auto_unbox=TRUE)
tryCatch({
 py<-fromJSON(file.path(d,"Python.json"));stopifnot(isTRUE(py$preflight))
 cfg<-fromJSON(file.path(d,"settings.json"));meta<-fromJSON(file.path(d,"metadata.json"));dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE)
 write_json(list(mask=is.na(as.matrix(dat))),file.path(d,"R_MASK.json"),auto_unbox=TRUE,matrix="rowmajor")
 grid<-read.csv(file.path(d,"integration.csv"));nodes<-as.matrix(grid[,1:2]);weights<-grid$weight;J<-ncol(dat);C<-cfg$n_categories;binary<-name%in%c("Rasch","2PL");B<-if(binary)if(name=="Rasch")1 else 2 else if(name=="NRM")2*(C-1)else C-1+as.integer(name!="PCM")
 sv<-read.csv(file.path(d,"raw_parameters.csv"),check.names=FALSE);original_est_class<-class(sv$est);original_est_text<-as.character(sv$est);sv$est<-as.logical(toupper(original_est_text));stopifnot(!anyNA(sv$est));write_json(list(original_class=original_est_class,original_values=unique(original_est_text),logical_values=unique(sv$est),free=sum(sv$est)),file.path(d,"R_MASK_PARSE_AUDIT.json"),auto_unbox=TRUE);v<-as.numeric(py$center);stopifnot(length(v)==J*B+1,sum(sv$est)==length(v))
 mass<-function(rho){S<-matrix(c(1,rho,rho,1),2);lm<-log(weights)+dmvnorm(nodes,sigma=S,log=TRUE)-dmvnorm(nodes,sigma=diag(2),log=TRUE);z<-exp(lm-max(lm));z/sum(z)}
 den<-function(obj,Theta){stopifnot(max(abs(Theta-nodes))<=1e-12);mass(tanh(slot(obj,"par")[1]))}
 group<-createGroup(par=c(eta12=atanh(tail(v,1))),est=TRUE,den=den,nfact=2,standardize=FALSE)
 spec<-mirt.model(paste(vapply(1:2,function(q)paste0("F",q," = ",paste(which(cfg$pattern[,q]!=0),collapse=",")),""),collapse="\n"))
 type<-if(binary)"2PL"else if(name=="GRM")"graded"else"gpcm";base<-list(data=dat,model=spec,itemtype=type,customGroup=group,verbose=FALSE)
 if(name=="NRM")base$gpcm_mats<-lapply(seq_len(J),function(j){idx<-which(sv$item==names(dat)[j]&grepl("^ak",sv$name));matrix(sv$value[idx],C,2)})
 template<-do.call(mirt,c(base,list(pars="values")));original_values<-sv$value
 for(n in names(template))sv[[n]]<-switch(class(template[[n]])[1],numeric=as.numeric(sv[[n]]),integer=as.integer(sv[[n]]),logical=as.logical(sv[[n]]),character=as.character(sv[[n]]),stop("Unknown parameter column class"))
 attributes(sv)<-attributes(template);stopifnot(identical(sv$value,original_values))
 clean<-do.call(mirt,c(base,list(pars=sv,TOL=NaN,SE=FALSE,quadpts=15,technical=list(customTheta=nodes,MAXQUAD=20000))))
 stopifnot(max(abs(mod2values(clean)$value-original_values))<=1e-12,max(abs(unlist(extract.mirt(clean,"Prior"))-mass(tail(v,1))))<=1e-12)
 items<-lapply(seq_len(J),function(j)extract.item(clean,j));original<-lapply(items,function(o)slot(o,"par"))
 fields<-lapply(seq_len(J),function(j)sv$name[sv$item==names(dat)[j]]);free<-lapply(seq_len(J),function(j)which(sv$est[sv$item==names(dat)[j]]))
 stopifnot(all(vapply(seq_len(J),function(j)length(original[[j]])==length(fields[[j]])&&length(free[[j]])==B,TRUE)))
 blocks0<-matrix(v[-length(v)],J,B,byrow=TRUE)
 parsfun<-function(v){
  blocks<-matrix(v[-length(v)],J,B,byrow=TRUE)
  lapply(seq_len(J),function(j){
   z<-original[[j]];fn<-fields[[j]];block<-blocks[j,];q<-which(cfg$pattern[j,]!=0)
   if(identical(block,blocks0[j,]))return(z)
   if(binary){
    if(name=="2PL")z[fn==paste0("a",q)]<-block[1];z[fn=="d"]<-tail(block,1)
   }else if(name=="NRM"){
    for(k in seq_len(C-1)){z[fn==paste0("ak",k,"_",q)]<-block[k];z[fn==paste0("d",k)]<-block[C-1+k]}
   }else{
    a<-if(name=="PCM")1 else block[1];b<-if(name=="PCM")block else block[-1]
    if(name!="PCM")z[fn==paste0("a",q)]<-a
    ds<-if(name=="GRM")-a*b else -a*cumsum(b)
    for(k in seq_len(C-1))z[fn==paste0("d",k)]<-ds[k]
   };z
  })
 }
 # Exact bounded per-item probability cache; keys are serialized doubles, never rounded.
 patterns<-unique(as.matrix(dat));lookup<-match(apply(dat,1,paste,collapse=":"),apply(patterns,1,paste,collapse=":"));freq<-tabulate(lookup,nbins=nrow(patterns))
 cache<-new.env(hash=TRUE,parent=emptyenv());ncache<-0L;hits<-0L;misses<-0L
 getlog<-function(j,pars){
  if(identical(pars,original[[j]]))return(baselog[[j]])
  key<-paste0(j,":",paste(as.integer(serialize(pars,NULL,xdr=FALSE)),collapse="."))
  if(exists(key,envir=cache,inherits=FALSE)){hits<<-hits+1L;return(get(key,envir=cache))}
  item<-items[[j]];slot(item,"par")<-pars;p<-probtrace(item,nodes)
  stopifnot(all(is.finite(p)),all(p>0));lp<-log(p);misses<<-misses+1L
  if(ncache<8192L){assign(key,lp,envir=cache);ncache<<-ncache+1L};lp
 }
 baselog<-lapply(items,function(item){p<-probtrace(item,nodes);stopifnot(all(is.finite(p)),all(p>0));log(p)})
 baseline<-matrix(0,nrow(patterns),nrow(nodes))
 for(j in seq_len(J)){obs<-which(!is.na(patterns[,j]));baseline[obs,]<-baseline[obs,,drop=FALSE]+t(baselog[[j]][,patterns[obs,j]+1L,drop=FALSE])}
 fun<-function(v){
  pars<-parsfun(v);logs<-baseline
  for(j in seq_len(J))if(!identical(pars[[j]],original[[j]])){obs<-which(!is.na(patterns[,j]));logs[obs,]<-logs[obs,,drop=FALSE]+t((getlog(j,pars[[j]])-baselog[[j]])[,patterns[obs,j]+1L,drop=FALSE])}
  z<-sweep(logs,2,log(mass(tail(v,1))),"+");mx<-apply(z,1,max)
  sum(freq*(mx+log(rowSums(exp(z-mx)))))
 }
 start<-proc.time()[3];identity<-abs(fun(v)-meta$logLik);stopifnot(identity<=1e-6)
 score<-max(abs(grad(fun,v,method.args=list(d=.001,eps=.0001))))/nrow(dat)
 write_json(list(center=v,score_per_person=score,likelihood_identity=identity),file.path(d,"R_CENTER_DIAGNOSTICS.json"),auto_unbox=TRUE,digits=NA)
 stopifnot(score<=1e-5)
 sc<-pmax(abs(v),.1);u0<-rep(1,length(v));scaled<-function(u)fun(v+sc*(u-u0));H<-hessian(scaled,u0,method.args=list(d=.01,eps=.001,r=4))/outer(sc,sc);H2<-hessian(scaled,u0,method.args=list(d=.005,eps=.0005,r=4))/outer(sc,sc);info<- -H
 write_json(list(H=unname(H),H2=unname(H2)),file.path(d,"R_RAW_HESSIANS.json"),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
 cov<-solve(info)
 ev<-eigen(cov,symmetric=TRUE)$values
 write_json(list(covariance=unname(cov),eigenvalues=ev,condition=max(ev)/min(ev)),file.path(d,"R_RAW_COVARIANCE.json"),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
 stopifnot(min(ev)>0,max(ev)/min(ev)<=1e8)
 scale<-sqrt(abs(diag(info)));stability<-max(abs(H-H2)/outer(scale,scale));write_json(list(stability=stability),file.path(d,"R_STABILITY.json"),auto_unbox=TRUE,digits=NA);stopifnot(stability<=.001)
 map<-function(v)c(unlist(Map(function(p,ix)p[ix],parsfun(v),free)),atanh(tail(v,1)))
 A<-matrix(0,length(v),length(v))
 for(j in seq_len(J)){
  idx<-(j-1)*B+seq_len(B);block<-v[idx];T<-diag(B)
  if(name=="PCM")T<- -lower.tri(matrix(1,B,B),diag=TRUE)*1
  if(name %in% c("GPCM","GRM")){
   T<-matrix(0,B,B);T[1,1]<-1;b<-block[-1];a<-block[1]
   T[-1,1]<-if(name=="GRM")-b else -cumsum(b)
   T[-1,-1]<-if(name=="GRM")-a*diag(C-1)else -a*lower.tri(matrix(1,C-1,C-1),diag=TRUE)
  };A[idx,idx]<-T
 };A[length(v),length(v)]<-1/(1-tail(v,1)^2)
 jerr<-max(abs(A-jacobian(map,v)));stopifnot(jerr<=1e-8)
 center_error<-max(abs(map(v)-sv$value[sv$est]));stopifnot(center_error<=1e-12)
 drift<-max(vapply(seq_len(J),function(j)max(abs(slot(items[[j]],"par")-original[[j]])),0.));stopifnot(drift<=1e-12)
 trace<-lapply(items,function(item)unname(probtrace(item,nodes)))
 write_json(list(executed=TRUE,passed_preflight=TRUE,center=v,covariance=unname(cov),information=unname(info),SE=sqrt(diag(cov)),score_per_person=score,condition=max(ev)/min(ev),information_stability=stability,likelihood_identity=identity,Jacobian_gap=jerr,center_drift=drift,free_coordinate_center_gap=center_error,probability=trace,full_coordinates=length(v),free_R_mask=sv$est,seconds=unname(proc.time()[3]-start),cache=list(hits=hits,misses=misses,size=ncache,max=8192),new_item_calibrations=0,Monte_Carlo=0),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
},error=function(e){write_json(list(executed=TRUE,passed_preflight=FALSE,error=conditionMessage(e),new_item_calibrations=0,Monte_Carlo=0),file.path(d,"R_INFORMATION.json"),auto_unbox=TRUE)})
