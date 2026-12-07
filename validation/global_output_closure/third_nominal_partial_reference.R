args<-commandArgs(TRUE);d<-args[1];name<-args[2]
suppressPackageStartupMessages({library(mirt);library(numDeriv);library(mvtnorm);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
save<-function(x,f)write_json(x,file.path(d,f),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
save(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),numDeriv=as.character(packageVersion("numDeriv")),mvtnorm=as.character(packageVersion("mvtnorm"))),"VERSIONS.json")
tryCatch({
 py<-fromJSON(file.path(d,"Python.json"));stopifnot(isTRUE(py$preflight))
 cfg<-fromJSON(file.path(d,"settings.json"));meta<-fromJSON(file.path(d,"metadata.json"));dat<-as.matrix(read.csv(file.path(d,"data.csv"),check.names=FALSE));grid<-read.csv(file.path(d,"integration.csv"))
 nodes<-as.matrix(grid[,1:3]);weights<-grid$weight;J<-ncol(dat);C<-cfg$n_categories;binary<-name%in%c("Rasch","2PL");B<-if(name=="NRM")2*(C-1)else if(binary)if(name=="Rasch")1 else 2 else C-1+as.integer(name!="PCM")
 v<-as.numeric(py$center);stopifnot(name=="NRM",length(v)==J*B+3)
 sigma<-function(r){S<-diag(3);S[1,2]<-S[2,1]<-r[1];S[1,3]<-S[3,1]<-r[2];S[2,3]<-S[3,2]<-r[3];stopifnot(min(eigen(S,symmetric=TRUE,only.values=TRUE)$values)>0);S}
 encode<-function(r){L<-t(chol(sigma(r)));L<-L/diag(L);c(L[2,1],L[3,1],L[3,2])}
 decode<-function(e){L<-diag(3);L[2,1]<-e[1];L[3,1]<-e[2];L[3,2]<-e[3];S<-tcrossprod(L);S/outer(sqrt(diag(S)),sqrt(diag(S)))}
 logmass<-function(r){z<-log(weights)+dmvnorm(nodes,sigma=sigma(r),log=TRUE)-dmvnorm(nodes,sigma=diag(3),log=TRUE);m<-max(z);z-(m+log(sum(exp(z-m))))}
 density<-function(obj,Theta){stopifnot(max(abs(Theta-nodes))<=1e-12);S<-decode(slot(obj,"par"));exp(logmass(c(S[1,2],S[1,3],S[2,3])))}
 group<-createGroup(par=setNames(encode(tail(v,3)),c("eta21","eta31","eta32")),est=rep(TRUE,3),den=density,nfact=3,standardize=FALSE)
 spec<-mirt.model(paste(vapply(1:3,function(q)paste0("F",q," = ",paste(which(cfg$pattern[,q]!=0),collapse=",")),""),collapse="\n"))
 type<-if(binary)"2PL"else if(name=="GRM")"graded"else"gpcm";base<-list(data=dat,model=spec,itemtype=type,customGroup=group,verbose=FALSE)
 base$gpcm_mats<-lapply(seq_len(J),function(j){z<-matrix(0,C,3);q<-which(cfg$pattern[j,]!=0);z[-1,q]<-v[(j-1)*B+seq_len(C-1)];z})
 template<-do.call(mirt,c(base,list(pars="values")));sv<-template;sv$est[]<-FALSE
 for(j in seq_len(J)){
  ix<-sv$item==colnames(dat)[j];q<-which(cfg$pattern[j,]!=0);block<-v[(j-1)*B+seq_len(B)]
  for(axis in 1:3){ai<-ix&sv$name==paste0("a",axis);sv$value[ai]<-as.numeric(axis==q)
   for(k in 0:(C-1)){ki<-ix&sv$name==paste0("ak",k,"_",axis);sv$value[ki]<-if(axis==q&&k>0)block[k]else 0;sv$est[ki]<-axis==q&&k>0;sv$lbound[ki]<-if(axis==q&&k>0)-5 else 0;sv$ubound[ki]<-if(axis==q&&k>0)5 else 0}}
  for(k in 0:(C-1)){di<-ix&sv$name==paste0("d",k);sv$value[di]<-if(k==0)0 else block[C-1+k];sv$est[di]<-k>0;sv$lbound[di]<-if(k==0)0 else -6;sv$ubound[di]<-if(k==0)0 else 6}
 }
 gi<-sv$item=="GROUP";stopifnot(sum(gi)==3);sv$value[gi]<-encode(tail(v,3));sv$est[gi]<-TRUE
 stopifnot(sum(sv$est)==length(v),all(sv$prior.type=="none"));write.csv(sv,file.path(d,"raw_parameters.csv"),row.names=FALSE)
 original_values<-sv$value
 for(n in names(template))sv[[n]]<-switch(class(template[[n]])[1],numeric=as.numeric(sv[[n]]),integer=as.integer(sv[[n]]),logical=as.logical(sv[[n]]),character=as.character(sv[[n]]),stop("Unknown class"))
 attributes(sv)<-attributes(template);stopifnot(identical(sv$value,original_values))
 clean<-do.call(mirt,c(base,list(pars=sv,TOL=NaN,SE=FALSE,quadpts=15,technical=list(customTheta=nodes,MAXQUAD=20000))))
 stopifnot(max(abs(mod2values(clean)$value-original_values))<=1e-12,max(abs(unlist(extract.mirt(clean,"Prior"))-exp(logmass(tail(v,3)))))<=1e-12)
 items<-lapply(seq_len(J),function(j)extract.item(clean,j));original<-lapply(items,function(x)slot(x,"par"));fields<-lapply(seq_len(J),function(j)sv$name[sv$item==colnames(dat)[j]]);free<-lapply(seq_len(J),function(j)which(sv$est[sv$item==colnames(dat)[j]]))
 stopifnot(all(vapply(seq_len(J),function(j)length(original[[j]])==length(fields[[j]])&&length(free[[j]])==B,TRUE)))
 blocks0<-matrix(v[-((length(v)-2):length(v))],J,B,byrow=TRUE)
 parsfun<-function(v){
  blocks<-matrix(head(v,-3),J,B,byrow=TRUE)
  lapply(seq_len(J),function(j){
   z<-original[[j]];fn<-fields[[j]];block<-blocks[j,];q<-which(cfg$pattern[j,]!=0)
   if(identical(block,blocks0[j,]))return(z)
   if(name=="NRM"){for(k in seq_len(C-1)){z[fn==paste0("ak",k,"_",q)]<-block[k];z[fn==paste0("d",k)]<-block[C-1+k]}}
   else if(binary){if(name=="2PL")z[fn==paste0("a",q)]<-block[1];z[fn=="d"]<-tail(block,1)}
   else{
    a<-if(name=="PCM")1 else block[1];b<-if(name=="PCM")block else block[-1]
    if(name!="PCM")z[fn==paste0("a",q)]<-a
    ds<-if(name=="GRM")-a*b else-a*cumsum(b)
    for(k in seq_len(C-1))z[fn==paste0("d",k)]<-ds[k]
   };z
  })
 }
 patterns<-unique(dat);lookup<-match(apply(dat,1,paste,collapse=":"),apply(patterns,1,paste,collapse=":"));freq<-tabulate(lookup,nbins=nrow(patterns));N<-nrow(patterns)
 pts<-lapply(1:3,function(q)sort(unique(nodes[,q])));stopifnot(all(lengths(pts)==15),nrow(nodes)==3375)
 smallnodes<-do.call(cbind,pts);ix<-sapply(1:3,function(q)match(nodes[,q],pts[[q]]));groups<-vapply(seq_len(J),function(j)which(cfg$pattern[j,]!=0),1L)
 basep<-lapply(items,function(o)probtrace(o,smallnodes));fullp<-lapply(items,function(o)probtrace(o,nodes))
 pure_error<-max(vapply(seq_len(J),function(j)max(abs(fullp[[j]]-basep[[j]][ix[,groups[j]],,drop=FALSE])),0.))
 stopifnot(pure_error<=1e-10,all(vapply(basep,function(p)all(is.finite(p))&&all(p>0),TRUE)))
 saveRDS(fullp,file.path(d,"R_PROBABILITY_FULL.rds"))
 log0<-lapply(basep,log);logs0<-matrix(0,N,3375)
 for(j in seq_len(J)){obs<-which(!is.na(patterns[,j]));logs0[obs,]<-logs0[obs,,drop=FALSE]+t(log0[[j]][ix[,groups[j]],patterns[obs,j]+1L,drop=FALSE])}
 lm0<-logmass(tail(v,3));z<-sweep(logs0,2,lm0,"+");mx<-apply(z,1,max);norm<-mx+log(rowSums(exp(z-mx)));posterior<-exp(z-norm);LL0<-sum(freq*norm)
 cache<-new.env(hash=TRUE,parent=emptyenv());ncache<-0L
 # Exact rho-reweighted posterior marginal, not an independence approximation.
 marginal<-function(r,dims){
  key<-paste(c(paste(as.integer(serialize(r,NULL,xdr=FALSE)),collapse="."),dims),collapse=":")
  if(exists(key,envir=cache,inherits=FALSE))return(get(key,envir=cache))
  W<-sweep(posterior,2,exp(logmass(r)-lm0),"*")
  if(!length(dims))out<-rowSums(W)else{
   keyindex<-if(length(dims)==1)ix[,dims]else (ix[,dims[1]]-1)*15+ix[,dims[2]]
   out<-t(rowsum(t(W),group=keyindex,reorder=TRUE))
  }
  if(ncache<128L){assign(key,out,envir=cache);ncache<<-ncache+1L};out
 }
 pcache<-new.env(hash=TRUE,parent=emptyenv());pn<-0L
 getlog<-function(j,pars){
  if(identical(pars,original[[j]]))return(log0[[j]])
  key<-paste0(j,":",paste(as.integer(serialize(pars,NULL,xdr=FALSE)),collapse="."))
  if(exists(key,envir=pcache,inherits=FALSE))return(get(key,envir=pcache))
  item<-items[[j]];slot(item,"par")<-pars;p<-probtrace(item,smallnodes);stopifnot(all(is.finite(p)),all(p>0));out<-log(p)
  if(pn<8192L){assign(key,out,envir=pcache);pn<<-pn+1L};out
 }
 direct<-function(v){
  pars<-parsfun(v);logs<-matrix(0,N,3375)
  for(j in seq_len(J)){item<-items[[j]];slot(item,"par")<-pars[[j]];p<-probtrace(item,nodes);stopifnot(all(p>0));obs<-which(!is.na(patterns[,j]));logs[obs,]<-logs[obs,,drop=FALSE]+t(log(p[,patterns[obs,j]+1L,drop=FALSE]))}
  z<-sweep(logs,2,logmass(tail(v,3)),"+");mx<-apply(z,1,max);sum(freq*(mx+log(rowSums(exp(z-mx)))))
 }
 fun<-function(v){
  pars<-parsfun(v);changed<-which(!vapply(seq_len(J),function(j)identical(pars[[j]],original[[j]]),TRUE));dims<-sort(unique(groups[changed]))
  if(length(dims)>2)return(direct(v))
  delta<-lapply(dims,function(q)matrix(0,N,15));names(delta)<-as.character(dims)
  for(j in changed){q<-as.character(groups[j]);obs<-which(!is.na(patterns[,j]));delta[[q]][obs,]<-delta[[q]][obs,,drop=FALSE]+t((getlog(j,pars[[j]])-log0[[j]])[,patterns[obs,j]+1L,drop=FALSE])}
  M<-marginal(tail(v,3),dims)
  z<-if(!length(dims))M else if(length(dims)==1)rowSums(M*exp(delta[[1]]))else rowSums(M*exp(delta[[1]][,rep(1:15,each=15),drop=FALSE]+delta[[2]][,rep(1:15,times=15),drop=FALSE]))
  stopifnot(all(is.finite(z)),all(z>0));LL0+sum(freq*log(z))
 }
 start<-proc.time()[3];identity<-abs(fun(v)-meta$logLik);acceleration<-max(vapply(c(-1,1),function(sign){u<-v+sign*1e-4*seq(-1,1,length.out=length(v));abs(fun(u)-direct(u))},0.))
 for(pair in list(c(1,5*B+1),c(1,length(v)-2),c(length(v)-2,length(v)-1)))for(sign in c(-1,1)){u<-v;u[pair]<-u[pair]+sign*1e-4;acceleration<-max(acceleration,abs(fun(u)-direct(u)))}
 stopifnot(identity<=1e-6,acceleration<=1e-8)
 score<-max(abs(grad(fun,v,method.args=list(d=.001,eps=.0001))))/nrow(dat)
 save(list(center=v,score_per_person=score,likelihood_identity=identity,acceleration_identity=acceleration),"R_CENTER_DIAGNOSTICS.json");stopifnot(score<=1e-5)
 sc<-pmax(abs(v),.1);u0<-rep(1,length(v));scaled<-function(u)fun(v+sc*(u-u0))
 H<-hessian(scaled,u0,method.args=list(d=.01,eps=.001,r=4))/outer(sc,sc);H2<-hessian(scaled,u0,method.args=list(d=.005,eps=.0005,r=4))/outer(sc,sc);info<- -H
 save(list(H=unname(H),H2=unname(H2)),"R_RAW_HESSIANS.json");cov<-solve(info);ev<-eigen(cov,symmetric=TRUE)$values;save(list(covariance=unname(cov),eigenvalues=ev),"R_RAW_COVARIANCE.json");stopifnot(min(ev)>0,max(ev)/min(ev)<=1e8)
 scale<-sqrt(abs(diag(info)));stability<-max(abs(H-H2)/outer(scale,scale));save(list(stability=stability),"R_STABILITY.json");stopifnot(stability<=.001)
 map<-function(v)c(unlist(Map(function(p,ix)p[ix],parsfun(v),free)),encode(tail(v,3)))
 A<-matrix(0,length(v),length(v))
 for(j in seq_len(J)){
  idx<-(j-1)*B+seq_len(B);block<-v[idx];T<-diag(B)
  if(name=="PCM")T<- -lower.tri(matrix(1,B,B),diag=TRUE)*1
  if(name%in%c("GPCM","GRM")){
   T<-matrix(0,B,B);T[1,1]<-1;b<-block[-1];a<-block[1];T[-1,1]<-if(name=="GRM")-b else-cumsum(b)
   T[-1,-1]<-if(name=="GRM")-a*diag(C-1)else-a*lower.tri(matrix(1,C-1,C-1),diag=TRUE)
  };A[idx,idx]<-T
 }
 r<-tail(v,3);a<-r[1];b<-r[2];c<-r[3];l<-sqrt(1-a*a);k<-(c-a*b)/l;m<-sqrt(1-b*b-k*k)
 dk<-c(-b/l+(c-a*b)*a/l^3,-a/l,1/l);dm<-(-c(0,b,0)-k*dk)/m
 T<-rbind(c((1-a*a)^(-1.5),0,0),c(0,1,0)/m-b*dm/m^2,dk/m-k*dm/m^2)
 ix3<-(length(v)-2):length(v);A[ix3,ix3]<-T;jerr<-max(abs(A-jacobian(map,v)));stopifnot(jerr<=1e-8)
 center_error<-max(abs(map(v)-sv$value[sv$est]));drift<-max(vapply(seq_len(J),function(j)max(abs(slot(items[[j]],"par")-original[[j]])),0.));stopifnot(center_error<=1e-12,drift<=1e-12)
 save(list(executed=TRUE,passed_preflight=TRUE,center=v,covariance=unname(cov),information=unname(info),SE=sqrt(diag(cov)),score_per_person=score,condition=max(ev)/min(ev),information_stability=stability,likelihood_identity=identity,Jacobian_gap=jerr,center_drift=drift,free_coordinate_center_gap=center_error,acceleration_identity=acceleration,full_probability_identity=pure_error,probability=basep,full_coordinates=length(v),free_R_mask=sv$est,seconds=unname(proc.time()[3]-start),Richardson_coordinates="centered affine unit coordinates, scale=max(abs(center),.1), full physical covariance via inverse scaling",new_item_calibrations=0,Monte_Carlo=0),"R_INFORMATION.json")
},error=function(e){save(list(executed=TRUE,passed_preflight=FALSE,error=conditionMessage(e),new_item_calibrations=0,Monte_Carlo=0),"R_INFORMATION.json")})
