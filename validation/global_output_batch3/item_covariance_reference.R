args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
for(model in c("GRM","PCM","GPCM","NRM")){
 d<-file.path(root,model);if(!file.exists(file.path(d,"input.json")))next
 tryCatch({
  cfg<-fromJSON(file.path(d,"input.json"));cfg$coef<-as.data.frame(cfg$coef);dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE)
  K<-ncol(dat);C<-4L;itype<-switch(model,GRM="graded",PCM="gpcm",GPCM="gpcm",NRM="nominal")
  sv<-mirt(dat,1,itemtype=itype,pars="values",verbose=FALSE)
  for(i in seq_len(K))for(n in names(cfg$coef)){
   ix<-which(sv$item==names(dat)[i]&sv$name==n)
   if(length(ix)==1L)sv$value[ix]<-cfg$coef[i,n]
  }
  if(model=="PCM"){sv$value[sv$name=="a1"]<-1;sv$est[sv$name=="a1"]<-FALSE}
  if(model=="NRM"){
   sv$value[sv$name=="a1"]<-1;sv$est[sv$name=="a1"]<-FALSE
   sv$est[sv$name=="ak3"]<-TRUE
  }
  sv$value[sv$name=="MEAN_1"]<-0;sv$value[sv$name=="COV_11"]<-1
  sv$est[sv$name%in%c("MEAN_1","COV_11")]<-FALSE
  fit<-mirt(dat,1,itemtype=itype,pars=sv,quadpts=101,theta_lim=c(-6,6),
   TOL=NaN,SE=TRUE,SE.type="Richardson",verbose=FALSE,technical=list(info_if_converged=FALSE))
  V<-extract.mirt(fit,"vcov");center<-extract.mirt(fit,"parvec")
  groups<-lapply(strsplit(rownames(V),".",fixed=TRUE),function(z)as.integer(z[-1]))
  stopifnot(all(vapply(groups,function(z)length(z)==1L&&!anyNA(z),TRUE)))
  point<-vapply(groups,function(g)sv$value[match(g,sv$parnum)],0.)
  stopifnot(max(abs(center-point))<=1e-12,all(is.finite(V)))
  eigenvalues<-eigen(V,symmetric=TRUE)$values
  stopifnot(min(eigenvalues)>0,max(eigenvalues)/min(eigenvalues)<=1e8)
  # Discard R Richardson's shared-state perturbation; restore a distinct clean object.
  postSE_drift<-max(abs(mod2values(fit)$value-sv$value))
  clean<-mirt(dat,1,itemtype=itype,pars=sv,quadpts=101,theta_lim=c(-6,6),TOL=NaN,SE=FALSE,verbose=FALSE)
  stopifnot(max(abs(mod2values(clean)$value-sv$value))<=1e-12)
  map<-function(p){
   val<-sv$value;for(j in seq_along(groups))val[match(groups[[j]],sv$parnum)]<-p[j]
   get<-function(it,n)val[sv$item==names(dat)[it]&sv$name==n]
   a<-vapply(seq_len(K),function(i)get(i,"a1"),0.)
   if(model=="NRM"){
    A<-t(vapply(seq_len(K),function(i)a[i]*vapply(1:3,function(s)get(i,paste0("ak",s)),0.),numeric(3)))
    B<-t(vapply(seq_len(K),function(i)vapply(1:3,function(s)get(i,paste0("d",s)),0.),numeric(3)))
    return(c(as.vector(t(A)),as.vector(t(B))))
   }
   B<-t(vapply(seq_len(K),function(i){
    dd<-vapply(if(model=="GRM")1:3 else 0:3,function(s)get(i,paste0("d",s)),0.)
    if(model=="GRM")-dd/a[i] else -diff(dd)/a[i]
   },numeric(3)))
   if(model=="PCM")as.vector(t(B))else c(a,as.vector(t(B)))
  }
  target<-map(point);J<-matrix(0,length(target),length(point))
  for(j in seq_along(groups)){
   row<-sv[match(groups[[j]],sv$parnum),];i<-match(row$item,names(dat));if(is.na(i))stop("Unexpected latent coordinate")
   a<-sv$value[sv$item==names(dat)[i]&sv$name=="a1"];n<-row$name
   if(model=="NRM"){
    if(grepl("^ak[123]$",n))J[(i-1)*3+as.integer(sub("ak","",n)),j]<-a
    if(grepl("^d[123]$",n))J[K*3+(i-1)*3+as.integer(sub("d","",n)),j]<-1
   }else{
    offset<-if(model=="PCM")0L else K
    if(n=="a1"){J[i,j]<-1;J[offset+(i-1)*3+1:3,j]<- -target[offset+(i-1)*3+1:3]/a}
    if(grepl("^d",n)){
     s<-as.integer(sub("d","",n))
     if(s>=1)J[offset+(i-1)*3+s,j]<- -1/a
     if(model!="GRM"&&s<3)J[offset+(i-1)*3+s+1,j]<-1/a
    }
   }
  }
  errs<-numeric()
  for(h0 in c(1e-5,5e-6)){
   Jn<-J*0
   for(j in seq_along(point)){
    h<-h0*max(1,abs(point[j]));up<-dn<-point;up[j]<-up[j]+h;dn[j]<-dn[j]-h
    Jn[,j]<-(map(up)-map(dn))/(2*h)
   }
   errs<-c(errs,max(abs(J-Jn)))
  }
  stopifnot(max(errs)<=1e-8)
  trace<-lapply(seq_len(K),function(i)unname(probtrace(extract.item(clean,i),matrix(c(-3,0,3)))))
  write_json(list(passed_preflight=TRUE,version=as.character(packageVersion("mirt")),center=unname(target),
   covariance=unname(J%*%V%*%t(J)),native_covariance=unname(V),native_labels=rownames(V),Jacobian=unname(J),
   center_max=max(abs(center-point)),postSE_state_drift=postSE_drift,restored_max=max(abs(mod2values(clean)$value-sv$value)),
   Jacobian_max=max(errs),probability=trace,logLik=extract.mirt(clean,"logLik"),
   new_calibrations=0,Monte_Carlo=0),file.path(d,"R_covariance.json"),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
 },error=function(e)write_json(list(passed_preflight=FALSE,error=conditionMessage(e),new_calibrations=0),file.path(d,"R_covariance.json"),auto_unbox=TRUE,digits=NA))
}
