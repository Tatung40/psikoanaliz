args<-commandArgs(TRUE);d<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite);library(numDeriv)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
save<-function(x,n)write_json(x,file.path(d,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
save(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),numDeriv=as.character(packageVersion("numDeriv"))),"R_VERSIONS.json")
tryCatch({
 cfg<-fromJSON(file.path(d,"CONFIG.json"));py<-fromJSON(file.path(d,"Python_INFORMATION.json"));stopifnot(isTRUE(py$preflight));dat<-as.matrix(read.csv(file.path(d,"data.csv"),check.names=FALSE));J<-ncol(dat);C<-cfg$n_categories;case<-cfg$case;binary<-case%in%c("1PL_fixed","1PL_common","2PL","3PL")
 grid<-read.csv(file.path(d,"integration.csv"));nodes<-matrix(grid$theta);w<-grid$weight;v<-as.numeric(py$center)
 unpack<-function(v){
  if(binary){
   if(cfg$fixed){a<-rep(1,J);b<-v;c<-rep(0,J)}else if(cfg$common){a<-rep(v[1],J);b<-v[-1];c<-rep(0,J)}else{a<-v[seq_len(J)];b<-v[J+seq_len(J)];c<-if(case=="3PL")v[2*J+seq_len(J)]else rep(0,J)}
  }else if(case=="NRM"){z<-matrix(v,J,2*(C-1),byrow=TRUE);a<-cbind(0,z[,seq_len(C-1),drop=FALSE]);b<-cbind(0,z[,C-1+seq_len(C-1),drop=FALSE]);c<-NULL}
  else if(case=="PCM"){a<-rep(1,J);b<-matrix(v,J,C-1,byrow=TRUE);c<-NULL}
  else{z<-matrix(v,J,C,byrow=TRUE);a<-z[,1];b<-z[,-1,drop=FALSE];c<-NULL}
  list(a=a,b=b,c=c)
 }
 type<-if(binary)if(case=="3PL")"3PL"else"2PL"else switch(case,GRM="graded",PCM="gpcm",GPCM="gpcm",NRM="nominal")
 sv<-mirt(dat,1,itemtype=type,pars="values",verbose=FALSE);point<-unpack(v)
 for(j in seq_len(J)){
  it<-colnames(dat)[j];ix<-sv$item==it
  sv$value[ix&sv$name=="a1"]<-if(case=="NRM")1 else point$a[j]
  if(binary){
   sv$value[ix&sv$name=="d"]<- -point$a[j]*point$b[j]
   if(case=="3PL")sv$value[ix&sv$name=="g"]<-point$c[j]
  }else if(case=="NRM"){
   for(k in 0:(C-1)){sv$value[ix&sv$name==paste0("ak",k)]<-point$a[j,k+1];sv$value[ix&sv$name==paste0("d",k)]<-point$b[j,k+1]}
  }else{
   ds<-if(case=="GRM")-point$a[j]*point$b[j,]else c(0,-point$a[j]*cumsum(point$b[j,]))
   keys<-if(case=="GRM")paste0("d",1:(C-1))else paste0("d",0:(C-1))
   for(k in seq_along(keys))sv$value[ix&sv$name==keys[k]]<-ds[k]
  }
 }
 sv$value[sv$name=="MEAN_1"]<-0;sv$value[sv$name=="COV_11"]<-1;sv$est[]<-FALSE;sv$prior.type<-"none";sv$prior_1<-sv$prior_2<-NA_real_
 clean<-mirt(dat,1,itemtype=type,pars=sv,TOL=NaN,SE=FALSE,quadpts=61,verbose=FALSE)
 stopifnot(max(abs(mod2values(clean)$value-sv$value))<=1e-12)

 rows<-which(rowSums(!is.na(dat))>0)
 evaluate<-function(q)fscores(clean,method="EAP",full.scores=TRUE,full.scores.SE=TRUE,verbose=FALSE,quadpts=q,theta_lim=c(-10,10),max_theta=10,mean=0,cov=matrix(1),leave_missing=TRUE)
 a<-evaluate(2001);b<-evaluate(4001);delta<-max(abs(a[rows,1:2]-b[rows,1:2]));stopifnot(is.finite(delta),delta<=1e-8,max(abs(mod2values(clean)$value-sv$value))<=1e-12)
 save(list(passed=TRUE,theta=a[,1],SD=a[,2],quadrature_delta=delta,center_drift=max(abs(mod2values(clean)$value-sv$value)),mask=is.na(dat),item_calibrations=0,API="mirt1.48::fscores EAP full.scores.SE; N01 ordinary fixed object, observed responses"),"R_EAP_RAW.json")
},error=function(e)save(list(passed=FALSE,error=conditionMessage(e)),"R_EAP_RAW.json"))
