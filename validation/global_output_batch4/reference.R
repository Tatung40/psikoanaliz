args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(kequate);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48",as.character(packageVersion("kequate"))=="1.6.4")
write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),kequate=as.character(packageVersion("kequate"))),file.path(root,"VERSIONS.json"),auto_unbox=TRUE)
for(case in c("1PL_fixed","1PL_common","2PL")){
 d<-file.path(root,case)
 tryCatch({
  dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE);sv<-read.csv(file.path(d,"R_values.csv"),check.names=FALSE)
  fixed<-case=="1PL_fixed";common<-case=="1PL_common";K<-ncol(dat)
  mu<-if(common)-.25*(K-1)/K else 0;sig<-if(common).5/sqrt(K)else .5
  syntax<-paste0("F=1-",K,"\nPRIOR=(1-",K,",",if(fixed)"d,norm,0,2)"else paste0("a1,lnorm,",mu,",",format(sig,digits=17),")"))
  mod<-mirt.model(syntax);grid<-read.csv(file.path(root,"integration.csv"))
  constraints<-if(common)list(sv$parnum[sv$name=="a1"])else list()
  fit<-mirt(dat,mod,itemtype="2PL",pars=sv,constrain=constraints,quadpts=61,TOL=NaN,SE=TRUE,SE.type="Richardson",verbose=FALSE,
   technical=list(info_if_converged=FALSE,customTheta=matrix(grid$theta),customPriorFun=function(Theta,Etable)grid$weight))
  V<-extract.mirt(fit,"vcov");center<-extract.mirt(fit,"parvec")
  groups<-lapply(strsplit(rownames(V),".",fixed=TRUE),function(z)as.integer(z[-1]))
  stopifnot(all(vapply(groups,function(g)length(g)>=1&&!anyNA(g),TRUE)))
  point<-vapply(groups,function(g){a<-sv$value[match(g,sv$parnum)];stopifnot(max(abs(a-a[1]))<=1e-12);a[1]},0.)
  stopifnot(length(center)==length(point),max(abs(center-point))<=1e-12,all(is.finite(V)))
  postSE_drift<-max(abs(mod2values(fit)$value-sv$value))
  clean<-mirt(dat,mod,itemtype="2PL",pars=sv,constrain=constraints,quadpts=61,TOL=NaN,SE=FALSE,verbose=FALSE,
   technical=list(customTheta=matrix(grid$theta),customPriorFun=function(Theta,Etable)grid$weight))
  stopifnot(max(abs(mod2values(clean)$value-sv$value))<=1e-12)
  map<-function(v){
   val<-sv$value;for(j in seq_along(groups))val[match(groups[[j]],sv$parnum)]<-v[j]
   a<-val[sv$name=="a1"];b<- -val[sv$name=="d"]/a
   if(fixed)b else c(a,b)
  }
  target<-map(point);J<-matrix(0,length(target),length(point));a<-sv$value[sv$name=="a1"]
  b<- -sv$value[sv$name=="d"]/a
  for(j in seq_along(groups))for(pn in groups[[j]]){
   row<-sv[match(pn,sv$parnum),];i<-match(row$item,names(dat));stopifnot(!is.na(i))
   if(row$name=="a1"){J[i,j]<-1;J[K+i,j]<- -b[i]/a[i]}
   if(row$name=="d")J[if(fixed)i else K+i,j]<- -1/a[i]
  }
  err<-0
  for(h0 in c(1e-5,5e-6))for(j in seq_along(point)){
   h<-h0*max(1,abs(point[j]));up<-dn<-point;up[j]<-up[j]+h;dn[j]<-dn[j]-h
   err<-max(err,max(abs(J[,j]-(map(up)-map(dn))/(2*h))))
  }
  stopifnot(err<=1e-8)
  write_json(list(passed=TRUE,center=unname(target),covariance=unname(J%*%V%*%t(J)),native_covariance=unname(V),labels=rownames(V),Jacobian=unname(J),Jacobian_max=err,postSE_state_drift=postSE_drift,
   probability=lapply(seq_len(K),function(i)unname(probtrace(extract.item(clean,i),matrix(c(-3,0,3))))),new_calibrations=0),file.path(d,"R_covariance.json"),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
 },error=function(e)write_json(list(passed=FALSE,error=conditionMessage(e)),file.path(d,"R_covariance.json"),auto_unbox=TRUE))
}
eu<-read.csv("validation/equating/fixtures/ctt_eg_unequal.csv")
fx<-tabulate(eu$score[eu$form=="X"]+1,21);fy<-tabulate(eu$score[eu$form=="Y"]+1,21)
for(k in c("gaussian","logistic","uniform"))tryCatch({
 fit<-kequate("EG",0:20,0:20,fx/sum(fx),fy/sum(fy),N=sum(fx),M=sum(fy),smoothed=FALSE,kernel=k)
 write_json(list(passed=TRUE,kernel=k,frequencyX=fx,frequencyY=fy,h=as.list(getH(fit)),equating=getEquating(fit),SEE=unname(getSee(fit))),file.path(root,paste0("kernel_",k,".json")),auto_unbox=TRUE,digits=NA,dataframe="columns")
},error=function(e)write_json(list(passed=FALSE,error=conditionMessage(e)),file.path(root,paste0("kernel_",k,".json")),auto_unbox=TRUE))
d<-file.path(root,"NRM")
tryCatch({
 cfg<-fromJSON(file.path(d,"input.json"));dat<-read.csv(file.path(d,"data.csv"),check.names=FALSE);Theta<-matrix(read.csv(file.path(d,"scores.csv"))$theta);K<-ncol(dat)
 sv<-mirt(dat,1,itemtype="nominal",pars="values",verbose=FALSE)
 for(i in seq_len(K))for(n in names(cfg$coef)){ix<-which(sv$item==names(dat)[i]&sv$name==n);if(length(ix)==1L)sv$value[ix]<-cfg$coef[[n]][i]}
 sv$value[sv$name=="a1"]<-1;sv$est[sv$name=="a1"]<-FALSE;sv$est[sv$name=="ak3"]<-TRUE
 for(cond in c("complete","partial")){
  x<-dat;if(cond=="partial"){z<-as.matrix(x);z[((row(z)-1)*ncol(z)+col(z))%%17==0]<-NA;x<-as.data.frame(z);names(x)<-names(dat)}
  fit<-mirt(x,1,itemtype="nominal",pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
  stopifnot(max(abs(mod2values(fit)$value-sv$value))<=1e-12)
  tab<-itemfit(fit,fit_stats="G2",Theta=Theta,group.bins=10,return.tables=FALSE)
  write_json(list(passed=TRUE,table=tab,group_bins=10,supplied_theta=TRUE,ordinal_pooling=FALSE),file.path(d,paste0("R_G2_",cond,".json")),auto_unbox=TRUE,digits=NA,dataframe="columns")
 }
},error=function(e)write_json(list(passed=FALSE,error=conditionMessage(e)),file.path(d,"R_G2_error.json"),auto_unbox=TRUE))
