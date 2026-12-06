suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48");root<-"validation-output/master/second_mfrm_scoring";start<-proc.time()
for(case in c("three_complete","three_missing","four_complete","four_missing")){
 d<-file.path(root,case);save<-function(x,n)write_json(x,file.path(d,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
 tryCatch({
  p<-fromJSON(file.path(d,"SCORING_POINT.json"));J<-length(p$eta);dat<-matrix(rep(0:3,J),4,J);colnames(dat)<-paste0("C",1:J)
  sv<-mirt(dat,1,itemtype="gpcm",pars="values",verbose=FALSE);sv$est[]<-FALSE;sv$value[sv$name=="a1"]<-1;sv$value[sv$name=="MEAN_1"]<-0;sv$value[sv$name=="COV_11"]<-1
  for(j in 1:J)for(k in 0:3)sv$value[sv$item==colnames(dat)[j]&sv$name==paste0("d",k)]<-c(0,-cumsum(p$tau))[k+1]-k*p$eta[j]
  fit<-mirt(dat,1,itemtype="gpcm",pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE);stopifnot(max(abs(mod2values(fit)$value-sv$value))<=1e-12)
  items<-lapply(1:J,function(j)extract.item(fit,j));trace<-function(t)lapply(items,function(it)probtrace(it,matrix(t)))
  convolve<-function(n){
   theta<-p$mean+sqrt(p$variance)*seq(-12,12,length.out=n);w<-dnorm(theta,p$mean,sqrt(p$variance))*diff(theta)[1];w[c(1,n)]<-w[c(1,n)]/2;tr<-trace(theta);cache<-new.env(hash=TRUE,parent=emptyenv());assign("0",matrix(1,n,1),cache)
   law<-function(mask){
    key<-as.character(mask);if(exists(key,cache,inherits=FALSE))return(get(key,cache))
    j<-which(as.integer(intToBits(mask))[1:J]==1)[1];previous<-mask-2^(j-1);a<-law(previous);z<-matrix(0,n,ncol(a)+3)
    for(k in 0:3){ix<-k+seq_len(ncol(a));z[,ix]<-z[,ix,drop=FALSE]+a*tr[[j]][,k+1]};assign(key,z,cache);z
   }
   out<-list()
   for(mask in p$masks){a<-law(mask);mass<-as.numeric(crossprod(w,a));stopifnot(all(mass>0));mu<-as.numeric(crossprod(w*theta,a))/mass;var<-as.numeric(crossprod(w*theta^2,a))/mass-mu^2;stopifnot(all(var>0));out[[as.character(mask)]]<-list(EAP=mu,SD=sqrt(var))}
   out
  }
  coarse<-convolve(2001);fine<-convolve(4001);scores<-list()
  for(mask in p$masks){
   ix<-which(as.integer(intToBits(mask))[1:J]==1);maxscore<-3*length(ix);totals<-0:maxscore
   moments<-function(theta){
    tr<-lapply(ix,function(j)as.numeric(probtrace(items[[j]],matrix(theta))));mu<-vapply(tr,function(a)sum(a*(0:3)),0.);var<-vapply(seq_along(tr),function(j)sum(tr[[j]]*((0:3)-mu[j])^2),0.);third<-vapply(seq_along(tr),function(j)sum(tr[[j]]*((0:3)-mu[j])^3),0.)
    list(expected=sum(mu),I=sum(var),Iprime=sum(third))
   }
   wle<-se<-numeric(length(totals))
   for(i in seq_along(totals)){
    fun<-function(theta){z<-moments(theta);totals[i]-z$expected+.5*z$Iprime/z$I}
    stopifnot(fun(-12)*fun(12)<0)
    wle[i]<-uniroot(fun,c(-12,12),tol=1e-10)$root;se[i]<-1/sqrt(moments(wle[i])$I)
   }
   scores[[as.character(mask)]]<-list(totals=totals,EAP=fine[[as.character(mask)]]$EAP,SD=fine[[as.character(mask)]]$SD,WLE=wle,SE=se,R_sensitivity=max(abs(fine[[as.character(mask)]]$EAP-coarse[[as.character(mask)]]$EAP),abs(fine[[as.character(mask)]]$SD-coarse[[as.character(mask)]]$SD)))
  }
  save(list(records=scores,calibrations=0,MC=0,mathematical_totals_only=TRUE),"R_SCORING_RAW.json")
 },error=function(e)save(list(error=conditionMessage(e)),"R_SCORING_FAILURE.json"))
}
write_json(list(CPU_seconds=unname(sum((proc.time()-start)[1:2])),calibrations=0,MC=0),file.path(root,"R_CPU.json"),auto_unbox=TRUE,digits=NA)
