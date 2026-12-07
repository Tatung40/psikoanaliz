suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
root<-"validation-output/master/second_nrm_total";start<-proc.time();save<-function(x,n)write_json(x,file.path(root,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
tryCatch({
 p<-fromJSON(file.path(root,"PYTHON_RAW.json"));a<-p$point$slopes;b<-p$point$intercepts;s<-p$weights
 # Four deterministic category-covering rows are solely an item-object constructor, never calibration.
 dat<-matrix(rep(0:3,8),4,8);colnames(dat)<-paste0("Item_",1:8)
 sv<-mirt(dat,1,itemtype="nominal",pars="values",verbose=FALSE)
 for(j in 1:8){ix<-sv$item==colnames(dat)[j];sv$value[ix&sv$name=="a1"]<-1
  for(k in 0:3){sv$value[ix&sv$name==paste0("ak",k)]<-a[j,k+1];sv$value[ix&sv$name==paste0("d",k)]<-b[j,k+1]}}
 sv$value[sv$name=="MEAN_1"]<-0;sv$value[sv$name=="COV_11"]<-1;sv$est[]<-FALSE;sv$prior.type<-"none";sv$prior_1<-sv$prior_2<-NA_real_
 fit<-mirt(dat,1,itemtype="nominal",pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
 drift<-max(abs(mod2values(fit)$value-sv$value));stopifnot(drift<=1e-12)
 items<-lapply(1:8,function(j)extract.item(fit,j))
 trace<-function(nodes)lapply(items,function(it)probtrace(it,matrix(nodes)))
 prob<-trace(p$nodes);prob_gap<-max(vapply(1:8,function(j)max(abs(prob[[j]]-p$probability[,j,])),0.))
 convolve<-function(n){
  theta<-seq(-12,12,length.out=n);w<-dnorm(theta)*(24/(n-1));w[c(1,n)]<-w[c(1,n)]/2;tr<-trace(theta)
  laws<-vector("list",256);laws[[1]]<-matrix(1,n,1);res<-list()
  for(mask in 1:255){
   bits<-as.integer(intToBits(mask))[1:8];j<-which(bits==1)[1];previous<-mask-2^(j-1);D<-laws[[previous+1]];out<-matrix(0,n,ncol(D)+max(s[j,]))
   for(k in 1:4){ix<-s[j,k]+seq_len(ncol(D));out[,ix]<-out[,ix,drop=FALSE]+D*tr[[j]][,k]}
   laws[[mask+1]]<-out;mass<-as.numeric(crossprod(w,out));keep<-which(mass>0);mu<-as.numeric(crossprod(w*theta,out[,keep,drop=FALSE]))/mass[keep]
   va<-as.numeric(crossprod(w*theta^2,out[,keep,drop=FALSE]))/mass[keep]-mu^2
   stopifnot(all(va>0));res[[as.character(mask)]]<-list(totals=keep-1L,theta=mu,SD=sqrt(va),mass=mass[keep])
  };res
 }
 coarse<-convolve(2001);gc();fine<-convolve(4001)
 # Actual R probability derivatives are not required for this known-item posterior estimand.
 save(list(fine=fine,coarse=coarse,probability_gap=prob_gap,center_drift=drift,CPU_seconds=unname(sum((proc.time()-start)[1:2])),itemfits=0,MC=0,APIs=c("mirt1.48 nominal fixed construction","probtrace","stats::dnorm")),"R_RAW.json")
},error=function(e)save(list(error=conditionMessage(e),CPU_seconds=unname(sum((proc.time()-start)[1:2]))),"R_FAILURE.json"))
