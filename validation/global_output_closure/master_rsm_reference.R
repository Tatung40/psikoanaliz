args<-commandArgs(TRUE);root<-args[1];start<-proc.time()
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
cfg<-fromJSON(file.path(root,"point.json"));dat<-read.csv(file.path(root,"data.csv"),check.names=FALSE)
J<-ncol(dat);C<-length(cfg$tau)+1;stopifnot(J==8,C==4)
sv<-mirt(dat,1,itemtype="rsm",pars="values",verbose=FALSE)
sv$value[sv$name=="a1"]<-1;sv$est[sv$name=="a1"]<-FALSE
for(i in seq_len(J)){
 for(k in seq_len(C-1))sv$value[sv$item==names(dat)[i]&sv$name==paste0("b",k)]<-cfg$delta[1]+cfg$tau[k]
 sv$value[sv$item==names(dat)[i]&sv$name=="c"]<-cfg$delta[1]-cfg$delta[i]
}
sv$value[sv$name=="MEAN_1"]<-0;sv$value[sv$name=="COV_11"]<-cfg$sigma^2
fit<-mirt(dat,1,itemtype="rsm",pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
drift<-max(abs(mod2values(fit)$value-sv$value));stopifnot(drift<=1e-12)
masks<-1:(2^J-2)
evaluate<-function(n){
 t<-seq(-10,10,length.out=n);w<-dnorm(t,0,cfg$sigma)*(20/(n-1));w[c(1,n)]<-w[c(1,n)]/2
 p<-lapply(seq_len(J),function(i)probtrace(extract.item(fit,i),matrix(t,ncol=1)))
 cache<-vector("list",2^J);cache[[1]]<-matrix(1,n,1);ans<-list()
 for(mask in masks){
  # lowest set bit in integer mask, category scores fixed 0..C-1
  j<-which(as.logical(intToBits(mask)))[1];parent<-mask-bitwShiftL(1L,j-1)
  a<-cache[[parent+1]];d<-matrix(0,n,ncol(a)+C-1)
  for(k in 1:C)d[,k:(k+ncol(a)-1)]<-d[,k:(k+ncol(a)-1)]+a*p[[j]][,k]
  cache[[mask+1]]<-d
  mass<-as.vector(crossprod(w,d));mu<-as.vector(crossprod(w*t,d))/mass
  vv<-as.vector(crossprod(w*t*t,d))/mass-mu^2
  stopifnot(all(is.finite(mu)),all(vv>0),all(mass>0))
  ans[[length(ans)+1]]<-data.frame(mask=mask,score=0:(ncol(d)-1),theta=mu,SD=sqrt(vv),mass=mass)
 }
 do.call(rbind,ans)
}
a<-evaluate(2001);b<-evaluate(4001)
write.csv(a,file.path(root,"R_COARSE.csv"),row.names=FALSE)
write.csv(b,file.path(root,"R_FINE.csv"),row.names=FALSE)
# Independent category probabilities at finite prespecified diagnostic theta.
tt<-seq(-3,3,length.out=13)
pp<-lapply(1:J,function(i)unname(probtrace(extract.item(fit,i),matrix(tt,ncol=1))))
write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),API=c("mirt::probtrace","stats::dnorm"),parameter_drift=drift,probability=pp,theta_grid=tt,sigma=cfg$sigma,mask_count=length(masks),item_calibrations=0,Monte_Carlo=0,CPU_seconds=unname(sum((proc.time()-start)[1:2])),quadrature_delta=max(abs(a[,3:4]-b[,3:4]))),file.path(root,"R_RAW.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
