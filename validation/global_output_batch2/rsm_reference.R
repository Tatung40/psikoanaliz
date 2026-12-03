args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
dat<-read.csv(file.path(root,"data.csv"),check.names=FALSE)
x<-as.matrix(read.csv(file.path(root,"responses.csv"),check.names=FALSE))
cfg<-fromJSON(file.path(root,"point.json"));K<-ncol(dat);m<-length(cfg$tau)
complete<-which(rowSums(is.na(x))==0);all<-rbind(dat,x[complete,,drop=FALSE])
sv<-mirt(all,1,itemtype="rsm",pars="values",verbose=FALSE)
sv$value[sv$name=="a1"]<-1;sv$est[sv$name=="a1"]<-FALSE
for(i in seq_len(K)){
 for(s in seq_len(m))sv$value[sv$item==colnames(dat)[i]&sv$name==paste0("b",s)]<-cfg$delta[1]+cfg$tau[s]
 sv$value[sv$item==colnames(dat)[i]&sv$name=="c"]<-cfg$delta[1]-cfg$delta[i]
}
sv$value[sv$name=="MEAN_1"]<-0;sv$value[sv$name=="COV_11"]<-cfg$sigma^2
fit<-mirt(all,1,itemtype="rsm",pars=sv,quadpts=101,theta_lim=c(-10,10),TOL=NaN,SE=FALSE,verbose=FALSE)
stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
rows<-which(rowSums(!is.na(x))>0)
for(method in c("MAP","ML")){
 ans<-fscores(fit,method=method,response.pattern=x[rows,,drop=FALSE],full.scores.SE=TRUE,max_theta=10,theta_lim=c(-10,10),mean=0,cov=matrix(cfg$sigma^2),verbose=FALSE)
 stopifnot(nrow(ans)==length(rows),ncol(ans)>=2)
 se<-ans[,2]
 if(method=="ML"){
  # R1.48 pattern recursion drops expected.info; obtain the documented
  # expected Fisher definition from actual observed-item testinfo subsets.
  for(j in seq_along(rows)){
   cols<-which(!is.na(x[rows[j],]));theta<-ans[j,1]
   if(is.finite(theta)){
    sub<-dat[,cols,drop=FALSE];vals<-mirt(sub,1,itemtype="gpcm",pars="values",verbose=FALSE)
    for(ii in seq_along(cols)){
     a<-which(vals$item==names(sub)[ii]);dd<-c(0,cumsum(-(cfg$delta[cols[ii]]+cfg$tau)))
     vals$value[a[vals$name[a]=="a1"]]<-1
     for(cc in 0:m)vals$value[a[vals$name[a]==paste0("d",cc)]]<-dd[cc+1]
    }
    vals$value[vals$name=="MEAN_1"]<-0;vals$value[vals$name=="COV_11"]<-cfg$sigma^2
    fixed<-mirt(sub,1,itemtype="gpcm",pars=vals,TOL=NaN,SE=FALSE,verbose=FALSE)
    stopifnot(max(abs(mod2values(fixed)$value-vals$value))<1e-12)
    se[j]<-1/sqrt(testinfo(fixed,matrix(theta,ncol=1)))
   }
  }
 }
 write.csv(data.frame(row=rows,theta=ans[,1],uncertainty=se),file.path(root,paste0("R_",method,".csv")),row.names=FALSE)
}
score<-function(q)fscores(fit,method="EAPsum",full.scores=TRUE,full.scores.SE=TRUE,quadpts=q,theta_lim=c(-10,10),max_theta=10,mean=0,cov=matrix(cfg$sigma^2),verbose=FALSE)
a<-score(2001);b<-score(4001);pick<-nrow(dat)+seq_along(complete)
write.csv(data.frame(row=complete,theta=a[pick,1],uncertainty=a[pick,2]),file.path(root,"R_EAPsum.csv"),row.names=FALSE)
trace<-lapply(seq_len(K),function(i)unname(probtrace(extract.item(fit,i),matrix(c(-2,0,2)))))
write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),API=c("mirt::fscores","mirt::testinfo","mirt::probtrace"),EAPsum_quadrature_delta=max(abs(a[pick,1:2]-b[pick,1:2])),probability=trace,parameter_drift=max(abs(mod2values(fit)$value-sv$value)),item_calibrations=0,Monte_Carlo=0),file.path(root,"R_report.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
