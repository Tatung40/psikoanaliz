
args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages(library(jsonlite));p<-fromJSON(file.path(root,"point.json"));t<-proc.time()
sfun<-function(b,tau){
 K<-length(tau);pat<-as.matrix(expand.grid(rep(list(0:K),length(b))));s<-rowSums(pat);ct<-c(0,cumsum(tau))
 lw<-as.numeric(-pat%*%b)-rowSums(matrix(ct[pat+1],nrow(pat),ncol(pat)));co<-as.numeric(tapply(exp(lw),factor(s,levels=0:(length(b)*K)),sum))
 prob<-function(theta){z<-log(co)+(0:(length(co)-1))*theta;z<-exp(z-max(z));z/sum(z)}
 ranges<-t(vapply(0:(length(co)-1),function(score){
  lo<-if(score==0)-Inf else uniroot(function(theta)sum(prob(theta)[(score+1):length(co)])-.025,c(-64,64),tol=1e-12)$root
  hi<-if(score==length(co)-1)Inf else uniroot(function(theta)sum(prob(theta)[1:(score+1)])-.025,c(-64,64),tol=1e-12)$root
  c(lo,hi)
 },c(0.,0.)))
 list(coefficients=co,intervals=lapply(seq_len(nrow(ranges)),function(i)list(lower=if(is.finite(ranges[i,1]))ranges[i,1]else NULL,upper=if(is.finite(ranges[i,2]))ranges[i,2]else NULL)),probabilities=lapply(seq(-6,6,length.out=61),prob))
}
out<-list(complete_RSM=sfun(p$delta,p$tau),partial_known_mask_RSM=sfun(p$delta[1:7],p$tau))
out$binary_CP<-lapply(0:10,function(k){z<-binom.test(k,10,conf.level=.95)$conf.int;list(lower=if(z[1]>0)qlogis(z[1])else NULL,upper=if(z[2]<1)qlogis(z[2])else NULL)})
out$binary_probability<-lapply(seq(-6,6,length.out=61),function(theta)dbinom(0:10,10,plogis(theta)))
out$timing<-list(CPU_seconds=unname(sum((proc.time()-t)[1:2])),elapsed_seconds=unname((proc.time()-t)[3]),new_item_calibrations=0,Monte_Carlo=0)
write_json(out,file.path(root,"R_RAW_EXACT_INTERVALS.json"),digits=NA,null="null",pretty=TRUE,auto_unbox=TRUE)
