# Independent same-point physical 3PL/4PL likelihood and score; no fitting.
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48",as.character(getRversion())=="4.6.1")
args<-commandArgs(trailingOnly=TRUE);stopifnot(length(args)==1)
root<-args[[1]];rows<-fromJSON(file.path(root,"PARITY_INPUT.json"),simplifyVector=FALSE)
lse<-function(x){m<-max(x);m+log(sum(exp(x-m)))}
logsig<-function(x){pmin(x,0)-log1p(exp(-abs(x)))}
logadd<-function(a,b){m<-pmax(a,b);m+log(exp(a-m)+exp(b-m))}
one<-function(rec){
 x<-unlist(rec$x);score<-numeric(length(x));total<-0;K<-if(rec$model=="3PL")3L else 4L
 for(gr in rec$groups){
  ix<-as.integer(unlist(gr$ix));v<-x[ix];Y<-do.call(rbind,lapply(gr$patterns,unlist));freq<-unlist(gr$counts)
  th<-unlist(gr$theta);lw<-unlist(gr$log_weights);z<-unlist(gr$z);J<-ncol(Y)
  pars<-matrix(v[seq_len(J*K)],nrow=J,byrow=TRUE);a<-pars[,1];b<-pars[,2];c<-pars[,3];u<-if(K==4L)pars[,4] else rep(1,J)
  eta<-sweep(outer(th,b,"-"),2,a,"*");logL<-logsig(eta);logQ<-logsig(-eta)
  logP1<-logadd(sweep(logQ,2,log(c),"+"),sweep(logL,2,log(u),"+"))
  logP0<-logadd(sweep(logQ,2,log1p(-c),"+"),sweep(logL,2,log1p(-u),"+"))
  joint<-sweep(Y%*%t(logP1)+(1-Y)%*%t(logP0),2,lw,"+")
  ll<-apply(joint,1,lse);post<-exp(joint-ll)*freq;obs1<-t(post)%*%Y;obs0<-t(post)%*%(1-Y)
  h<-(obs1*exp(logL+logQ-logP1)-obs0*exp(logL+logQ-logP0))*matrix(rep(u-c,each=length(th)),nrow=length(th))
  ga<-colSums(h*outer(th,b,"-"));gb<--a*colSums(h)
  gc<-colSums(obs1*exp(logQ-logP1)-obs0*exp(logQ-logP0))
  parts<-list(ga,gb,gc);if(K==4L)parts[[4]]<-colSums(obs1*exp(logL-logP1)-obs0*exp(logL-logP0))
  local<-as.vector(t(do.call(cbind,parts)))
  if(!isTRUE(gr$reference)){dt<-rowSums(sweep(h,2,a,"*"));local<-c(local,sum(dt),sum(dt*z))}
  for(i in seq_along(ix))score[ix[i]]<-score[ix[i]]+local[i]
  total<-total+sum(freq*ll)
 }
 lo<-unlist(rec$lower);hi<-unlist(rec$upper);lower<-abs(x-lo)<=1e-6;upper<-abs(hi-x)<=1e-6
 residual<-ifelse(lower,pmax(score,0),ifelse(upper,pmin(score,0),score))
 list(row=rec$row,loglik=unname(total),kkt=unname(max(abs(residual))/rec$n))
}
out<-lapply(rows,one);write_json(out,file.path(root,"PARITY_R.json"),auto_unbox=TRUE,digits=NA)
