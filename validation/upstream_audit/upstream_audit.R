# Zero-fit upstream audit. No calibration, scoring, simulation or participant data.
suppressPackageStartupMessages({library(mirt);library(nleqslv);library(numDeriv);library(jsonlite)})
out<-list(R=R.version.string,mirt=as.character(packageVersion("mirt")),nleqslv=as.character(packageVersion("nleqslv")),numDeriv=as.character(packageVersion("numDeriv")))
## A. mirt lognormal prior Hessian: ACTUAL installed mirt:::DerivativePriors
setClass("AuditPar",representation(prior.type="integer",par="numeric",prior_1="numeric",prior_2="numeric"))
grid<-expand.grid(mu=c(-.5,0,.5),sigma=c(.25,.5,1),v=c(.2,.6,1,1.7,3))
rows<-lapply(seq_len(nrow(grid)),function(i){m<-grid$mu[i];s<-grid$sigma[i];v<-grid$v[i]
 x<-new("AuditPar",prior.type=2L,par=v,prior_1=m,prior_2=s)
 r<-mirt:::DerivativePriors(x,grad=0,hess=matrix(0,1,1))
 f<-function(z)stats::dlnorm(z,m,s,log=TRUE)
 c(mu=m,sigma=s,v=v,pkg_g=r$grad,pkg_h=r$hess[1,1],num_g=numDeriv::grad(f,v),num_h=as.numeric(numDeriv::hessian(f,v)),
   correct_h=(log(v)-m-1)/(v^2*s^2)+1/v^2)})
A<-as.data.frame(do.call(rbind,rows))
A$g_gap<-abs(A$pkg_g-A$num_g);A$h_gap_pkg<-abs(A$pkg_h-A$num_h);A$h_gap_correct<-abs(A$correct_h-A$num_h)
A$predicted_gap<-abs(2*(log(A$v)-A$mu)/(A$v^2*A$sigma^2))
out$lognormal<-list(rows=A,max_g_gap=max(A$g_gap),max_h_gap_pkg=max(A$h_gap_pkg),max_h_gap_correct=max(A$h_gap_correct),
 max_gap_minus_predicted=max(abs(abs(A$pkg_h-A$correct_h)-A$predicted_gap)))
## B. nleqslv: does the C code mutate the R vector passed to fn after fn returned?
seen<-list();fn<-function(x){seen[[length(seen)+1L]]<<-x;snap<-x+0;attr(seen[[length(seen)]],"snap")<-NULL;assign("snaps",c(get0("snaps",ifnotfound=list()),list(snap)),envir=globalenv());x-c(1,2)}
r<-nleqslv(c(0,0),fn,jac=function(x)diag(2),method="Newton",global="none",control=list(maxit=3))
held<-t(sapply(seen,function(z)as.numeric(z)));copied<-t(sapply(snaps,identity))
out$nleqslv<-list(calls=nrow(held),held_references=held,copies_at_call_time=copied,final_x=r$x,termcd=r$termcd,
 mutated_after_return=any(abs(held-copied)>0))
write_json(out,"UPSTREAM_AUDIT.json",auto_unbox=TRUE,digits=NA,pretty=TRUE)
cat("UPSTREAM_AUDIT=",toJSON(list(versions=out[1:4],lognormal=out$lognormal[-1],nleqslv=out$nleqslv[c("calls","mutated_after_return","termcd")]),auto_unbox=TRUE,digits=NA),"\n",sep="")
cat("NLEQSLV_HELD=",toJSON(held,digits=NA),"\nNLEQSLV_COPIED=",toJSON(copied,digits=NA),"\n",sep="")
