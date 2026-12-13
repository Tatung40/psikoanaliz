# Deterministic compiled regressions; no sampling/refitting of research data.
args <- commandArgs(TRUE)
kind <- args[1]; phase <- args[2]
if(kind=="lb3") { .libPaths(c(normalizePath(args[3]),.libPaths())); library(lbfgsb3c) }
mk <- function(n,H=1e100) {
 C <- diag(n)+.5*(matrix(1,n,n)-diag(n))
 list(f=function(x){u<-x-.6;z<-min(1,max(0,4*(mean(x)-.75)))
   10*drop(u%*%C%*%u)+H*z*z*(3-2*z)},
 g=function(x){u<-x-.6;z<-min(1,max(0,4*(mean(x)-.75)))
   drop(20*C%*%u)+(24*z*(1-z)/n)*H})
}
run <- function(P,x,control=list(),engine=NULL,lo=0,up=1) {
 history<-list()
 f<-function(x){history[[length(history)+1L]]<<-x+0;P$f(x)}
 if(kind=="R") a<-optim(x,f,P$g,method="L-BFGS-B",lower=lo,upper=up,control=control)
 else a<-lbfgsb3c(x,f,P$g,lower=lo,upper=up,control=c(control,list(engine=engine)))
 list(par=a$par,value=a$value,counts=a$counts,convergence=a$convergence,
      message=a$message,gradient=P$g(a$par),history=history)
}
engines<-if(kind=="R")"R" else c("fortran","cpp")
results<-list()
for(engine in engines) {
 cat("ENGINE",kind,engine,"PHASE",phase,"\n")
 if(phase=="forced") {
   r<-run(mk(1,1e307),.5,list(factr=100,pgtol=1e-8),engine)
   print(r)
   stopifnot(r$convergence==0L,grepl("PROJECTED.GRADIENT",r$message),
             identical(unname(r$par),.5))
   next
 }
 # Existing independently derived ordinary objectives; exact same-run baseline.
 P<-list(f=function(x)sum((x-.6)^2),g=function(x)2*(x-.6))
 O<-list(interior=run(P,.5,list(pgtol=1e-8),engine),
         bound=run(P,.9,list(pgtol=1e-8),engine,lo=.8,up=1),
         stationary=run(P,.6,list(pgtol=1e-8),engine))
 fr<-function(x)100*(x[2]-x[1]^2)^2+(1-x[1])^2
 gr<-function(x)c(-400*x[1]*(x[2]-x[1]^2)-2*(1-x[1]),200*(x[2]-x[1]^2))
 O$rosen<-run(list(f=fr,g=gr),c(-1.2,1),list(),engine,lo=-2,up=2)
 results[[engine]]<-O
 original<-run(mk(1),.5,list(factr=100,pgtol=1e-8),engine)
 print(original)
 if(phase=="base") {
   stopifnot(original$convergence==0L,identical(unname(original$par),.5))
   cat("EXPECTED UNPATCHED RECOVERY ASSERTION FAIL: x is .5, not .6\n")
   next
 }
 stopifnot(max(abs(original$par-.6))<=1e-12,
           max(abs(original$gradient))<=1e-8,original$convergence==0L)
 # Reuse the archived coupled SPD quadratic, dimensions and controls.
 for(n in c(1L,2L,5L,10L)) for(fa in c(1e7,0)) {
   ctl<-list(factr=fa,pgtol=1e-8)
   if(kind=="lb3"&&fa==0) ctl$reltol<-0
   r<-run(mk(n),rep(.5,n),ctl,engine)
   stopifnot(r$convergence==0L,max(abs(r$par-.6))<=1e-12,
             max(abs(r$gradient))<=1e-8,
             grepl("PROJECTED.GRADIENT",r$message))
   cat("RECOVERY",engine,n,fa,r$convergence,r$value,r$counts,
       max(abs(r$par-.6)),"\n")
 }
 # Deliberately excluded arithmetic range: A must decline, narrow status acts.
 P<-mk(1,1e307)
 for(rt in if(kind=="lb3")c(0,1e-6) else 0) {
   ctl<-list(factr=100,pgtol=1e-8)
   if(kind=="lb3")ctl$reltol<-rt
   r<-run(P,.5,ctl,engine)
   print(r)
   stopifnot(r$convergence==51L,identical(unname(r$par),.5),
             grepl("ROUNDING ERRORS",r$message,fixed=TRUE))
 }
 # Initial PGTOL wins; no recovery or warning is requested.
 r<-run(P,.5,list(pgtol=.5,factr=100),engine)
 stopifnot(r$convergence==0L,grepl("PROJECTED.GRADIENT",r$message),
           length(r$history)==1L)
 if(kind=="R") {
   r<-run(P,.5,list(maxit=0,factr=100,pgtol=1e-8),engine)
   stopifnot(r$convergence==1L)
   r<-run(P,.5,list(maxit=1,factr=100,pgtol=1e-8),engine)
   stopifnot(r$convergence==51L)
 } else {
   # lbfgsb3c's driver uses function evaluations, not R optim iterations.
   r<-run(P,.5,list(maxit=2,reltol=1e-6,factr=100,pgtol=1e-8),engine)
   stopifnot(r$convergence==1L)
   r<-run(P,.5,list(maxit=3,reltol=1e-6,factr=100,pgtol=1e-8),engine)
   stopifnot(r$convergence==51L)
 }
}
if(phase!="forced") {
 path<-paste0("evidence/",kind,"-",phase,".rds");saveRDS(results,path)
 if(phase=="final") {
   before<-readRDS(paste0("evidence/",kind,"-base.rds"))
   stopifnot(identical(results,before))
   cat("ORDINARY RUNS BITWISE PRESERVED\n")
 }
}
print(sessionInfo())
cat("TARGETED",kind,phase,"PASS\n")
