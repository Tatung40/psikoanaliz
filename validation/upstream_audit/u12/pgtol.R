dyn.load("u12.so")
run<-function(x0,lo,up,f,g,p).Call("run",x0,lo,up,f,g,environment(),as.integer(p))
# PGTOL priority: start exactly at an interior stationary point -> projected-gradient convergence must be reported by both builds;
# and a bound-optimal start (projected gradient zero at the bound) -> both CONVERGENCE (patch must not convert to failure).
cases<-list(interior_stationary=list(.6,0,1,function(x)10*(x-.6)^2,function(x)20*(x-.6)),
 bound_optimal=list(1,0,1,function(x)(x-2)^2,function(x)2*(x-2)),
 U12=list(.5,0,1,function(x){z<-min(1,max(0,4*(x-.75)));10*(x-.6)^2+1e100*z^2*(3-2*z)},function(x){z<-min(1,max(0,4*(x-.75)));20*(x-.6)+24e100*z*(1-z)}))
for(k in names(cases))for(p in 0:1){r<-do.call(run,c(cases[[k]],p));cat(k,c("unpatched","patched")[p+1],"x=",r[[1]],"fail=",r[[2]],r[[3]],"\n")}
