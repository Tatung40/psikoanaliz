dyn.load("u12.so")
run<-function(x0,lo,up,f,g,p).Call("run",x0,lo,up,f,g,environment(),as.integer(p))
fn <- function(x){z<-min(1,max(0,4*(x-.75)));10*(x-.6)^2+1e100*z^2*(3-2*z)}
gr <- function(x){z<-min(1,max(0,4*(x-.75)));20*(x-.6)+24e100*z*(1-z)}
cases<-list(
 U12=list(.5,0,1,fn,gr),
 bound_limited=list(.2,0,1,function(x)sum((x-2)^2),function(x)2*(x-2)),
 rosenbrock_box=list(c(-1.2,1),c(-2,-2),c(.8,2),function(x)100*(x[2]-x[1]^2)^2+(1-x[1])^2,function(x)c(-400*x[1]*(x[2]-x[1]^2)-2*(1-x[1]),200*(x[2]-x[1]^2))),
 quad10=list(rep(3,10),rep(-5,10),rep(5,10),function(x)sum((1:10)*(x-.1*(1:10))^2),function(x)2*(1:10)*(x-.1*(1:10))))
for(k in names(cases)){c<-cases[[k]];for(p in 0:1){r<-do.call(run,c(c,p));cat(k,c("orig","patched")[p+1],"x=",signif(r[[1]],8),"fail=",r[[2]],r[[3]],"nfg=",r[[4]],"\n")}}
r0<-optim(.5,fn,gr,method="L-BFGS-B",lower=0,upper=1,control=list(factr=100,pgtol=1e-8));cat("R optim:",r0$par,r0$convergence,r0$message,"\n")
