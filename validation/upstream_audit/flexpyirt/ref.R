options(digits=13)
library(Rcpp)
dyn.load("kernels.so")
source("TAM/R/tam_mml_calc_prob_R.R")
tam_rcpp_calc_prob_subtract_max_exp=function(rr0,dim_rr) .Call("tam_exp",rr0,dim_rr)
tam_rcpp_tam_mml_calc_prob_R_normalize_rprobs=function(rr,dim_rr) .Call("tam_norm",rr,dim_rr)
q=seq(-6,6,length.out=41)
w=dnorm(q)/sum(dnorm(q))
pats=rbind(c(0,0),c(0,1),c(1,0),c(1,1))
prob=function(d,engine,a=c(1,1)){
 if(engine=="mirt")return(sapply(1:2,function(i)matrix(.Call("trace_mirt",c(a[i],d[i],-Inf,Inf),matrix(q)),ncol=2)[,2]))
 t(tam_mml_calc_prob_R(1:2,NULL,cbind(0,d),array(c(0,0,a),c(2,2,1)),NULL,matrix(q),41,2,FALSE)$rprobs[,2,])
}
for(engine in c("mirt","TAM")){
 ll=function(d,freq=rep(3,4)){
  p=prob(d,engine)
  sum(freq*log(apply(pats,1,function(y)sum(w*(if(y[1])p[,1] else 1-p[,1])*(if(y[2])p[,2] else 1-p[,2])))))
 }
 opt=function(f)optimize(f,c(-6,6),maximum=TRUE,tol=1e-10)
 for(sd in c(1/sqrt(2*pi),Inf)){
  post=function(d)ll(d)-.5*(d[1]/sd)^2
  dev=function(v)2*(post(c(0,0))-opt(function(u)post(c(v,u)))$objective)
  lim=uniroot(function(v)dev(v)-qchisq(.95,1),c(0,4),tol=1e-10)$root
  H=-numDeriv::hessian(post,c(0,0),method.args=list(eps=.01))
  cat(engine,"sd",sd,"LL",ll(c(0,0)),"limit",lim,"dev at original",dev(1.384803728992128),"SE",sqrt(diag(solve(H))),"\n")
 }
 ab=function(v)ll(c(v,0),c(4,4,1,1))
 cc=function(v)ll(c(v,v),c(1,1,1,7))
 free=2*opt(ab)$objective+opt(cc)$objective
 null=opt(function(v)2*ab(v)+cc(v))$objective
 cat(engine,"DIF",free,null,2*(free-null),pchisq(2*(free-null),2,lower.tail=FALSE),"\n")
}
for(engine in c("mirt","TAM")){
  L=function(d){
    p=prob(d,engine,c(3,3))
    3*sum(log(apply(pats,1,function(y)sum(w*(if(y[1])p[,1] else 1-p[,1])*(if(y[2])p[,2] else 1-p[,2])))))
  }
  dev=function(v)2*(L(c(0,0))-opt(function(u)L(c(v,u)))$objective)
  cat(engine,"slope3 dev at original",dev(2.275756507274122),"limit",uniroot(function(v)dev(v)-qchisq(.95,1),c(0,7),tol=1e-10)$root,"\n")
}
trace3=function(t,a,d)matrix(.Call("trace_mirt",c(a,d,qlogis(.2),Inf),matrix(t)),ncol=2)[,2]
logL=function(t)log(trace3(t,3,-6))+log1p(-trace3(t,1,-2))
o=optimize(logL,c(1,4),maximum=TRUE,tol=1e-11)
cat("3PL mirt theta",o$maximum,"SE",1/sqrt(-numDeriv::hessian(logL,o$maximum)),"lik",exp(o$objective),"\n")
