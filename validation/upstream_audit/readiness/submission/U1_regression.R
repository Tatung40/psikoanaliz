# Upstream submission readiness: focused regressions for U1-U5 (no calibration of project data).
suppressPackageStartupMessages({library(mirt);library(numDeriv);library(jsonlite);library(Rcpp)})
out<-list(R=R.version.string,mirt=as.character(packageVersion("mirt")),TAM=as.character(packageVersion("TAM")),nleqslv=as.character(packageVersion("nleqslv")))
safe<-function(expr)tryCatch(expr,error=function(e)list(error=conditionMessage(e)))
## U1: compile the actual d_priors C++ (mirt master src/dpars.cpp) original vs patched; compare with numDeriv
out$U1<-safe({
 src<-readLines(url("https://api.github.com/repos/philchalmers/mirt/git/blobs/7e9dcaf40b5be3f31574045c38582dc163cd4944", headers=c(Accept="application/vnd.github.raw+json")))
 # Immutable actual source blob; no full mirt rebuild.
 a<-grep("^static void d_priors",src);b<-grep("^static void _computeDpars",src)-1;fun<-src[a:b];fun<-sub("^static ","",fun)
 mk<-function(f,name)paste(c("#include <Rcpp.h>","#include <vector>","using namespace Rcpp; using std::vector;",gsub("d_priors",name,f),
  sprintf("// [[Rcpp::export]]\nNumericVector call_%s(int t,double p1,double p2,double par){vector<double> g(1,0.0);NumericMatrix h(1,1);%s(g,h,0,t,p1,p2,par);return NumericVector::create(g[0],h(0,0));}",name,name)),collapse="\n")
 patched<-sub("h = 1.0/v2 - 1.0/(v2 * p2) - (lval - prior_1)/(v2 * p2);","h = 1.0/v2 - 1.0/(v2 * p2) + (lval - prior_1)/(v2 * p2);",fun,fixed=TRUE)
 stopifnot(!identical(patched,fun));sourceCpp(code=mk(fun,"dp_orig"));sourceCpp(code=mk(patched,"dp_patch"))
 g<-expand.grid(mu=c(-.5,0,.5),s=c(.25,.5,1),v=c(.2,.6,1,1.7,3));r<-t(apply(g,1,function(z){f<-function(x)dlnorm(x,z[1],z[2],log=TRUE)
  c(o=call_dp_orig(2L,z[1],z[2],z[3]),p=call_dp_patch(2L,z[1],z[2],z[3]),nh=as.numeric(hessian(f,z[3])),ng=grad(f,z[3]))}))
 list(source_lines=c(a,b),grid=nrow(g),orig_max_h_gap=max(abs(r[,2]-r[,5])),patched_max_h_gap=max(abs(r[,4]-r[,5])),max_g_gap=max(abs(r[,3]-r[,6])),patch=c(fun[grep("h = 1.0/v2",fun)],patched[grep("h = 1.0/v2",patched)]))})

stopifnot(is.null(out$U1$error),out$U1$grid==45L,out$U1$orig_max_h_gap>1,
          out$U1$patched_max_h_gap<1e-6,out$U1$max_g_gap<1e-6)
