# Upstream submission readiness: focused regressions for U1-U5 (no calibration of project data).
suppressPackageStartupMessages({library(mirt);library(numDeriv);library(jsonlite);library(Rcpp)})
out<-list(R=R.version.string,mirt=as.character(packageVersion("mirt")),TAM=as.character(packageVersion("TAM")),nleqslv=as.character(packageVersion("nleqslv")))
safe<-function(expr)tryCatch(expr,error=function(e)list(error=conditionMessage(e)))
## U1: compile the actual d_priors C++ (mirt master src/dpars.cpp) original vs patched; compare with numDeriv
out$U1<-safe({
 src<-readLines("https://raw.githubusercontent.com/philchalmers/mirt/master/src/dpars.cpp")
 a<-grep("^static void d_priors",src);b<-grep("^static void _computeDpars",src)-1;fun<-src[a:b];fun<-sub("^static ","",fun)
 mk<-function(f,name)paste(c("#include <Rcpp.h>","#include <vector>","using namespace Rcpp; using std::vector;",gsub("d_priors",name,f),
  sprintf("// [[Rcpp::export]]\nNumericVector call_%s(int t,double p1,double p2,double par){vector<double> g(1,0.0);NumericMatrix h(1,1);%s(g,h,0,t,p1,p2,par);return NumericVector::create(g[0],h(0,0));}",name,name)),collapse="\n")
 patched<-sub("h = 1.0/v2 - 1.0/(v2 * p2) - (lval - prior_1)/(v2 * p2);","h = 1.0/v2 - 1.0/(v2 * p2) + (lval - prior_1)/(v2 * p2);",fun,fixed=TRUE)
 stopifnot(!identical(patched,fun));sourceCpp(code=mk(fun,"dp_orig"));sourceCpp(code=mk(patched,"dp_patch"))
 g<-expand.grid(mu=c(-.5,0,.5),s=c(.25,.5,1),v=c(.2,.6,1,1.7,3));r<-t(apply(g,1,function(z){f<-function(x)dlnorm(x,z[1],z[2],log=TRUE)
  c(o=call_dp_orig(2L,z[1],z[2],z[3]),p=call_dp_patch(2L,z[1],z[2],z[3]),nh=as.numeric(hessian(f,z[3])),ng=grad(f,z[3]))}))
 list(source_lines=c(a,b),grid=nrow(g),orig_max_h_gap=max(abs(r[,2]-r[,5])),patched_max_h_gap=max(abs(r[,4]-r[,5])),max_g_gap=max(abs(r[,3]-r[,6])),patch=c(fun[grep("h = 1.0/v2",fun)],patched[grep("h = 1.0/v2",patched)]))})
## U2: nleqslv source patch validation (fresh argument vector per call)
out$U2<-safe({
 td<-tempfile();dir.create(td);f<-download.packages("nleqslv",td,repos="https://cloud.r-project.org",type="source")[1,2];untar(f,exdir=td)
 cf<-file.path(td,"nleqslv","src","nleqslv.c");s<-readLines(cf);s0<-s
 s<-sub("    SEXP sexp_fvec;","    SEXP sexp_fvec;\n    SEXP xs = allocVector(REALSXP, *n); /* fresh argument: never mutate a vector fn may retain */",s,fixed=TRUE)
 s<-sub("    SEXP jdims;","    SEXP jdims;\n    SEXP xs = allocVector(REALSXP, *n);",s,fixed=TRUE)
 s<-gsub("REAL(OS->x)[i] = x[i];","REAL(xs)[i] = x[i];",s,fixed=TRUE);s<-sub("SETCADR(OS->fcall, OS->x);","SETCADR(OS->fcall, xs);",s,fixed=TRUE);s<-sub("SETCADR(OS->jcall, OS->x);","SETCADR(OS->jcall, xs);",s,fixed=TRUE)
 writeLines(s,cf);lib<-tempfile();dir.create(lib);rc<-system2("R",c("CMD","INSTALL","--no-test-load",paste0("--library=",lib),file.path(td,"nleqslv")),stdout=TRUE,stderr=TRUE)
 diffl<-sum(s!=s0[seq_along(s)])
 probe<-'held<-list();copy<-list();fn<-function(x){held[[length(held)+1L]]<<-x;copy[[length(copy)+1L]]<<-x+0;x-c(1,2)};r<-nleqslv::nleqslv(c(0,0),fn,jac=function(x)diag(2),method="Newton",global="none");cat(identical(do.call(rbind,held),do.call(rbind,copy)),r$termcd,r$x,"\\n")'
 unp<-system2("Rscript",c("-e",shQuote(probe)),stdout=TRUE);pat<-system2("Rscript",c("-e",shQuote(paste0(".libPaths(c('",lib,"',.libPaths()));",probe))),stdout=TRUE)
 ex<-system2("Rscript",c("-e",shQuote(paste0(".libPaths(c('",lib,"',.libPaths()));library(nleqslv);example(nleqslv,echo=FALSE);cat('examples_ok\\n')"))),stdout=TRUE)
 list(version=sub(".*_(.*)\\.tar\\.gz","\\1",basename(f)),install_ok=any(grepl("DONE",rc)),changed_lines=diffl,unpatched=unp,patched=pat,examples=tail(ex,1))})
## U3: expected.info forwarding (3PL ML; observed != expected info)
set.seed(20261210);a<-rlnorm(10,.2,.2);d<-rnorm(10);g<-rep(.2,10);dat<-simdata(a,d,1000,"dich",guess=g)
mod<-mirt(dat,1,"3PL",verbose=FALSE,TOL=1e-6);pats<-dat[c(3,7,11),]
out$U3<-safe({
 e<-fscores(mod,response.pattern=pats,method="ML",expected.info=TRUE);o<-fscores(mod,response.pattern=pats,method="ML",expected.info=FALSE)
 th<-e[,"F1"];ref<-1/sqrt(testinfo(mod,matrix(th)))
 f<-mirt:::fscores.internal;txt<-deparse(f,width.cutoff=500L);k<-grep("response.pattern = NULL, return.acov = return.acov",txt,fixed=TRUE)
 txt2<-sub("response.pattern = NULL, return.acov = return.acov","response.pattern = NULL, expected.info = expected.info, return.acov = return.acov",txt,fixed=TRUE)
 g2<-eval(parse(text=txt2));environment(g2)<-environment(f);assignInNamespace("fscores.internal",g2,"mirt")
 ep<-fscores(mod,response.pattern=pats,method="ML",expected.info=TRUE);assignInNamespace("fscores.internal",f,"mirt")
 list(patched_lines=length(k),SE_expected_unpatched=e[,"SE_F1"],SE_observed=o[,"SE_F1"],SE_expected_patched=ep[,"SE_F1"],testinfo_reference=as.numeric(ref),
  unpatched_equals_observed=isTRUE(all.equal(e[,"SE_F1"],o[,"SE_F1"])),patched_matches_testinfo=max(abs(ep[,"SE_F1"]-ref)))})
## U4: nominal extreme guard
out$U4<-safe({
 set.seed(7);J<-6;ak<-matrix(c(0,2,1,3),J,4,byrow=TRUE);a<-matrix(1,J);dd<-matrix(c(0,.5,1,-.5),J,4,byrow=TRUE)
 dn<-simdata(a,dd,1500,"nominal",nominal=ak);m<-mirt(dn,1,"nominal",verbose=FALSE,TOL=1e-6);pat<-matrix(0,1,J)
 un<-fscores(m,response.pattern=pat,method="ML")
 ll<-function(t)sum(sapply(1:J,function(j)log(probtrace(extract.item(m,j),t)[1,1])));opt<-optimize(ll,c(-20,20),maximum=TRUE)
 f<-mirt:::fscores.internal;txt<-deparse(f,width.cutoff=500L);k<-grep("scores[allmcat, ] <- Inf",txt,fixed=TRUE)
 txt2<-txt;txt2[k]<-paste0("if (any(object@Model$itemtype %in% c('nominal', 'nestlogit'))) { allzero[] <- FALSE; allmcat[] <- FALSE }; ",txt[k])
 g2<-eval(parse(text=txt2));environment(g2)<-environment(f);assignInNamespace("fscores.internal",g2,"mirt")
 pa<-fscores(m,response.pattern=pat,method="ML");ctrl<-fscores(mod,response.pattern=matrix(0,1,10),method="ML");assignInNamespace("fscores.internal",f,"mirt")
 list(guard_lines=length(k),unpatched_theta=un[,"F1"],likelihood_argmax=opt$maximum,argmax_interior=abs(opt$maximum)<19.9,patched_theta=pa[,"F1"],patched_gap=abs(pa[,"F1"]-opt$maximum),ordered_control_still_minusInf=ctrl[,"F1"])})
## U5: TAM public msq.itemfit item-order invariance (grouped Infit_t)
out$U5<-safe({
 suppressPackageStartupMessages(library(TAM));set.seed(11);th<-rnorm(800);b<-seq(-1.5,1.5,length=8);x<-sapply(b,function(bb)rbinom(800,1,plogis(th-bb)));colnames(x)<-paste0("I",1:8)
 m1<-tam.mml(x,verbose=FALSE,control=list(convD=1e-8,conv=1e-8));o<-8:1;m2<-tam.mml(x[,o],verbose=FALSE,control=list(convD=1e-8,conv=1e-8))
 grp<-c(1,1,1,1,2,2,2,2);f1<-msq.itemfit(m1,fitindices=grp)$itemfit;f2<-msq.itemfit(m2,fitindices=grp[o])$itemfit
 body_has_kurt<-any(grepl("kurt",deparse(body(TAM::msq.itemfit))))
 key<-function(f)f[order(as.character(f$fitgroup)),]
 list(exported_body_mentions_kurt=body_has_kurt,par_gap=max(abs(sort(m1$xsi$xsi)-sort(m2$xsi$xsi))),
  Outfit_t_gap=max(abs(key(f1)$Outfit_t-key(f2)$Outfit_t)),Infit_t_gap=max(abs(key(f1)$Infit_t-key(f2)$Infit_t)),Infit_gap=max(abs(key(f1)$Infit-key(f2)$Infit)),cols=names(f1))})
write_json(out,"READINESS.json",auto_unbox=TRUE,digits=NA,pretty=TRUE);cat("READINESS=",toJSON(out,auto_unbox=TRUE,digits=NA),"\n",sep="")
