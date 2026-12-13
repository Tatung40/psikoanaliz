args<-commandArgs(TRUE);phase<-args[1];lib<-normalizePath(args[2])
.libPaths(c(lib,.libPaths()));library(nleqslv)
stopifnot(normalizePath(dirname(find.package("nleqslv")))==lib,
 as.character(packageVersion("nleqslv"))==if(phase=="fixed")"3.4.0"else"3.3.7")
options(warn=2)
checks<-0L
verify<-function(label,condition) {
 checks<<-checks+1L
 if(!isTRUE(condition))stop(label)
 cat("ASSERT",checks,label,"PASS\n")
}
capture<-function(method="Newton",global="none",numeric=FALSE,band=FALSE,stress=FALSE) {
 fx<-fc<-jx<-jc<-list()
 if(numeric) {
   start<-c(a=0,b=0,c=0)
   fun<-function(x)c(2*x[1]-x[2]-1,-x[1]+2*x[2]-x[3],-x[2]+2*x[3]-1)
   jacfun<-NULL
 } else {
   start<-c(a=1.5,b=1.5)
   fun<-function(x)c(x[1]^2+x[2]^2-2,exp(x[1]-1)+x[2]^3-2)
   jacfun<-function(x)matrix(c(2*x[1],exp(x[1]-1),2*x[2],3*x[2]^2),2)
 }
 original_start<-start+0
 fn<-function(x) {
   fx[[length(fx)+1L]]<<-x;fc[[length(fc)+1L]]<<-x+0
   if(stress){junk<-numeric(32);gc(verbose=FALSE)}
   fun(x)
 }
 jac<-if(is.null(jacfun))NULL else function(x) {
   jx[[length(jx)+1L]]<<-x;jc[[length(jc)+1L]]<<-x+0
   if(stress){junk<-numeric(32);gc(verbose=FALSE)}
   jacfun(x)
 }
 ctl<-if(band)list(dsub=1,dsuper=1)else list()
 if(stress){gctorture(TRUE);on.exit(gctorture(FALSE),add=TRUE)}
 a<-nleqslv(start,fn,jac,method=method,global=global,jacobian=TRUE,control=ctl)
 if(stress)gctorture(FALSE)
 gc(verbose=FALSE)
 verify("caller input unchanged",identical(start,original_start))
 verify("finite result",all(is.finite(a$x))&&all(is.finite(a$fvec)))
 verify("documented convergence",a$termcd%in%c(1L,2L))
 verify("function names retained",all(vapply(fx,function(x)identical(names(x),names(start)),logical(1))))
 if(length(jx))verify("jacobian names retained",all(vapply(jx,function(x)identical(names(x),names(start)),logical(1))))
 list(result=a,fx=fx,fc=fc,jx=jx,jc=jc)
}
# Exact issue #16: regression assertion must fail before and pass after.
held<-copy<-list()
fn<-function(x){held[[length(held)+1L]]<<-x;copy[[length(copy)+1L]]<<-x+0;x-c(1,2)}
linear<-nleqslv(c(0,0),fn,jac=function(x)diag(2),method="Newton",global="none")
same<-identical(held,copy)
print(list(call_time=copy,retained=held,result=linear,regression_pass=same))
verify("known linear solution",identical(unname(linear$x),c(1,2)))
verify("call-time history",identical(do.call(rbind,copy),rbind(c(0,0),c(0,0),c(1,2))))
verify("original fails / corrected passes regression",identical(same,phase=="fixed"))
all<-list(linear=list(result=linear,fc=copy))
bad_f<-bad_j<-0L
for(method in c("Newton","Broyden"))for(global in c("dbldog","pwldog","qline","gline","hook","none")) {
 r<-capture(method,global)
 id<-paste(method,global,sep="/")
 if(phase=="fixed"){
   verify(paste(id,"retained fn"),identical(r$fx,r$fc))
   verify(paste(id,"retained jac"),identical(r$jx,r$jc))
 } else {
   bad_f<-bad_f+!identical(r$fx,r$fc);bad_j<-bad_j+!identical(r$jx,r$jc)
 }
 # Only intentional alias differences are excluded from numerical parity.
 all[[id]]<-r[c("result","fc","jc")]
}
for(band in c(FALSE,TRUE)){
 r<-capture(numeric=TRUE,band=band)
 if(phase=="fixed")verify("numerical Jacobian callback integrity",identical(r$fx,r$fc))
 all[[paste0("numeric/",band)]]<-r[c("result","fc","jc")]
}
if(phase=="original"){
 verify("analytic function alias defect reproduced",bad_f>0L)
 verify("analytic Jacobian alias defect reproduced",bad_j>0L)
}
if(phase=="fixed"){
 before<-readRDS("evidence/original-parity.rds")
 verify("bitwise solutions/counts/Jacobians/call-time histories",identical(all,before))
 for(method in c("Newton","Broyden")) {
   r<-capture(method=method,global="none",stress=TRUE)
   verify("GC torture analytic fn/jac integrity",identical(r$fx,r$fc)&&identical(r$jx,r$jc))
 }
 for(band in c(FALSE,TRUE)){
   r<-capture(numeric=TRUE,band=band,stress=TRUE)
   verify("GC torture numerical/banded integrity",identical(r$fx,r$fc))
 }
 # Error exits must not leave activeflag or the protection stack unusable.
 bad<-list(
  list(f=function(x)stop("deliberate function error"),j=function(x)diag(2)),
  list(f=function(x)x-c(1,2),j=function(x)matrix(1,1,1)),
  list(f=function(x)x-c(1,2),j=function(x)matrix(NA_real_,2,2)))
 for(b in bad){
   err<-tryCatch(nleqslv(c(0,0),b$f,b$j,method="Newton",global="none"),error=identity)
   verify("callback error reported",inherits(err,"error"))
   good<-nleqslv(c(0,0),function(x)x-c(1,2),function(x)diag(2),method="Newton",global="none")
   verify("clean solve after callback error",identical(unname(good$x),c(1,2)))
 }
}
saveRDS(all,paste0("evidence/",phase,"-parity.rds"))
write.table(data.frame(phase=phase,checks=checks,fn_alias_cases=bad_f,jac_alias_cases=bad_j),
 paste0("evidence/",phase,"-counts.tsv"),row.names=FALSE,sep="\t",quote=FALSE)
print(sessionInfo());cat("TARGETED",phase,"PASS",checks,"\n")
