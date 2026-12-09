# U3/U4 v2: language-level patches (no deparse/eval), staged diagnostics. v1 errors preserved in run 48430351053.
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stage<-"start";out<-list(mirt=as.character(packageVersion("mirt")))
run<-function(name,expr){r<-tryCatch(expr,error=function(e)list(error=conditionMessage(e),stage=stage));out[[name]]<<-r}
edit<-function(e,fun){e<-fun(e);if(is.call(e))for(i in seq_along(e)[-1])if(!is.null(e[[i]]))e[[i]]<-edit(e[[i]],fun);e}
patched_fi<-function(rule){f<-mirt:::fscores.internal;hits<-0L;b<-edit(body(f),function(e){r<-rule(e);if(!identical(r,e))hits<<-hits+1L;r});body(f)<-b;attr(f,"hits")<-hits;f}
U3rule<-function(e){if(is.call(e)&&identical(e[[1]],as.name("fscores"))&&"response.pattern"%in%names(e)&&is.null(e$expected.info)&&is.null(e[["response.pattern"]])){e$expected.info<-as.name("expected.info")};e}
U4rule<-function(e){if(is.call(e)&&identical(e[[1]],as.name("<-"))&&identical(e[[2]],quote(scores[allmcat,]))&&identical(e[[3]],Inf))
 return(quote({if(any(object@Model$itemtype%in%c("nominal","nestlogit"))){allzero[]<-FALSE;allmcat[]<-FALSE};scores[allmcat,]<-Inf}));e}
with_patch<-function(f,code){o<-mirt:::fscores.internal;assignInNamespace("fscores.internal",f,"mirt");on.exit(assignInNamespace("fscores.internal",o,"mirt"));code}
set.seed(20261210);a<-matrix(rlnorm(10,.2,.2));d<-matrix(rnorm(10));dat<-simdata(a,d,1000,"dich",guess=rep(.2,10))
stage<-"U3 fit";mod<-mirt(dat,1,"3PL",verbose=FALSE,TOL=1e-6);pats<-dat[c(3,7,11),]
run("U3",{stage<-"U3 unpatched";e<-fscores(mod,response.pattern=pats,method="ML",expected.info=TRUE);o<-fscores(mod,response.pattern=pats,method="ML",expected.info=FALSE)
 th<-e[,"F1"];ref<-1/sqrt(testinfo(mod,matrix(th)));stage<-"U3 patch";f<-patched_fi(U3rule);ep<-with_patch(f,fscores(mod,response.pattern=pats,method="ML",expected.info=TRUE))
 list(hits=attr(f,"hits"),SE_expected_unpatched=e[,"SE_F1"],SE_observed=o[,"SE_F1"],SE_expected_patched=ep[,"SE_F1"],testinfo_SE=as.numeric(ref),unpatched_equals_observed=isTRUE(all.equal(e[,"SE_F1"],o[,"SE_F1"])),patched_minus_testinfo=max(abs(ep[,"SE_F1"]-ref)),theta_unchanged=max(abs(ep[,"F1"]-th)))})
run("U4",{stage<-"U4 fit";set.seed(7);J<-6;ak<-matrix(c(0,2,1,3),J,4,byrow=TRUE);dd<-matrix(c(0,.5,1,-.5),J,4,byrow=TRUE)
 dn<-simdata(matrix(1,J),dd,1500,"nominal",nominal=ak);m<-mirt(dn,1,"nominal",verbose=FALSE,TOL=1e-6);pat<-matrix(0,1,J)
 stage<-"U4 unpatched";un<-fscores(m,response.pattern=pat,method="ML")
 ll<-function(t)sum(sapply(1:J,function(j)log(probtrace(extract.item(m,j),t)[1,1])));opt<-optimize(ll,c(-20,20),maximum=TRUE)
 stage<-"U4 patch";f<-patched_fi(U4rule);pa<-with_patch(f,fscores(m,response.pattern=pat,method="ML"));ctrl<-with_patch(f,fscores(mod,response.pattern=matrix(0,1,10),method="ML"))
 list(hits=attr(f,"hits"),unpatched_theta=un[,"F1"],likelihood_argmax=opt$maximum,argmax_interior=abs(opt$maximum)<19.9,patched_theta=pa[,"F1"],patched_gap=abs(pa[,"F1"]-opt$maximum),ordered_control=ctrl[,"F1"])})
write_json(out,"READINESS_U34.json",auto_unbox=TRUE,digits=NA,pretty=TRUE);cat("READINESS_U34=",toJSON(out,auto_unbox=TRUE,digits=NA),"\n",sep="")
