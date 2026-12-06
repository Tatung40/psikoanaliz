
suppressPackageStartupMessages({library(mfrmr);library(jsonlite)})
stopifnot(as.character(packageVersion("mfrmr"))=="0.3.2")
out<-"validation-output/master/mfrmr";dir.create(out,recursive=TRUE,showWarnings=FALSE)
d<-read.csv("examples/mfrm/four_facet.csv",stringsAsFactors=FALSE,check.names=FALSE)
write_json(list(version=as.character(packageVersion("mfrmr")),source="d4ff3c842297ba7c2647c6c13663f5d097b955b4",columns=names(d),formula="RSM/MML; item+rater+facet1; free normal mean+variance; sumzero; GH61",maxit=400,reltol=1e-9),file.path(out,"CLAIM.json"),auto_unbox=TRUE,pretty=TRUE)
names(d)<-c(person_id="person",item_id="item",rater_id="rater",score="score",task_id="facet1")[names(d)]
attempted<-0L
t<-proc.time();setTimeLimit(cpu=120,elapsed=150,transient=TRUE)
a<-tryCatch({
 stopifnot(all(c("person","item","rater","facet1","score")%in%names(d)))
 p<-unique(d["person"])
 attempted<-1L
 fit<-fit_mfrm(d,person="person",facets=c("item","rater","facet1"),score="score",model="RSM",method="MML",population_formula=~1,person_data=p,rating_min=0,rating_max=max(d$score),person_score="EAP",control=list(quad_points=61L,mml_integration="fixed",maxit=400L,reltol=1e-9))
 saveRDS(fit,file.path(out,"RAW_FIT.rds"))
 write_json(list(facets=fit$facets,steps=fit$steps,population=fit$population,xi=fit$xi,xi_layout=fit$xi_layout,covariance=vcov(fit,component="design"),converged=fit$converged,loglik=fit$loglik,iterations=fit$iterations,max_abs_grad=fit$max_abs_grad,readiness=fit$readiness,boundary=fit$boundary_audit),file.path(out,"ITEM_RAW.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
 list(completed=TRUE,converged=isTRUE(fit$converged),iterations=fit$iterations,max_abs_grad=fit$max_abs_grad,loglik=fit$loglik,readiness=fit$readiness)
},error=function(e)list(completed=FALSE,error=conditionMessage(e)))
setTimeLimit(cpu=Inf,elapsed=Inf,transient=FALSE)
a$CPU_seconds<-unname(sum((proc.time()-t)[1:2]));a$elapsed_seconds<-unname((proc.time()-t)[3]);a$new_R_calibrations<-attempted
write_json(a,file.path(out,"DIAGNOSTICS.json"),auto_unbox=TRUE,pretty=TRUE,digits=NA)
cat("MASTER_MFRMR=",toJSON(a,auto_unbox=TRUE,digits=NA),"\n",sep="")
