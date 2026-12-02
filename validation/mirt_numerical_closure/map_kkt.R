# Fixed-item R mirt1.48 MAP, documented stats::optim(gr=...) route.
args<-commandArgs(TRUE);stopifnot(length(args)==2)
root<-args[1];repo<-args[2]
lines<-readLines(file.path(repo,"validation/mirt_cfa_phase1/reference.R"))
stopat<-grep("^prior<-as.numeric",lines);stopifnot(length(stopat)==1)
env<-new.env(parent=globalenv());env$phase1_args<-c(root,"evaluate_saved")
con<-textConnection(lines[seq_len(stopat-1)])
source(con,local=env);close(con)
stopifnot(env$meta$execution=="SAVED ESTIMATES / NO M-STEP",all(!env$final$est))
dat<-as.matrix(env$dat);J<-ncol(dat);Q<-env$Q;S<-env$meta$covariance
items<-lapply(seq_len(J),function(i)mirt::extract.item(env$fit,i))
A<-t(vapply(seq_len(J),function(i)vapply(seq_len(Q),function(j){
  env$final$value[env$final$item==colnames(dat)[i] & env$final$name==paste0("a",j)]
},0.),numeric(Q)))
precision<-solve(S)
make_objective<-function(x){
 objective<-function(t){
  value<-.5*as.numeric(crossprod(t,precision%*%t))
  for(i in seq_len(J)){
   p<-mirt::probtrace(items[[i]],matrix(t,1,Q))[1,]
   stopifnot(all(is.finite(p)),all(p>0))
   value<-value-log(p[x[i]+1])
  };value
 }
 gradient<-function(t){
  g<-as.numeric(precision%*%t)
  for(i in seq_len(J)){
   p<-mirt::probtrace(items[[i]],matrix(t,1,Q))[1,]
   g<-g+A[i,]*(sum((seq_along(p)-1)*p)-x[i])
  };g
 }
 list(fn=objective,gr=gradient)
}
old<-read.csv(file.path(root,"raw_R_map.csv"),check.names=FALSE)
stopifnot(nrow(old)==nrow(dat),identical(as.character(old$ID),as.character(read.csv(file.path(root,"ids.csv"))$ID)))
# Reproduce only the formerly failed R person, preserve actual termination.
probe<-make_objective(dat[23,])
raw<-optim(rep(0,Q),probe$fn,method="L-BFGS-B",lower=rep(-6,Q),upper=rep(6,Q),
           control=list(factr=1000,pgtol=1e-8,maxit=500))
raw_record<-list(person=22L,par=raw$par,convergence=raw$convergence,message=raw$message,
                 counts=raw$counts,value=raw$value,physical_gradient=probe$gr(raw$par))
# One analytic-gradient refinement from each person's OWN archived R mode.
result<-list();memo<-new.env(parent=emptyenv());checks<-list()
for(n in seq_len(nrow(dat))){
 x<-dat[n,];obj<-make_objective(x);key<-paste(x,collapse=",")
 if(exists(key,envir=memo,inherits=FALSE))answer<-get(key,envir=memo) else{
  initial<-as.numeric(old[n,paste0("F",seq_len(Q))])
  answer<-optim(initial,obj$fn,gr=obj$gr,method="L-BFGS-B",
                lower=rep(-6,Q),upper=rep(6,Q),
                control=list(factr=1000,pgtol=1e-8,maxit=500))
  assign(key,answer,envir=memo)
 }
 g<-obj$gr(answer$par);pg<-max(abs(answer$par-pmin(6,pmax(-6,answer$par-g))))
 row<-data.frame(ID=old$ID[n],Convergence=answer$convergence,
     Message=if(is.null(answer$message))"" else answer$message,
     Objective=answer$value,Projected_gradient=pg)
 for(j in seq_len(Q))row[[paste0("F",j)]]<-answer$par[j]
 result[[n]]<-row
}
# Independent finite differences of actual R probtrace objective; two steps.
t<-c(.23,-.41);obj<-make_objective(dat[1,])
for(h in c(1e-4,5e-5)){
 gn<-vapply(seq_len(Q),function(j){d<-rep(0,Q);d[j]<-h;(obj$fn(t+d)-obj$fn(t-d))/(2*h)},0.)
 checks[[length(checks)+1]]<-list(step=h,score_error=max(abs(gn-obj$gr(t))))
}
out<-file.path(root,"analytic_MAP");dir.create(out,showWarnings=FALSE)
write.csv(do.call(rbind,result),file.path(out,"map.csv"),row.names=FALSE)
jsonlite::write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),source="actual native mirt probtrace",
 raw_person22=raw_record,gradient_audit=checks,parameter_count=sum(env$final$est),
 execution="SAVED ESTIMATES / ZERO ITEM FITS",covariance=S,
 source_constraints_valid=env$meta$constraints_valid,
 analytic_optimizer="stats::optim L-BFGS-B with gr; original factr1000,pgtol1e-8,maxit500; own cached start",
 theta_bounds=c(-6,6)),file.path(out,"diagnostics.json"),pretty=TRUE,auto_unbox=TRUE,digits=NA)
