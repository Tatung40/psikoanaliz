args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
dat<-read.csv(file.path(root,"data.csv"),check.names=FALSE)
cfg<-fromJSON(file.path(root,"point.json"));K<-ncol(dat);m<-length(cfg$tau)
sv<-mirt(dat,1,itemtype="rsm",pars="values",verbose=FALSE)
sv$value[sv$name=="a1"]<-1;sv$est[sv$name=="a1"]<-FALSE
for(i in seq_len(K)){
 item<-colnames(dat)[i]
 for(s in seq_len(m))sv$value[sv$item==item & sv$name==paste0("b",s)]<-cfg$delta[1]+cfg$tau[s]
 sv$value[sv$item==item & sv$name=="c"]<-cfg$delta[1]-cfg$delta[i]
 sv$est[sv$item==item & sv$name=="c"]<-i!=1
}
sv$value[sv$name=="MEAN_1"]<-0;sv$est[sv$name=="MEAN_1"]<-FALSE
sv$value[sv$name=="COV_11"]<-cfg$sigma^2;sv$est[sv$name=="COV_11"]<-TRUE
fit<-mirt(dat,1,itemtype="rsm",pars=sv,quadpts=101,theta_lim=c(-6,6),
          TOL=NaN,SE=TRUE,SE.type="Richardson",verbose=FALSE,
          technical=list(info_if_converged=FALSE))
stopifnot(is(extract.item(fit,1),"gpcmIRT"))
sefit<-fit
postSE<-mod2values(sefit)
write.csv(sv,file.path(root,"R_supplied_values.csv"),row.names=FALSE)
write.csv(postSE,file.path(root,"R_post_SE_values.csv"),row.names=FALSE)
drift<-postSE$value-sv$value
# Source-predicted last Richardson perturbation: 2*(1e-5*1000/2^3).
expected_drift<-rep(0,nrow(sv));expected_drift[sv$name=="COV_11"]<- -.0025
stopifnot(max(abs(drift-expected_drift))<1e-10)
V<-extract.mirt(sefit,"vcov")
center<-extract.mirt(sefit,"parvec")
# Fresh public no-SE fixed evaluation; never use post-derivative parameters for scoring.
fit<-mirt(dat,1,itemtype="rsm",pars=sv,quadpts=101,theta_lim=c(-6,6),
          TOL=NaN,SE=FALSE,verbose=FALSE)
v<-mod2values(fit)
stopifnot(max(abs(v$value-sv$value))<1e-12)
stopifnot(all(is.finite(V)),nrow(V)==K+m,min(eigen(V,symmetric=TRUE)$values)>0)
groups<-lapply(strsplit(rownames(V),".",fixed=TRUE),function(x)as.integer(x[-1]))
stopifnot(all(vapply(groups,function(x)length(x)>0 && all(!is.na(x)),TRUE)))
expand<-function(p){
 vv<-v$value
 for(j in seq_along(groups))vv[match(groups[[j]],v$parnum)]<-p[j]
 vv
}
point<-vapply(groups,function(g)v$value[match(g[1],v$parnum)],0.)
stopifnot(length(center)==length(point),max(abs(center-point))<1e-12)
map<-function(p){
 vv<-expand(p);bb<-vapply(seq_len(m),function(s)vv[v$item==colnames(dat)[1] & v$name==paste0("b",s)],0.)
 cc<-vapply(colnames(dat),function(it)vv[v$item==it & v$name=="c"],0.)
 c(mean(bb)-cc,bb-mean(bb),sqrt(vv[v$name=="COV_11"]))
}
J<-matrix(0,K+m+1,length(point))
for(j in seq_along(point)){
 h<-1e-5*max(1,abs(point[j]));up<-dn<-point;up[j]<-up[j]+h;dn[j]<-dn[j]-h
 J[,j]<-(map(up)-map(dn))/(2*h)
}
# Second numerical Jacobian step independently verifies covariance propagation.
J2<-matrix(0,nrow(J),ncol(J))
for(j in seq_along(point)){
 h<-5e-6*max(1,abs(point[j]));up<-dn<-point;up[j]<-up[j]+h;dn[j]<-dn[j]-h
 J2[,j]<-(map(up)-map(dn))/(2*h)
}
stopifnot(max(abs(J-J2))<1e-8)
C<-J%*%V%*%t(J)
write.csv(C,file.path(root,"R_covariance.csv"),row.names=FALSE)
write.csv(sv,file.path(root,"R_start.csv"),row.names=FALSE)
write.csv(v,file.path(root,"R_values.csv"),row.names=FALSE)
write.csv(V,file.path(root,"R_native_covariance.csv"),row.names=TRUE)
write.csv(J,file.path(root,"R_jacobian.csv"),row.names=FALSE)
trace<-lapply(seq_len(K),function(i)unname(probtrace(extract.item(fit,i),matrix(c(-2,0,2)))))
w0<-fscores(fit,method="WLE",full.scores=TRUE,full.scores.SE=TRUE,max_theta=10,theta_lim=c(-10,10),verbose=FALSE)
w1<-fscores(fit,method="WLE",full.scores=TRUE,full.scores.SE=TRUE,expected.info=TRUE,max_theta=10,theta_lim=c(-10,10),verbose=FALSE)
stopifnot(ncol(w0)==2L,ncol(w1)==2L,nrow(w0)==nrow(dat),nrow(w1)==nrow(dat))
write.csv(w0,file.path(root,"R_WLE_default.csv"),row.names=FALSE)
write.csv(w1,file.path(root,"R_WLE_expected.csv"),row.names=FALSE)
write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),
 SE_method="Richardson observed Hessian at cached parameters; TOL NaN, no optimization",
 native_covariance_names=rownames(V),native_class=class(extract.item(fit,1)),
 logLik=extract.mirt(fit,"logLik"),iterations=extract.mirt(fit,"iterations"),
 nest=extract.mirt(fit,"nest"),probability=trace,transformed_parameters=map(point),
 jacobian_two_step_error=max(abs(J-J2)),new_calibrations=0,
 SE_state_drift=drift,SE_expected_state_drift=expected_drift,
 original_center_max_difference=max(abs(center-point)),
 restored_parameter_max_difference=max(abs(v$value-sv$value))),
 file.path(root,"R_report.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
