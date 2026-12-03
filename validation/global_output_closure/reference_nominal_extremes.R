args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
folder<-file.path(root,"NRM");dat<-read.csv(file.path(folder,"calibration_data.csv"),check.names=FALSE)
p<-fromJSON(file.path(folder,"parameters.json"));sv<-mirt(dat,1,itemtype="nominal",pars="values",verbose=FALSE)
for(j in seq_len(ncol(dat))){
 idx<-which(sv$item==names(dat)[j]);put<-function(name,val){ii<-idx[sv$name[idx]==name];stopifnot(length(ii)==1);sv$value[ii]<<-val}
 put("a1",1);for(k in 0:3){put(paste0("ak",k),p$slopes[j,k+1]);put(paste0("d",k),p$intercepts[j,k+1])}
}
fit<-mirt(dat,1,itemtype="nominal",pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
rows<-list()
for(code in c(0,3)){
 objective<-function(theta)-sum(vapply(seq_len(ncol(dat)),function(j)log(probtrace(extract.item(fit,j),matrix(theta))[1,code+1]),numeric(1)))
 z<-optimize(objective,interval=c(-6,6),tol=1e-10);t<-z$minimum
 g<-(objective(t+5e-5)-objective(t-5e-5))/1e-4
 g2<-(objective(t+1e-4)-objective(t-1e-4))/2e-4
 h<-(objective(t+1e-4)-2*objective(t)+objective(t-1e-4))/1e-8
 information<-testinfo(fit,matrix(t))
 rows[[length(rows)+1]]<-list(row=if(code==0)33 else 34,code=code,theta=t,uncertainty=1/sqrt(information),objective=z$objective,gradient=g,derivative_step_difference=abs(g-g2),observed_curvature=h,expected_information=information,interior=abs(t)<6-1e-4,endpoints_worse=all(c(objective(-6),objective(6))>z$objective))
}
stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),API="stats::optimize on actual mirt::probtrace likelihood; mirt::testinfo SE",optimizer="Brent, tol1e-10, same [-6,6] bounds; no exposed convergence flag",rows=rows,parameters_preserved=TRUE,item_calibrations=0,Monte_Carlo=0),file.path(root,"R_nominal_extremes.json"),auto_unbox=TRUE,digits=NA,pretty=TRUE)
