# Actual R API outputs at each engine's own archived fitted point. No item optimization.
args<-commandArgs(TRUE);root<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
for(case in c("1PL_fixed","1PL_common","2PL")){
 folder<-file.path(root,case);dat<-read.csv(file.path(folder,"data.csv"),check.names=FALSE)
 if(!file.exists(file.path(folder,"R_items.csv")))next
 p<-read.csv(file.path(folder,"R_items.csv"));grid<-matrix(seq(-4,4,length.out=81))
 sv<-mirt(dat,1,itemtype="2PL",pars="values",verbose=FALSE)
 sv$value[sv$name=="a1"]<-p$a;sv$value[sv$name=="d"]<- -p$a*p$b
 fit<-mirt(dat,1,itemtype="2PL",pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE)
 stopifnot(max(abs(mod2values(fit)$value-sv$value))<1e-12)
 saveRDS(fit,file.path(folder,"R_fixed_fit.rds"))
 prob<-sapply(seq_len(ncol(dat)),function(i)probtrace(extract.item(fit,i),grid)[,2])
 info<-sapply(seq_len(ncol(dat)),function(i)iteminfo(extract.item(fit,i),grid))
 tif<-testinfo(fit,grid)
 write.csv(prob,file.path(folder,"R_probability.csv"),row.names=FALSE)
 write.csv(info,file.path(folder,"R_information.csv"),row.names=FALSE)
 write.csv(tif,file.path(folder,"R_test_information.csv"),row.names=FALSE)
 scores<-fscores(fit,method="EAP",full.scores=TRUE,full.scores.SE=TRUE,quadpts=2001,theta_lim=c(-10,10),max_theta=10,verbose=FALSE)
 write.csv(scores,file.path(folder,"R_EAP.csv"),row.names=FALSE)
 write_json(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),parameters_preserved=TRUE,item_calibrations=0,persons=nrow(dat),scope="actual R fscores/probtrace/iteminfo/testinfo at R's own saved calibration"),
 file.path(folder,"R_postfit_reference.json"),auto_unbox=TRUE,pretty=TRUE)
}
