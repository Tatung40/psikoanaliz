suppressMessages(library(mirt))
for(k in c("2PL","3PL")){X<-read.csv(paste0("X",tolower(k),".csv")); it<-if(k=="2PL") "2PL" else "3PL"
 m<-mirt(X,1,itemtype=it,SE=TRUE,SE.type="Oakes",TOL=1e-10,quadpts=61,verbose=FALSE,technical=list(NCYCLES=20000))
 cf<-coef(m,IRTpars=TRUE,printSE=TRUE); est<-t(sapply(cf[1:6],function(x)x["par",])); se<-t(sapply(cf[1:6],function(x)x["SE",]))
 write.csv(cbind(est,se=se),paste0("mirt_",k,".csv"),row.names=FALSE); cat(k,"mirt logLik",logLik(m)," converged",extract.mirt(m,"converged")," secondordertest",extract.mirt(m,"secondordertest"),"\n")}
X<-read.csv("X2pl.csv"); m<-mirt(X,1,itemtype="Rasch",SE=TRUE,SE.type="Oakes",TOL=1e-10,quadpts=61,verbose=FALSE)
cat("Rasch logLik",logLik(m)," sd(theta)=",sqrt(coef(m)$GroupPars["par","COV_11"]),"\n"); write.csv(t(sapply(coef(m,IRTpars=TRUE)[1:6],function(x)x["par",])),"mirt_Rasch.csv",row.names=FALSE)
