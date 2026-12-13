suppressMessages(library(lavaan)); T<-"/home/claude/src/factor_analyzer/tests"
mk<-function(j){x<-gsub("[{}\" ]","",paste(readLines(j,warn=FALSE),collapse="")); fs<-regmatches(x,gregexpr("[A-Za-z0-9_]+:\\[[^]]*\\]",x))[[1]]
  paste(sapply(fs,function(f){p<-strsplit(f,":\\[")[[1]];paste0(p[1],"=~",gsub(",","+",sub("\\]","",p[2])))}),collapse="\n")}
out<-function(nm,f){i<-lavInspect(f,"est");s<-lavInspect(f,"se");m<-fitMeasures(f,c("logl","npar","aic","bic"))
  write.csv(data.frame(lam=c(i$lambda),lamse=c(s$lambda)),paste0("closure/lav_",nm,"_lam.csv"),row.names=FALSE)
  write.csv(data.frame(psi=diag(i$theta),psise=diag(s$theta)),paste0("closure/lav_",nm,"_psi.csv"),row.names=FALSE)
  write.csv(fitted(f)$cov,paste0("closure/lav_",nm,"_sigma.csv"),row.names=FALSE); write.csv(t(m),paste0("closure/lav_",nm,"_fit.csv"),row.names=FALSE)}
for(t in c("test11","test12","test14")){X<-read.csv(paste0(T,"/data/",t,".csv"),check.names=FALSE); if(t=="test14") X<-X[,-1]
  out(t,cfa(mk(paste0(T,"/model/",t,".json")),X,std.lv=TRUE,meanstructure=TRUE))}
S<-as.matrix(read.csv(paste0(T,"/data/test13.csv"),row.names=1)); mu<-setNames(rep(0,ncol(S)),colnames(S))
out("test13",cfa(mk(paste0(T,"/model/test13.json")),sample.cov=S,sample.mean=mu,sample.nobs=64,std.lv=TRUE,meanstructure=TRUE,sample.cov.rescale=FALSE))
for(k in c("phi","hey","ridge")){X<-read.csv(paste0("closure/",k,".csv")); m<-if(k=="phi") 'F1=~a+b+c\nF2=~d+e+f' else 'F=~a+b+c'
  f<-withCallingHandlers(cfa(m,X,std.lv=TRUE,meanstructure=TRUE),warning=function(w){cat(k,"lavaan WARNING:",substr(conditionMessage(w),1,90),"\n");invokeRestart("muffleWarning")}); out(k,f)}
X<-read.csv("closure/hey.csv"); f<-cfa('F=~a+b+c\na~~va*a\nb~~vb*b\nc~~vc*c\nva>0.005\nvb>0.005\nvc>0.005',X,std.lv=TRUE,meanstructure=TRUE); out("heybound",f)
cat("lavaan heybound est:",round(c(lavInspect(f,"est")$lambda,diag(lavInspect(f,"est")$theta)),8),"\n")
