suppressMessages(library(lavaan)); X<-read.csv("X.csv"); m<-'F1=~V1+V2+V3
F2=~V4+V5+V6'
out<-list()
for(inf in c("expected","observed")){f<-cfa(m,X,std.lv=TRUE,meanstructure=TRUE,information=inf,estimator="ML")
pe<-parameterEstimates(f); out[[inf]]<-pe[pe$op!="~1",c("lhs","op","rhs","est","se")]}
f<-cfa(m,X,std.lv=TRUE,meanstructure=TRUE); write.csv(cbind(out$expected,seo=out$observed$se),"lav.csv",row.names=FALSE)
write.csv(t(fitMeasures(f,c("logl","npar","aic","bic","chisq","df"))),"lavfit.csv",row.names=FALSE)
