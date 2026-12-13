suppressMessages({library(psych);library(GPArotation);library(lavaan)})
print(body(psych::equamax))
L<-as.matrix(read.csv("L0.csv",header=FALSE)); k<-ncol(L)/(2*nrow(L))
q<-GPForth(L,method="quartimax")$loadings; e<-psych::equamax(L)$loadings; c<-cfT(L,kappa=k)$loadings
cat("psych::equamax vs quartimax",max(abs(unclass(e)-q))," vs cfT(m/2p)",max(abs(unclass(e)-c)),"\n")
X<-read.csv("/home/claude/src/factor_analyzer/tests/data/test11.csv"); f<-cfa('F1=~V1+V2+V3+V4\nF2=~V5+V6+V7+V8',X,std.lv=TRUE,meanstructure=TRUE)
pe<-parameterEstimates(f); write.csv(pe[1:16,c("est","se")],"lav11.csv",row.names=FALSE)
