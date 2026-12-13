suppressMessages({library(psych);library(GPArotation)}); X<-read.csv("XE.csv")
for(r in c("none","oblimin","promax")){f<-fa(X,3,fm="ml",rotate=r); o<-order(-colSums(f$loadings^2))
cat(r,"h2:",round(f$communality,6),"\n STAT",round(f$STATISTIC,4),"dof",f$dof,"\n")
if(!is.null(f$Phi)) {cat(" Phi lower:",round(f$Phi[lower.tri(f$Phi)],4),"\n"); print(round(unclass(f$loadings),4))}}
