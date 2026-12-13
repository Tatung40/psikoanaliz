suppressMessages({library(lavaan);library(GPArotation)})
X<-read.csv("closure/fixed.csv"); f<-cfa('F=~0.8*a+b+c+d',X,std.lv=TRUE,meanstructure=TRUE); s<-lavInspect(f,"se"); e<-lavInspect(f,"est")
write.csv(data.frame(lam=c(e$lambda),lamse=c(s$lambda),psi=diag(e$theta),psise=diag(s$theta)),"closure/lav_fixed.csv",row.names=FALSE)
B<-read.csv("closure/big.csv"); for(n in c(1000,500)){f<-cfa('F=~a+b+c+d',B[1:n,],std.lv=TRUE); cat("lavaan N=",n," SE(lambda_a)=",lavInspect(f,"se")$lambda[1],"\n")}
X<-read.csv("closure/two.csv"); f<-withCallingHandlers(cfa('F=~a+b',X,std.lv=TRUE),warning=function(w){cat("two-indicator lavaan WARNING:",substr(gsub("\\s+"," ",conditionMessage(w)),1,110),"\n");invokeRestart("muffleWarning")})
L<-as.matrix(read.csv("L0.csv",header=FALSE)); g<-oblimin(L,gam=0.5,normalize=FALSE,eps=1e-5,maxit=500); write.csv(unclass(g$loadings),"closure/gpa_g05_L.csv",row.names=FALSE); write.csv(g$Phi,"closure/gpa_g05_Phi.csv",row.names=FALSE)
cat("GPArotation oblimin gam=.5 converged:",g$convergence," Phi lower:",round(g$Phi[lower.tri(g$Phi)],6),"\n")
