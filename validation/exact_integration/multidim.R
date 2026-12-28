# Independent check of multidimensional EAP, posterior SD, MAP and log marginal likelihood at fixed items.
# 1. Base R: product trapezoidal rule, step .05 on [-6.5, 6.5]^2, probabilities written out per model; MAP by optim.
# 2. R mirt 1.48: fscores EAP on a 121-point grid per axis with the same fixed parameters (2PL and GRM).
# Usage: Rscript multidim.R ITEMS.csv RESPONSES.csv OUT.csv [library path]
A<-commandArgs(TRUE);it<-read.csv(A[1],check.names=FALSE);X<-read.csv(A[2],check.names=FALSE);g<-seq(-6.5,6.5,.05);T<-as.matrix(expand.grid(g,g));out<-NULL
prob<-function(m,z,t){n<-nrow(t)          # z: rows of one item, a1 a2 d per category (nominal form) or per threshold (graded)
 if(m=="GRM"){e<-sapply(seq_len(nrow(z)),function(k)plogis(t%*%c(z$a1[k],z$a2[k])+z$d[k]));e<-matrix(e,n);F<-cbind(1,e,0);return(log(F[,-ncol(F),drop=FALSE]-F[,-1,drop=FALSE]))}
 u<-sapply(seq_len(nrow(z)),function(k)t%*%c(z$a1[k],z$a2[k])+z$d[k]);u<-matrix(u,n);u-apply(u,1,max)-log(rowSums(exp(u-apply(u,1,max))))}
for(s in unique(it$set)){z<-it[it$set==s,];x<-X[X$set==s,];r<-z$r[1];S<-matrix(c(1,r,r,1),2);Pi<-solve(S);m<-z$model[1];J<-max(z$item)
 L<-lapply(1:J,function(j)prob(m,z[z$item==j,],T));pr<- -.5*rowSums((T%*%Pi)*T)-log(2*base::pi)-.5*log(det(S))
 for(i in seq_len(nrow(x))){y<-as.numeric(x[i,paste0("y",1:J)]);l<-pr;for(j in 1:J)if(!is.na(y[j]))l<-l+L[[j]][,y[j]+1]
  w<-exp(l-max(l));M<-sum(w);w<-w/M;e<-colSums(w*T);v<-colSums(w*T^2)-e^2
  f<-function(t)-sum(sapply(which(!is.na(y)),function(j)prob(m,z[z$item==j,],matrix(t,1))[y[j]+1]))+.5*sum(t*(Pi%*%t))
  o<-optim(T[which.max(l),],f,method="BFGS",control=list(reltol=1e-15,maxit=500))
  out<-rbind(out,data.frame(set=s,row=i,e1=e[1],e2=e[2],s1=sqrt(v[1]),s2=sqrt(v[2]),m1=o$par[1],m2=o$par[2],logm=max(l)+log(M*.05^2),mirt1=NA,mirt2=NA,mirts1=NA,mirts2=NA))}
 if(length(A)>3&&m%in%c("2PL","GRM")){.libPaths(c(A[4],.libPaths()));suppressMessages(library(mirt))
  Y<-as.matrix(x[,paste0("y",1:J)]);K<-if(m=="GRM")nrow(z[z$item==1,])else 1;full<-rbind(Y,matrix(rep(0:K,J),K+1));mm<-mirt.model(paste0("F1=1-",J,"\nF2=1-",J,"\nCOV=F1*F2"))
  p<-mirt(full,mm,itemtype=if(m=="GRM")"graded" else "2PL",pars="values",technical=list(customK=rep(K+1,J)));q<-if(m=="GRM")z else z[z$cat==1,]
  for(j in 1:J){b<-q[q$item==j,];n<-paste0("y",j);p$value[p$item==n&p$name=="a1"]<-b$a1[1];p$value[p$item==n&p$name=="a2"]<-b$a2[1];for(k in 1:K)p$value[p$item==n&p$name==(if(m=="GRM")paste0("d",k)else"d")]<-b$d[k]}
  p$value[p$name=="COV_21"]<-r;p$est<-FALSE;fit<-mirt(full,mm,itemtype=if(m=="GRM")"graded" else "2PL",pars=p,TOL=NaN,verbose=FALSE,technical=list(customK=rep(K+1,J)))
  h<-fscores(fit,method="EAP",full.scores.SE=TRUE,quadpts=121,theta_lim=c(-6.5,6.5),response.pattern=Y);h<-h[,c("F1","F2","SE_F1","SE_F2")];out[out$set==s,c("mirt1","mirt2","mirts1","mirts2")]<-h}}
write.csv(out,A[3],row.names=FALSE)
