# ML scores of nominal items with little information; the exact MLE is 0 in the first four rows and 320/51 in the last. R_LIBS selects the version.
suppressPackageStartupMessages(library(mirt));v<-as.character(packageVersion("mirt"));cat("version,slopes,x,base_R,mirt_ML\n")
go<-function(a,d,x,J){K<-length(a);D<-matrix(rep(0:(K-1),J),K);colnames(D)<-paste0("j",1:J);s<-mirt(D,1,"nominal",pars="values",verbose=FALSE)
 for(k in 1:K){s$value[s$name==paste0("ak",k-1)]<-a[k];s$value[s$name==paste0("d",k-1)]<-d[k]};s$value[s$name=="a1"]<-1;s$est<-FALSE
 o<-mirt(D,1,"nominal",pars=s,TOL=NaN,verbose=FALSE,calcNull=FALSE);g<-function(t)sapply(t,function(u){z<-a*u+d;p<-exp(z-max(z));p<-p/sum(p);sum(sapply(x,function(k)sum((a[k+1]-a)*p)))})
 r<-uniroot(g,c(-10,10)+.123,tol=1e-14)$root;e<-tryCatch(fscores(o,method="ML",response.pattern=matrix(x,1),append_response.pattern=FALSE)[1,1],error=function(e)NA)
 cat(v,paste(a,collapse=" "),paste(x,collapse=""),format(r,digits=6),format(e,digits=6),sep=",");cat("\n")}
for(e in c(1,1e-3,1e-5,1e-7))go(c(0,e,2*e),c(0,0,0),rep(1,6),6);go(c(0,-1,1),c(0,0,0),rep(0,6),6);go(c(0,51,102),c(0,10,-640),c(1,1),2)
