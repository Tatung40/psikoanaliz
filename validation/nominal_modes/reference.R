# Base R only. Usage: Rscript reference.R ITEMS.csv RESPONSES.csv REFERENCE.csv
a<-commandArgs(TRUE);it<-read.csv(a[1]);rs<-read.csv(a[2]);out<-NULL
for(i in seq_len(nrow(rs))){
 g<-it[it$set==rs$set[i],];x<-unlist(rs[i,paste0("x",seq_len(nrow(g)))]);g<-g[!is.na(x),];x<-x[!is.na(x)]
 A<-as.matrix(g[,paste0("a",0:3)]);B<-as.matrix(g[,paste0("b",0:3)]);n<-nrow(A)
 P<-function(j,t){z<-A[j,]*t+B[j,];e<-exp(z-max(z));e/sum(e)}
 ll<-function(t)sum(sapply(1:n,function(j)log(P(j,t)[x[j]+1])))
 info<-function(t)sum(sapply(1:n,function(j){p<-P(j,t);s<-0;for(k in 1:3)for(l in (k+1):4)s<-s+(A[j,k]-A[j,l])^2*p[k]*p[l];s}))
 sc<-function(t)sum(sapply(1:n,function(j)A[j,x[j]+1]-sum(P(j,t)*A[j,])))
 own<-A[cbind(1:n,x+1)];mle<-NA;se<-NA
 if(sum(own)-sum(apply(A,1,min))>1e-9&&sum(apply(A,1,max))-sum(own)>1e-9){
  mle<-uniroot(sc,c(-200,200),tol=1e-13,maxiter=5000)$root;se<-1/sqrt(info(mle))}
 f<-function(t)ll(t)+.5*log(info(t));q<-seq(-6,6,.02);v<-sapply(q,f);k<-which.max(v)
 # every local grid peak is refined; the best and the runner-up are kept
 pk<-which(diff(sign(diff(v)))<0)+1
 z<-lapply(pk,function(k)optimize(f,q[k]+c(-.02,.02),maximum=TRUE,tol=1e-11))
 o<-if(length(z))z[order(-sapply(z,`[[`,"objective"))] else list()
 edge<-max(v[1],v[length(v)])
 out<-rbind(out,data.frame(row=i,mle=mle,se=se,wle=if(length(o))o[[1]]$maximum else NA,wle_value=if(length(o))o[[1]]$objective else NA,
  second=if(length(o)>1)o[[2]]$objective else NA,edge=edge,peaks=length(o)))}
for(k in 2:7)out[[k]]<-trimws(formatC(out[[k]],digits=15,format="g"))
write.csv(out,a[3],row.names=FALSE,quote=FALSE);cat(nrow(out),"rows",R.version.string,"\n")
