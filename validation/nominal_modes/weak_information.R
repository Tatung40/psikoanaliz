# Base R only: the score as a sum over all response patterns, sum P(pattern) (T - S(pattern)). Positive and negative parts are
# summed separately in logs, so nothing cancels. Usage: Rscript weak_information.R WEAK_ITEMS.csv WEAK_REFERENCE.csv
a<-commandArgs(TRUE);it<-read.csv(a[1]);out<-NULL;lse<-function(v){m<-max(v);m+log(sum(exp(v-m)))}
for(s in unique(it$set)){g<-it[it$set==s,];A<-as.matrix(g[,paste0("a",0:3)]);B<-as.matrix(g[,paste0("b",0:3)]);n<-nrow(g)
 pat<-as.matrix(expand.grid(rep(list(1:4),n)));tot<-function(M)rowSums(sapply(1:n,function(j)M[j,pat[,j]]))
 S<-tot(A);K<-tot(B);gap<-sum(A[cbind(1:n,g$x+1)])-S;up<-gap>1e-9;dn<-gap< -1e-9
 h<-function(t)lse((S*t+K+log(abs(gap)))[up])-lse((S*t+K+log(abs(gap)))[dn])
 r<-uniroot(h,c(-60,60),tol=1e-14,maxiter=5000)$root
 li<-lse((S*r+K+2*log(abs(gap)))[up|dn])-lse(S*r+K)
 out<-rbind(out,data.frame(set=s,theta=sprintf("%.15g",r),information=sprintf("%.15g",exp(li)),SE=sprintf("%.15g",exp(-li/2))))}
write.csv(out,a[2],row.names=FALSE,quote=FALSE)
