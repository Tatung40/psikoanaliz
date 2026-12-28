# base R: GRM WLE, unequal category counts: probabilities by differences, information by sum (dP)^2/P, dense grid + optimize
A<-commandArgs(TRUE);d<-read.csv(A[1]);out<-NULL
for(s in unique(d$set)){z<-d[d$set==s,];f<-function(t){l<-0;I<-0;for(r in seq_len(nrow(z))){b<-as.numeric(strsplit(z$b[r]," ")[[1]]);a<-z$a[r];F<-c(1,plogis(a*(t-b)),0);Q<-c(0,plogis(-a*(t-b)),1);K<-length(b)+1
 P<-F[1:K]*Q[2:(K+1)];if(K>2)P[2:(K-1)]<-P[2:(K-1)]*-expm1(-a*diff(b));w<-F*Q;dP<-a*(w[1:K]-w[2:(K+1)]);if(!is.na(z$x[r]))  {l<-l+log(P[z$x[r]+1]);I<-I+sum((dP^2/P)[P>0])}};c(l+.5*log(I),I)}
 g<-seq(-6,6,.01);v<-sapply(g,function(t)f(t)[1]);k<-which.max(v);if(k%in%c(1,length(g))){out<-rbind(out,data.frame(set=s,theta=NA,se=NA));next}
 o<-optimize(function(t)f(t)[1],g[k]+c(-.01,.01),maximum=TRUE,tol=1e-10);out<-rbind(out,data.frame(set=s,theta=o$maximum,se=f(o$maximum)[2]^-.5))}
write.csv(out,A[2],row.names=FALSE)
