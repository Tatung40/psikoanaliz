# Base R only. Highest maximum of log L, log L - t^2/2 and log L + log(I)/2 on [-6, 6], in the log domain without a probability
# floor, and posterior mean and SD by composite Gauss-Legendre quadrature, for every row of FIXTURE.csv. NA: the highest value is at an end of the domain. Usage: Rscript reference.R FIXTURE.csv ITEMS.csv MODES.csv
A<-commandArgs(TRUE);X<-read.csv(A[1],colClasses=c(set="character",pattern="character"));It<-read.csv(A[2]);G<-seq(-6,6,.005);out<-NULL
add<-function(x,y){m<-pmax(x,y);ifelse(is.finite(m),m+log1p(exp(-abs(x-y))),m)}
for(s in unique(It$set)){p<-It[It$set==s,];Y<-do.call(rbind,strsplit(X$pattern[X$set==s],""))
 one<-Y=="1";nil<-Y=="0";obs<-one|nil
 parts<-function(t){z<-outer(t,1:nrow(p),function(t,j)p$a[j]*(t-p$b[j]));k<-rep(1,length(t));u<-plogis(z,log.p=TRUE);l<-plogis(-z,log.p=TRUE)
  P<-add(l+outer(k,log(p$c)),u+outer(k,log(p$d)));Q<-add(l+outer(k,log1p(-p$c)),u+outer(k,log1p(-p$d)))
  list(P=P,Q=Q,I=exp(outer(k,2*log(p$a*(p$d-p$c)))+2*u+2*l-P-Q))}
 val<-function(q,o,n,b,m,t){v<-q$P%*%o+q$Q%*%n;if(m=="MAP")v<-v-t^2/2;if(m=="WLE")v<-v+.5*log(q$I%*%b);v}
 g<-parts(G);k<-1:9;e<-eigen({m<-matrix(0,10,10);m[cbind(k,k+1)]<-m[cbind(k+1,k)]<-k/sqrt(4*k^2-1);m},symmetric=TRUE)
 q0<-c(outer(e$values/40,seq(-14+1/40,14,1/20),"+"));lw<-rep(log(e$vectors[1,]^2/20),length(q0)/10);gq<-parts(q0)   # panels of width 1/20
 for(i in 1:nrow(Y)){o<-one[i,]*1;n<-nil[i,]*1;b<-obs[i,]*1;r<-list(set=s,pattern=X$pattern[X$set==s][i])
  for(m in c("MLE","MAP","WLE")){v<-val(g,o,n,b,m,G);N<-length(G);k<-which(c(FALSE,v[2:(N-1)]>=v[1:(N-2)]&v[2:(N-1)]>=v[3:N],FALSE))
   k<-k[v[k]>max(v)-1e-3];h<-lapply(k,function(j)optimize(function(t)val(parts(t),o,n,b,m,t),G[c(j-1,j+1)],maximum=TRUE,tol=1e-10))
   w<-which.max(sapply(h,`[[`,"objective"));edge<-max(v[c(1,N)])
   t<-if(length(w)&&h[[w]]$objective>edge)h[[w]]$maximum else NA
   if(!is.na(t)&&m!="WLE"&&all(p$c==0&p$d==1))t<-uniroot(function(t)sum(p$a*(o*plogis(p$a*(p$b-t))-n*plogis(p$a*(t-p$b))))-(m=="MAP")*t,c(-6,6),tol=1e-14)$root
   u<-sort(as.numeric(unlist(lapply(h,`[[`,"objective"))),decreasing=TRUE);r[[paste0(m,"_lead")]]<-if(length(u)>1)sprintf("%.3g",u[1]-u[2]) else "Inf"   # lead over the second maximum
   r[[m]]<-sprintf("%.9g",t);r[[paste0(m,"_value")]]<-sprintf("%.12g",max(edge,if(length(w))h[[w]]$objective))
   if(m!="MAP")r[[paste0(m,"_SE")]]<-if(is.na(t))"NA" else sprintf("%.9g",sum(parts(t)$I*b)^-.5) else{
    z<-p$a*(t-p$b);q<-plogis(z);D<-p$d-p$c;P<-p$c+D*q;d1<-p$a*D*q*(1-q);d2<-p$a*d1*(1-2*q)   # observed curvature
    H<-1-sum(o*(d2/P-(d1/P)^2)-n*(d2/(1-P)+(d1/(1-P))^2));r$MAP_SE<-sprintf("%.9g",H^-.5)}}
  l<-c(gq$P%*%o+gq$Q%*%n)+lw-q0^2/2;l<-exp(l-max(l));e1<-sum(l*q0)/sum(l);r$EAP<-sprintf("%.12g",e1);r$SD<-sprintf("%.12g",sqrt(sum(l*(q0-e1)^2)/sum(l)))
  out<-rbind(out,as.data.frame(r))}}
write.csv(out,A[3],row.names=FALSE,quote=FALSE)
