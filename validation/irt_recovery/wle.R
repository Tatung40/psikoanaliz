# Global WLE maximum for 2PL and 3PL points, base R only. Usage: Rscript wle.R OUTDIR case ...
arg=commandArgs(TRUE);for(n in arg[-1]){d=file.path(arg[1],n);x=as.matrix(read.csv(file.path(d,"x"),header=FALSE));O=(x>=0)*1;y=ifelse(x>=0,x,0);J=ncol(x)
 p=scan(file.path(d,"est"),quiet=TRUE);a=p[1:J];b=p[J+1:J];c=if(length(p)>2*J)p[2*J+1:J] else 0*a
 L=function(t,y,O){z=sweep(outer(t,b,"-"),2,a,"*");F=plogis(z);G=plogis(-z);C=rep(c,each=length(t));P=C+(1-C)*F;Q=(1-C)*G;D=(1-C)*rep(a,each=length(t))*F*G;y%*%t(log(P))+(O-y)%*%t(log(Q))+.5*log(O%*%t(D^2/(P*Q)))}
 g=seq(-6,6,.01);B=g[max.col(L(g,y,O),"first")];w=as.matrix(read.csv(file.path(d,"people"),header=FALSE,na.strings="nan"))[,7];k=which(!is.na(w)&abs(B)<5.99)
 m=sapply(k,function(i)optimize(function(t)L(t,y[i,,drop=FALSE],O[i,,drop=FALSE]),B[i]+c(-.01,.01),maximum=TRUE,tol=1e-10)$maximum)
 cat(sprintf("%-20s WLE shown %d, withheld or unscored %d, largest gap to the global maximum %.1e\n",n,length(k),nrow(x)-length(k),max(abs(m-w[k]))))}
