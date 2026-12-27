# Base R only. 3PL marginal likelihood by composite 10-point Gauss-Legendre quadrature on [-9, 9] (panels of 1/4), analytic score, and
# curvature by central differences of that score. nlminb with score AND curvature from a cold start, default tolerances.
# Columns: case, code, message, iterations, logL, logL(production point) - logL, free score/N, largest score at c = 0 per person, smallest
# eigenvalue of the scaled free curvature, largest distance to the production point, number of c = 0 here and in production.
# validation/exact_integration/calibration.R gave no curvature and asked for tolerances below rounding, so every run ended with code 1.
# Usage: Rscript calibration.R DATA.csv POINTS.csv CASE OUT.csv
A<-commandArgs(TRUE);X<-as.matrix(read.csv(A[1],header=FALSE));X[X<0]<-NA;P<-read.csv(A[2]);p0<-P$value[P$case==A[3]];J<-ncol(X);N<-nrow(X)
k<-1:9;m<-matrix(0,10,10);m[cbind(k,k+1)]<-m[cbind(k+1,k)]<-k/sqrt(4*k^2-1);e<-eigen(m,symmetric=TRUE);w<-1/4
q<-c(outer(e$values*w/2,seq(-9+w/2,9,w),"+"));lw<-rep(log(e$vectors[1,]^2*w),length(q)/10)+dnorm(q,log=TRUE)
key<-apply(X,1,paste,collapse=",");first<-!duplicated(key);n<-as.vector(table(factor(key,levels=key[first])));X<-X[first,,drop=FALSE]
o<-(!is.na(X)&X==1)*1;z<-(!is.na(X)&X==0)*1;i<-1:J
f<-function(p){a<-p[i];b<-p[J+i];c<-p[2*J+i];K<-length(q);u<-sweep(outer(q,b,"-"),2,a,"*");C<-rep(c,each=K);s<-plogis(u);r<-plogis(-u)
 Pr<-C+(1-C)*s;L<-o%*%t(log(Pr))+z%*%t(plogis(-u,log.p=TRUE)+rep(log1p(-c),each=K));L<-sweep(L,2,lw,"+");M<-apply(L,1,max);W<-exp(L-M);S<-rowSums(W);W<-n*W/S
 n1<-t(W)%*%o;n0<-t(W)%*%z;d<-n1*(1-C)*s*r/Pr-n0*s
 list(l=sum(n*(M+log(S))),g=c(colSums(d*outer(q,b,"-")),-a*colSums(d),colSums(n1*r/Pr)-colSums(n0)/(1-c)))}
lo<-c(rep(.05,J),rep(-12,J),rep(0,J));hi<-c(rep(40,J),rep(12,J),rep(.95,J))
H<-function(p){h<-1e-5*pmax(1,abs(p));M<-sapply(seq_along(p),function(j){up<-dn<-p;up[j]<-up[j]+h[j]
  if(p[j]-h[j]<lo[j]){up2<-up;up2[j]<-p[j]+2*h[j];return((-3*f(p)$g+4*f(up)$g-f(up2)$g)/(2*h[j]))};dn[j]<-dn[j]-h[j];(f(up)$g-f(dn)$g)/(2*h[j])});-(M+t(M))/2}
share<-colMeans(as.matrix(read.csv(A[1],header=FALSE))->Y,na.rm=TRUE);Y[Y<0]<-NA;share<-colMeans(Y,na.rm=TRUE)
r<-nlminb(c(rep(1,J),-qlogis(share),rep(.15,J)),function(p)-f(p)$l,function(p)-f(p)$g,H,lower=lo,upper=hi,control=list(iter.max=500,eval.max=1000,rel.tol=1e-11))
# Second stage in the free coordinates divided by their curvature scale: ill scaled variables end the first one with "singular convergence".
p<-r$par;on<-p<=lo;free<-!on;V<-H(p)[free,free];D<-sqrt(diag(V));put<-function(y){v<-p;v[free]<-y/D;v}
r2<-nlminb(p[free]*D,function(y)-f(put(y))$l,function(y)-f(put(y))$g[free]/D,function(y)H(put(y))[free,free]/outer(D,D),
 lower=lo[free]*D,upper=hi[free]*D)
p<-put(r2$par);h<-f(p);V<-H(p)[free,free];D<-sqrt(diag(V));ev<-eigen(V/outer(D,D),symmetric=TRUE,only.values=TRUE)$values
# A relative-convergence return can leave a resolvable score in a weak
# direction even when the predicted log-likelihood gain is below one ulp.
# Take ONE Newton step on the same face, independent of the comparison
# coefficients. Re-evaluate the full score and curvature at the new point.
stopifnot(r2$convergence==0, all(is.finite(h$g)), all(p[on]==0),
          all(h$g[on]<0), all(ev>0), all(p[free]>lo[free]), all(p<hi))
before<-p; initial<-h; scaled<-V/outer(D,D)
step<-solve(scaled,h$g[free]/D)/D
predicted<-sum(step*h$g[free])/2
trial<-p;trial[free]<-p[free]+step
stopifnot(all(is.finite(trial)), all(trial[free]>lo[free]), all(trial<hi))
nextfit<-f(trial)
score<-function(g) max(abs(g[free]))/N
# Roundoff in the sum of log masses can obscure the sign of a sub-ulp
# improvement. Never accept a worse score or cross an active constraint.
stopifnot(is.finite(nextfit$l), all(is.finite(nextfit$g)),
          nextfit$l >= h$l - .Machine$double.eps*abs(h$l),
          all(nextfit$g[on]<0))
if(score(nextfit$g)<score(h$g)){
 p<-trial;h<-nextfit;V<-H(p)[free,free];D<-sqrt(diag(V))
 ev<-eigen(V/outer(D,D),symmetric=TRUE,only.values=TRUE)$values
}
# p0 is used for comparison only. Preserve the pre-step diagnostics too.
gap<-f(p0)$l-h$l
record<-data.frame(case=A[3],code=r2$convergence,message=r2$message,iterations=r$iterations+r2$iterations,
 logLik=h$l,logLik_gap=gap,free_score_per_person=score(h$g),largest_score_at_c0=max(h$g[on])/N,
 smallest_scaled_curvature=min(ev),largest_distance=max(abs(p-p0)),c_at_0=sum(on),c_at_0_production=sum(p0==0),
 before_distance=max(abs(before-p0)),before_free_score=score(initial$g),before_condition=kappa(scaled,exact=TRUE),
 max_step=max(abs(step)),predicted_gain=predicted,actual_gain=h$l-initial$l,condition=max(ev)/min(ev),
 R=as.character(getRversion()))
write.table(record,file=A[4],sep=",",row.names=FALSE,col.names=!file.exists(A[4]),append=file.exists(A[4]))
if(length(A)>=5) write.csv(data.frame(before,after=p,score=h$g/N,active=on),A[5],row.names=FALSE)
stopifnot(score(h$g)<1e-7, min(ev)>1e-3, identical(unname(on),unname(p0==0)),
          abs(gap)<1e-8, max(abs(p-p0))<1e-5)
