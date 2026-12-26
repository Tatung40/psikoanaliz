# Independent base-R marginal ML/MAP from neutral cold starts. Usage: Rscript verify.R OUTDIR [case ...]
# The Python estimate is read only after the R fit has terminated with code 0 and passed its own checks.
suppressMessages(library(mirt)); arg=commandArgs(TRUE)
B=matrix(0,61,61);i=1:60;B[cbind(i,i+1)]=B[cbind(i+1,i)]=sqrt(i);q=eigen(B,symmetric=TRUE)$values
A=0;H=1;S=1;for(i in 1:60){t=(q*H-sqrt(i-1)*A)/sqrt(i);A=H;H=t;S=S+H^2};lw=-log(S);stopifnot(abs(sum(exp(lw))-1)<1e-12)
estep=function(Y,l){L=sweep(Y%*%t(l),2,lw,"+");u=apply(L,1,max);W=exp(L-u);s=rowSums(W);list(o=sum(u+log(s)),R=crossprod(W/s,Y))}
polyitem=function(p,case,C,q){m=C-1;a=if(case=="PCM")1 else p[1];b=tail(p,m);n=length(q)
 if(case=="NRM"){Z=cbind(0,outer(q,p[1:m])+rep(p[m+1:m],each=n));Z=Z-apply(Z,1,max);l=Z-log(rowSums(exp(Z)));return(list(P=exp(l),l=l))}
 h=outer(q,b,"-");z=a*h
 if(case=="GRM"){L=plogis(z);U=plogis(-z);P=cbind(U[,1],L[,-m,drop=FALSE]*U[,-1,drop=FALSE]*-expm1(z[,-1,drop=FALSE]-z[,-m,drop=FALSE]),L[,m]);return(list(P=P,l=log(P),s=L*U,h=h))}
 Z=cbind(0,t(apply(z,1,cumsum)));Z=Z-apply(Z,1,max);l=Z-log(rowSums(exp(Z)));list(P=exp(l),l=l,h=h)}
polymodel=function(x,case,C){J=ncol(x);m=C-1;K=switch(case,NRM=2*m,PCM=m,C)
 Y=do.call(cbind,lapply(1:J,function(j)outer(x[,j],0:m,"==")*1));Y[is.na(Y)]=0
 f=function(v){V=matrix(v,J,K,byrow=TRUE);it=lapply(1:J,function(j)polyitem(V[j,],case,C,q));e=estep(Y,do.call(cbind,lapply(it,`[[`,"l")));G=V*0
  for(j in 1:J){r=e$R[,C*(j-1)+1:C];o=it[[j]]
   if(case=="GRM"){D=r/o$P;D=(D[,-1,drop=FALSE]-D[,-C,drop=FALSE])*o$s;G[j,]=c(sum(o$h*D),-V[j,1]*colSums(D))}
   else{d=r-o$P*rowSums(r);if(case=="NRM")G[j,]=c(colSums(d[,-1]*q),colSums(d[,-1]))else{T=t(apply(d[,C:1],1,cumsum))[,m:1,drop=FALSE];G[j,]=if(case=="PCM")-colSums(T)else c(sum(T*o$h),-V[j,1]*colSums(T))}}}
  list(o=e$o,g=as.vector(t(G)),ll=e$o)}
 n0=seq(-1,1,length.out=m);row=switch(case,NRM=c(seq(.5,1.5,length.out=m),0*n0),PCM=n0,c(1,n0))
 r=list(f=f,st=rep(row,J),lo=rep(switch(case,NRM=c(rep(-5,m),rep(-6,m)),PCM=rep(-6,m),c(.1,rep(-6,m))),J),hi=rep(switch(case,NRM=c(rep(5,m),rep(6,m)),PCM=rep(6,m),c(5,rep(6,m))),J),closed=rep(FALSE,J*K))
 if(case=="GRM"){r$to=function(u){U=matrix(u,J,C,byrow=TRUE);U[,-1]=t(apply(cbind(U[,2],exp(U[,-(1:2),drop=FALSE])),1,cumsum));as.vector(t(U))}   # ordered chart: a, b1, log gaps
  r$back=function(u,g){U=matrix(u,J,C,byrow=TRUE);G=matrix(g,J,C,byrow=TRUE);T=t(apply(G[,C:2,drop=FALSE],1,cumsum))[,m:1,drop=FALSE];as.vector(t(cbind(G[,1],T[,1],T[,-1,drop=FALSE]*exp(U[,-(1:2),drop=FALSE]))))}
  r$ust=rep(c(1,n0[1],log(diff(n0))),J);r$ulo=rep(c(.1,-6,rep(-12,m-1)),J);r$uhi=rep(c(5,6,rep(3,m-1)),J)}
 r}
binmodel=function(x,case,map){J=ncol(x);O=!is.na(x);y=ifelse(O,x,0);Y=cbind(y,O-y);k=switch(case,"2PL"=2,"3PL"=3,"4PL"=4,0)
 ix=switch(case,"1PL_fixed"=rbind(0*1:J,1:J,0,0),"1PL_common"=rbind(rep(1,J),1+1:J,0,0),t(sapply(1:4,function(h)if(h<=k)(h-1)*J+1:J else rep(0,J))))
 full=function(v){P=rbind(rep(1,J),0,0,1);P[ix>0]=v[ix[ix>0]];P};n=max(ix);kd=sapply(1:n,function(i)which(ix==i,arr.ind=TRUE)[1,1])
 f=function(v){p=full(v);a=p[1,];b=p[2,];c=p[3,];d=p[4,];z=sweep(outer(q,b,"-"),2,a,"*");F=plogis(z);G=plogis(-z);cc=rep(c,each=61);D=rep(d-c,each=61);P=cc+D*F;Q=1-rep(d,each=61)+D*G
  e=estep(Y,cbind(log(P),log(Q)));r=e$R[,1:J]/P-e$R[,J+1:J]/Q;w=D*F*G;h=outer(q,b,"-");g=rbind(colSums(r*w*h),-a*colSums(r*w),colSums(r*G),colSums(r*F));o=e$o
  if(map){if(case!="1PL_fixed"){o=o+sum(dlnorm(a,0,.5,TRUE));g[1,]=g[1,]-1/a-4*log(a)/a};if(case%in%c("1PL_fixed","3PL","4PL")){o=o+sum(dnorm(b,0,2,TRUE));g[2,]=g[2,]-b/4};if(k>2){o=o+sum(dbeta(c,2,8,log=TRUE));g[3,]=g[3,]+1/c-7/(1-c)};if(k>3){o=o+sum(dbeta(d,8,2,log=TRUE));g[4,]=g[4,]+7/d-1/(1-d)}}
  s=numeric(n);for(h in 1:4)for(j in 1:J)if(ix[h,j])s[ix[h,j]]=s[ix[h,j]]+g[h,j];list(o=o,g=s,ll=e$o)}
 st=c(1,0,.15,.9)[kd];st[ix[2,]]=-qlogis(colSums(y)/colSums(O));list(f=f,full=full,st=st,lo=c(.1,-6,0,.5)[kd],hi=c(5,6,.5,1)[kd],closed=kd==3&!map)}
jac=function(g,v,s=1e-4,lo=v*0-Inf){H=sapply(seq_along(v),function(i){e=v*0;e[i]=s*max(1,abs(v[i]))
 if(v[i]-e[i]<lo[i])(3*g(v)-4*g(v+e)+g(v+2*e))/(2*e[i]) else (g(v-e)-g(v+e))/(2*e[i])});(H+t(H))/2}   # inward second-order difference at a bound
for(n in if(length(arg)>1)arg[-1] else list.files(arg[1])){d=file.path(arg[1],n);if(!file.exists(file.path(d,"meta.json")))next
 M=jsonlite::fromJSON(file.path(d,"meta.json"));x=as.matrix(read.csv(file.path(d,"x"),header=FALSE));x[x<0]=NA;N=nrow(x);J=ncol(x);C=M$C;po=C>2
 m=if(po)polymodel(x,M$model,C)else binmodel(x,M$model,M$estimation=="MAP")
 if(nzchar(Sys.getenv("NATURAL"))){if(po){m$lo=rep(c(1e-3,rep(-60,C-1)),J);m$hi=rep(c(60,rep(60,C-1)),J);if(!is.null(m$to)){m$ulo=rep(c(1e-3,-60,rep(-12,C-2)),J);m$uhi=rep(c(60,60,rep(4,C-2)),J)}}   # the model's own space, not the library's limits
  else{k3=m$hi==.5;m$lo[m$lo==.1]=1e-3;m$lo[m$lo==-6]=-60;m$hi=ifelse(k3,.999,60)}}
 if(is.null(m$to)){m$to=identity;m$back=function(u,g)g;m$ust=m$st;m$ulo=m$lo;m$uhi=m$hi}
 gr=function(u)m$back(u,m$f(m$to(u))$g)
 if(n%in%c("1pl_fixed_map_350x6","grm_masked_120x5x3_blank"))cat("   earlier settings (no Hessian, rel.tol 1e-12):",nlminb(m$ust,function(u)-m$f(m$to(u))$o,function(u)-gr(u),lower=m$ulo,upper=m$uhi,control=list(eval.max=2000,iter.max=1000,rel.tol=1e-12))$message,"\n")
 o=nlminb(m$ust,function(u)-m$f(m$to(u))$o,function(u)-gr(u),function(u)jac(gr,u,1e-5,m$ulo),lower=m$ulo,upper=m$uhi,control=list(eval.max=2000,iter.max=1000,rel.tol=1e-10))
 if(o$convergence!=0)stop(n,": not converged, ",o$message,", score/N ",max(abs(m$f(m$to(o$par))$g))/N);v=m$to(o$par);act=m$closed&v<=1e-9&m$f(v)$g<0;v[act]=0;fr=which(!act);g=function(w){z=v;z[fr]=w;m$f(z)$g[fr]}
 for(k in 1:6){s=g(v[fr]);if(max(abs(s))/N<=1e-11)break;v[fr]=v[fr]+solve(jac(g,v[fr]),s)}
 z=m$f(v);I1=jac(g,v[fr]);I2=jac(g,v[fr],5e-5);I=(4*I2-I1)/3;D=sqrt(diag(I));gap=if(M$model=="GRM")min(apply(matrix(v,J,C,byrow=TRUE)[,-1,drop=FALSE],1,diff))else 1
 stopifnot(max(abs(z$g[fr]))/N<=1e-9,all(z$g[act]<0),all(v[fr]>m$lo[fr]+1e-4&v[fr]<m$hi[fr]-1e-4),gap>1e-4,min(eigen(I,TRUE)$values)>0,kappa(I,exact=TRUE)<=1e8,max(abs(I1-I2)/outer(D,D))<=.001)
 # ---- comparison starts here
 write(jsonlite::toJSON(list(parameters=v,objective=z$o,SE=if(any(act))NULL else sqrt(diag(solve(I))),boundary=which(act)-1,R=R.version.string),digits=NA,auto_unbox=FALSE,null="null"),file.path(d,"R.json"))
 est=scan(file.path(d,"est"),quiet=TRUE);cat(sprintf("%-26s R code 0 (%s), score/N %.0e\n",n,o$message,max(abs(z$g[fr]))/N))
 cat(sprintf("   parameters %.1e  objective %.1e  logLik %.1e",max(abs(v-est)),abs(z$o-M$objective),abs(z$ll-M$LL)))
 cv=file.path(d,"cov");if(file.exists(cv)){V=as.matrix(read.csv(cv,header=FALSE));R=solve(I);s=sqrt(diag(R));cat(sprintf("  relative SE %.1e  covariance %.1e",max(abs(sqrt(diag(V))/s-1)),max(abs(V-R)/outer(s,s))))}else cat("  c = 0 for the same items:",identical(which(v==0),which(est==0)))
 if(nzchar(Sys.getenv("POINTS_ONLY"))){cat("\n");next}
 # persons: pinned mirt at the Python point (EAP, WLE), exact base-R roots (MAP, MLE)
 X=as.matrix(read.csv(file.path(d,"people"),header=FALSE,na.strings="nan"));dd=as.data.frame(x);names(dd)=paste0("I",1:J)
 ty=if(po)switch(M$model,GRM="graded",NRM="nominal","gpcm")else if(M$model%in%c("3PL","4PL"))M$model else "2PL"
 pv=mirt(dd,1,ty,pars="values",verbose=FALSE);set=function(j,nm,val)pv$value[pv$item==names(dd)[j]&pv$name==nm]<<-val
 if(po){W=matrix(est,J,byrow=TRUE);mm=C-1;for(j in 1:J){if(M$model=="NRM"){set(j,"a1",1);for(k in 0:mm){set(j,paste0("ak",k),c(0,W[j,1:mm])[k+1]);set(j,paste0("d",k),c(0,W[j,mm+1:mm])[k+1])}}else{a=if(M$model=="PCM")1 else W[j,1];b=tail(W[j,],mm);set(j,"a1",a);if(M$model=="GRM")for(k in 1:mm)set(j,paste0("d",k),-a*b[k])else for(k in 0:mm)set(j,paste0("d",k),c(0,-a*cumsum(b))[k+1])}}
  tr=function(th)lapply(1:J,function(j)polyitem(W[j,],M$model,C,th)$l)}else{P=m$full(est);for(j in 1:J){set(j,"a1",P[1,j]);set(j,"d",-P[1,j]*P[2,j]);if(ty=="3PL")set(j,"g",P[3,j])}
  tr=function(th)lapply(1:J,function(j){z=plogis(P[1,j]*(th-P[2,j]));w=P[3,j]+(P[4,j]-P[3,j])*z;cbind(log1p(-w),log(w))})}
 fx=suppressWarnings(suppressMessages(mirt(dd,1,ty,pars=pv,TOL=NaN,verbose=FALSE)));keep=rowSums(!is.na(x))>0
 E=suppressWarnings(fscores(fx,method="EAP",full.scores.SE=TRUE,quadpts=241,theta_lim=c(-9,9)))[keep,];W1=suppressWarnings(fscores(fx,method="WLE",max_theta=6,theta_lim=c(-9,9)))[keep,1]
 cat(sprintf("\n   EAP %.1e  posterior SD %.1e  WLE %.1e",max(abs(E[,1]-X[keep,1])),max(abs(E[,2]-X[keep,2])),max(abs(W1-X[keep,7]),na.rm=TRUE)))
 dl=function(th,r,map){h=1e-5;p=tr(c(th-h,th+h));s=0;for(j in which(!is.na(r)))s=s+(p[[j]][2,r[j]+1]-p[[j]][1,r[j]+1])/(2*h);s-map*th}
 pick=which(keep);if(length(pick)>120)pick=pick[round(seq(1,length(pick),length.out=120))]
 for(k in c(3,5)){e=sapply(pick,function(i)if(is.na(X[i,k]))NA else {t0=X[i,k];uniroot(dl,c(t0-.05,t0+.05),r=x[i,],map=k==3,tol=1e-11)$root-t0});cat(sprintf("  %s %.1e (%d)",c("","","MAP","","MLE")[k],max(abs(e),na.rm=TRUE),sum(!is.na(e))))}
 cat("\n")}
