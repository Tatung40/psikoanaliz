args<-commandArgs(TRUE);library(lavaan,lib.loc=args[1]);cat('version',as.character(packageVersion('lavaan')),'\n')
srcenv<-new.env(parent=asNamespace('lavaan'));sys.source(file.path(args[2],'R/lav_fit_cfi.R'),srcenv)
fs<-c('lav_fit_cfi','lav_fit_rni','lav_fit_tli');for(n in fs)assign(n,get(n,srcenv))
ref<-function(x,d,b,db,c,cb,k){a<-x-c*d;z<-b-cb*db;if(k==1)1-max(a,0)/max(a,z,0) else if(k==2)1-a/z else 1-(a/z)*db/d}
for(k in 1:3)for(cc in list(c(1,2),c(2,1),c(1,1),c(1+1e-12,2))){v<-get(fs[k])(20,10,100,20,c_hat=cc[1],c_hat_null=cc[2]);r<-ref(20,10,100,20,cc[1],cc[2],k);cat(fs[k],cc,'observed',v,'reference',r,'\n');if(all(cc!=1)||all(cc==1))stopifnot(abs(v-r)<1e-10) else stopifnot(abs(v-r)>.01)}
# Independent population NACOV: (X,Y)=sqrt(A)*(Z1,Z2), Z3 independent standard normal,
# A=0 or 2 with equal probability. Sigma=I, Gamma below follows Isserlis moments.
G<-diag(c(5,2,1,5,1,2));G[1,4]<-G[4,1]<-1;stopifnot(min(eigen(G,symmetric=T)$values)>0)
S<-diag(3);S[1,2]<-S[2,1]<-.5;S[1,3]<-S[3,1]<-.2;dimnames(S)<-list(c('x','y','z'),c('x','y','z'))
f<-sem('x ~~ y; x ~~ x; y ~~ y; z ~~ z',sample.cov=S,sample.nobs=200,NACOV=G,WLS.V=diag(6),ordered=FALSE,estimator='DWLS',test='scaled.shifted',sample.cov.rescale=FALSE)
cat('WLS target/baseline scaling',sprintf('%.17g',f@test[[2]]$scaling.factor),sprintf('%.17g',f@baseline$test[[2]]$scaling.factor),'\n')
print(fitMeasures(f,c('cfi','cfi.robust','rni','rni.robust','tli','tli.robust')))
# Phase2 deterministic checks, no simulated samples.
d<-HolzingerSwineford1939
f<-sem('x2 ~ x1',data=d,se='robust.huber.white',meanstructure=TRUE)
pe<-parameterEstimates(f);X<-cbind(1,d$x1);b<-solve(crossprod(X),crossprod(X,d$x2));e<-d$x2-X%*%b;A<-solve(crossprod(X));V<-A%*%crossprod(X*as.vector(e))%*%A
stopifnot(abs(pe$se[pe$op=='~']-sqrt(V[2,2]))<1e-7);cat('sandwich HC0 PASS\n')
d<-d[,c('x1','x2','x3')];d$x1[seq(1,nrow(d),7)]<-NA
model<-'x1 ~~ x1+x2+x3; x2 ~~ x2+x3; x3 ~~ x3; x1~1; x2~1; x3~1'
a<-sem(model,data=d,missing='ml');d2<-d;d2$x1<-2*d2$x1+7;b<-sem(model,data=d2,missing='ml')
stopifnot(abs(as.numeric(logLik(b)-logLik(a))+sum(!is.na(d$x1))*log(2))<1e-5)
cat('FIML observed-pattern Jacobian PASS\n')
# Minimal correction, tested against same independent equations, preserving defaults.
e<-new.env(parent=asNamespace('lavaan'));sys.source(file.path(args[3],'R/lav_fit_cfi.R'),e)
for(k in 1:3)for(cc in list(c(1,2),c(2,1),c(1,1),c(2,2),c(1+1e-12,2)))stopifnot(abs(get(fs[k],e)(20,10,100,20,c_hat=cc[1],c_hat_null=cc[2])-ref(20,10,100,20,cc[1],cc[2],k))<1e-10)
for(k in 1:3){
 stopifnot(abs(get(fs[k],e)(20,10,100,20,c_hat=2)-ref(20,10,100,20,2,1,k))<1e-10)
 stopifnot(abs(get(fs[k],e)(20,10,100,20,c_hat_null=2)-ref(20,10,100,20,1,2,k))<1e-10)
 for(delta in c(-1e-12,0,1e-12))stopifnot(abs(get(fs[k],e)(20,10,100,20,c_hat=1+delta,c_hat_null=2)-ref(20,10,100,20,1+delta,2,k))<1e-10)
}
# Public fit-measure reference uses trace(U Gamma)/df, independently from shifted statistics.
f2<-sem('x ~~ y; x ~~ x; y ~~ y; z ~~ z',sample.cov=S,sample.nobs=200,NACOV=G,WLS.V=diag(6),ordered=FALSE,estimator='DWLS',test='scaled.shifted',sample.cov.rescale=FALSE)
old<-fitMeasures(f2,c('cfi.robust','rni.robust','tli.robust'))
t<-f2@test[[1]];b<-f2@baseline$test[[1]]
expected<-sapply(1:3,function(k)ref(t$stat,t$df,b$stat,b$df,1,4/3,k))
stopifnot(all(abs(old-expected)>1e-3))
for(name in fs)assignInNamespace(name,get(name,e),ns='lavaan')
new<-fitMeasures(f2,c('cfi.robust','rni.robust','tli.robust'))
print(rbind(original=old,patched=new,reference=expected))
stopifnot(max(abs(new-expected))<1e-12)
cat('patched regression and continuity assertions PASS\n')
