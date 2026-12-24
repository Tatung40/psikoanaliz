# independent rank certificate: moving nodes, shifted grid, a-priori rounding bounds, shifted Cholesky
dir<-commandArgs(TRUE)[1];eps<-2^-52
a0<-c(.85,1.25,1.1,1.4,.9,1.05,1.2,.8,1.3,1,1.5,.95);b0<-c(-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1,1.3,1.6,-.6)
z<-(seq(-110,109)+.5)/9;w<-dnorm(z)/9
group<-function(K,L,G){g<-rep(.12,12);u<-rep(if(K==4).92 else 1,12);if(L){g[c(1,3,7)]<-0;if(K==4)u[c(2,3,8)]<-1}
 m<-c(0,-.5,.5)[G];s<-c(1,1.2,.9)[G];th<-m+s*z
 P<-dP<-vector("list",12)
 for(j in 1:12){l<-plogis(a0[j]*(th-b0[j]));q<-plogis(-a0[j]*(th-b0[j]));P[[j]]<-list((1-g[j])*q+(1-u[j])*l,g[j]*q+u[j]*l)
  v<-l*q*(u[j]-g[j]);dP[[j]]<-list(a=v*(th-b0[j]),b=-a0[j]*v,g=q,u=-l)[1:K]}
 tb<-function(js,sub=0,k=0,abs=FALSE){m<-matrix(1,1,length(z));for(j in js){r<-if(j==sub){d<-dP[[j]][[k]];if(abs)list(base::abs(d),base::abs(d)) else list(-d,d)} else P[[j]]
   m<-rbind(sweep(m,2,r[[1]],"*"),sweep(m,2,r[[2]],"*"))[as.vector(rbind(seq_len(nrow(m)),nrow(m)+seq_len(nrow(m)))),,drop=FALSE]};m}
 full<-function(A,B,wt)as.vector(t(sweep(A,2,wt,"*")%*%t(B)))
 A<-tb(1:6);B<-tb(7:12);p<-full(A,B,w);D<-E<-matrix(0,4096,12*K+2);ds<-0;es<-0
 for(j in 1:12)for(k in 1:K){X<-if(j<7)tb(1:6,j,k) else A;Y<-if(j<7)B else tb(7:12,j,k);cc<-(j-1)*K+k;D[,cc]<-full(X,Y,w)
  Xa<-if(j<7)tb(1:6,j,k,TRUE) else A;Ya<-if(j<7)B else tb(7:12,j,k,TRUE);E[,cc]<-full(Xa,Ya,w)
  if(k==2){ds<-ds-full(X,Y,w*z);es<-es+full(Xa,Ya,w*abs(z))}}
 bc<-seq(2,12*K,K);D[,12*K+1]<--rowSums(D[,bc]);E[,12*K+1]<-rowSums(E[,bc]);D[,12*K+2]<-ds;E[,12*K+2]<-es
 list(p=p,D=D,E=E*4000*eps+1e-18)}   # libm assumed accurate to 4 ulp
col<-function(kind,gr,K){st<-if(kind=="unif7")7 else 3;ot<-10-st;k<-substr(kind,1,4);nm<-character();pd<-character()
 for(g in gr[-1]){if(k!="unif")pd<-c(pd,sprintf("s%d.1.%d",st,g));if(k!="non")pd<-c(pd,sprintf("s%d.2.%d",st,g))}
 nm<-c(pd,as.vector(outer(3:K,1:12,function(x,j)sprintf("i%d.%d",j,x))),as.vector(outer(1:2,1:12,function(x,j)sprintf("i%d.%d",j,x))))
 for(g in gr[-1])nm<-c(nm,sprintf("s%d.%d.%d",ot,if(k=="unif")2 else 1:2,g),sprintf("m%d",g),sprintf("v%d",g))
 list(d=length(pd),nm=nm,map=function(g,Dg){sapply(nm,function(s){t<-substr(s,1,1);v<-as.integer(strsplit(substring(s,2),".",fixed=TRUE)[[1]])
   if(t=="i")Dg[,(v[1]-1)*K+v[2]] else if(t=="s"){if(v[3]==g)Dg[,(v[1]-1)*K+v[2]] else 0*Dg[,1]} else if(v[1]==g)Dg[,12*K+(t=="v")+1] else 0*Dg[,1]})})}
for(K in 3:4)for(L in 0:1){G<-lapply(1:3,function(g)group(K,L,g));res<-NULL
 for(gr in list(1:3,1:2,c(1,3),2:3))for(kind in c("omni","unif3","unif7")){cm<-col(kind,gr,K);n<-length(cm$nm);M<-matrix(0,n,n);nd<-ne<-0
  for(g in gr){v<-1/G[[g]]$p/length(gr);X<-cm$map(g,G[[g]]$D);Y<-cm$map(g,G[[g]]$E);M<-M+crossprod(X,v*X);nd<-nd+sum(v*X^2);ne<-ne+sum(v*Y^2)}
  err<-2*sqrt(nd*ne)+ne+5000*eps*nd;ev<-eigen(M,TRUE,TRUE)$values;s<-.99*min(ev);chol(M-s*diag(n))
  lam<-(s-err-(n+4)*eps*sum(diag(M)))*(1-1e-11)
  f<-file.path(dir,sprintf("I%d%d_%s%s.bin",K,L,paste(gr,collapse=""),kind));Py<-matrix(readBin(f,"double",n*n),n)
  res<-rbind(res,c(n,cm$d,lam,sum(diag(M))/lam,err,max(abs(M-Py)),lam>0&&qr(M)$rank==n))}
 cat(K,L,"matrices",nrow(res),"ranks",paste(sort(unique(res[,1])),collapse="/"),"certified",all(res[,7]==1),"min lam",min(res[,3]),"max cond",max(res[,4]),"max err bound",max(res[,5]),"max |R-Python|",max(res[,6]),"\n")}
