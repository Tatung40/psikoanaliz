# No optimization. Re-evaluate the same physical point independently.
candidate=function(f,out){
 raw=readBin(f,numeric(),n=2e6)
 i=0
 take=function(n){ix=i+seq_len(n);i<<-i+n;raw[ix]}
 K=take(1);role=take(1);n=take(1);A=3*n;d=4;m=12*(K-2)
 grids=lapply(c(61,201),function(k)list(z=take(k),lw=take(k)))
 ix=function(g,full){
  u=1:(12*K);j=12*K
  if(g>1){
    for(k in 1:(g-1)){
     if(full){u[2*K+1:2]=j+1:2;j=j+2}
     u[6*K+1:2]=j+1:2;j=j+2
     if(k==g-1)u=c(u,j+1:2)
     j=j+2
    }
  }
  u
 }
 saved=role==3;if(saved)role=0;post=role==2;if(post)role=1
 npar=12*K+8+4*role
 X=take(npar);lo=take(npar);hi=take(npar)
 stopifnot(all(X>=lo),all(X<=hi))
 Y=lapply(1:3,function(g)matrix(take(12000),1000,12,byrow=TRUE))
 projection=if(i<length(raw))take(12*K+12) else NULL
 stopifnot(i==length(raw))
 delta=unlist(lapply(2:3,function(g)ix(g,TRUE)[2*K+1:2]))
 gamma=unlist(lapply(1:12,function(j)(j-1)*K+3:K))
 ord=c(delta,gamma,setdiff(1:(12*K+12),c(delta,gamma)))
 T=diag(12*K+12)[,ord]
 T[delta,match(2*K+1:2,ord)]=rbind(diag(2),diag(2))
 weights=lapply(Y,function(y){
    py=y[1:n,,drop=FALSE]
    keys=drop(py%*%2^(0:11))
    list(y=py[!duplicated(keys),,drop=FALSE],counts=tabulate(match(keys,unique(keys))))
 })
 log=list()
 emit=function(label,v){
   write(paste(label,paste(sprintf("%.17g",v),collapse=' ')),file=out,append=TRUE)
 }
 metrics=function(pair){
   B=pair[[2]];e=eigen(B,symmetric=TRUE,only.values=TRUE)$values
   ok=min(e)>0 && max(e)/min(e)<=1e8 && max(abs(pair[[1]]-B)/sqrt(outer(diag(B),diag(B))))<=.001
   c(ok,min(e))
 }
 for(j in 1:2){
   z=grids[[j]]$z;lw=grids[[j]]$lw
   calc=function(v,g){
     par=matrix(v[1:(12*K)],12,K,byrow=TRUE)
     lat=if(g==1)c(0,1) else tail(v,2)
     a=gridscore(par,lat[1],lat[2],weights[[g]]$y,weights[[g]]$counts,z,lw,j==1)
     a$score=a$score[seq_along(v)]
     a
   }
   vals=lapply(1:3,function(g)calc(X[ix(g,role)],g))
   S=numeric(npar)
   for(g in 1:3){u=ix(g,role);S[u]=S[u]+vals[[g]]$score}
   hitL=X-lo<=1e-6;hitU=hi-X<=1e-6
   kkt=max(abs(ifelse(hitL,pmax(S,0),ifelse(hitU,pmin(S,0),S))))/A
   emit(paste0('grid',j),c(sum(sapply(vals,'[[','ll')),kkt,S))
   if(!post && kkt>1e-5)return(invisible(NULL))
   blocks=lapply(1:3,function(g){
     u=ix(g,role);x=X[u];p=length(u)
     lapply(c(.0001,.00005),function(step){
       M=matrix(0,p,p)
       for(h in 1:p){
        dx=step*max(1,abs(x[h]))
        L=x[h]-lo[u[h]];R=hi[u[h]]-x[h]
        if(min(L,R)<=1e-6){
          dir=if(L<=1e-6)1 else -1
          dx=dir*min(dx,max(L,R)/3)
          v=x;v[h]=x[h]+dx;v2=x;v2[h]=x[h]+2*dx
          M[,h]=(3*vals[[g]]$score-4*calc(v,g)$score+calc(v2,g)$score)/(2*dx)
        }else{
          dx=min(dx,L/2,R/2)
          v=x;v[h]=x[h]+dx;v2=x;v2[h]=x[h]-dx
          M[,h]=(calc(v2,g)$score-calc(v,g)$score)/(2*dx)
        }
       }
       (M+t(M))/2
     })
   })
   assemble=function(full)lapply(1:2,function(k){
     M=matrix(0,12*K+8+4*full,12*K+8+4*full)
     for(g in 1:3){u=ix(g,full);M[u,u]=M[u,u]+blocks[[g]][[k]]}
     M
   })
   own=metrics(assemble(role));emit(paste0('own',j),own)
   if(!post && !own[1])return(invisible(NULL))
   if(!role){
     H=assemble(TRUE);v=metrics(H);emit(paste0('embed',j),v)
     if(!v[1])return(invisible(NULL))
     v=metrics(lapply(H,function(h){
       J=crossprod(T,h%*%T);a=seq_len(4+m)
       J[a,a]-J[a,-a]%*%solve(J[-a,-a],J[-a,a])
     }))
     emit(paste0('resid',j),v)
     if(!v[1])return(invisible(NULL))
   }
 }
 F=G=NULL;scores=list()
 for(g in 1:3){
   u=ix(g,role);x=X[u];par=matrix(x[1:(12*K)],12,K,byrow=TRUE)
   if(K==3)par=cbind(par,1)
   lat=if(g==1)c(0,1) else tail(x,2)
   tbl=if(saved)retained(g) else pointTable(K,par,lat[1],lat[2])
   M=T[ix(g,TRUE),,drop=FALSE]
   if(g==1)M=rbind(M,0,0)
   if(K==4)M[seq(4,48,4),]=-M[seq(4,48,4),]
   k=1+drop(Y[[g]]%*%2^(0:11))
   U=screenU(tabulate(k[-(1:n)],4096),tbl$P,1000-n,n,3000)
   emit(paste0('U',g),U)
   I=times(mm(box(t(M)),mm(tbl$J,box(M))),rat(1,3))
   F=if(g==1)I else add(F,I)
   D=mm(bindI(lapply(1:ncol(tbl$D[[1]]),function(h)divI(lapply(tbl$D,function(m)m[k,h]),lapply(tbl$P,function(p)p[k])))),box(M))
   gt=mm(box(matrix(1,1,n)),lapply(D,function(v)v[1:n,,drop=FALSE]))
   G=if(g==1)gt else add(G,gt)
   scores[[g]]=lapply(D,function(v)v[-(1:n),,drop=FALSE])
 }
 emit('gradient',unlist(divI(G,box(A))))
 emit('fisher',audit(F))
 E=profileA(F,4)$S
 emit('efficient',audit(E))
 nfull=12*K+12
 shape(F,nfull,nfull)
 C=subI(F,5:nfull,5:nfull)
 B=subI(F,5:nfull,1:4)
 W=project(C,B)
 V=shape(bindI(list(box(diag(4)),neg(Tbox(W)))),4,nfull)
 rawmom=covariance(scores)
 cov=mm(mm(V,shape(rawmom$C,nfull,nfull)),Tbox(V))
 Z=mm(shape(rawmom$Z,1,nfull),Tbox(V))
 emit("cov",unlist(cov));emit("Z",unlist(Z))
 if(!role){
  proof=cert(cov,Z)
  emit("halfQ",proof$Q/2)
  emit("tail",proof$tail)
  emit("gap",proof$gap)
 }
 if(role){
   deltaX=matrix(X[delta]-X[2*K+1:2])
   emit("switch",unlist(scaleI(mm(box(t(deltaX)),mm(E,box(deltaX))),A)))
   if(!is.null(projection)){
    w=X[ord];w[1:4]=deltaX
    lower=lo[ord];upper=hi[ord];lower[1:4]=-Inf;upper[1:4]=Inf
    emit('projection',verifyProjection(F,w,projection,lower,upper,4,A))
   }
 }
}
