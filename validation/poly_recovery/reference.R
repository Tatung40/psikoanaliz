# Independent cold base R ML and physical score differentiation. No Python starts.
suppressPackageStartupMessages({library(mirt);library(jsonlite)})
stopifnot(getRversion()=="4.6.1",as.character(packageVersion("mirt"))=="1.48")
root<-commandArgs(TRUE)[1]
jacobian<-function(fn,v){
  J<-function(h)sapply(seq_along(v),function(i){
    e<-rep(0,length(v));e[i]<-h*max(1,abs(v[i]))
    (fn(v+e)-fn(v-e))/(2*e[i])
  })
  (4*J(5e-5)-J(1e-4))/3
}
one<-function(d,target){
 py<-fromJSON(file.path(d,"native.json"))
 dat<-as.matrix(read.csv(file.path(d,"x.csv"),check.names=FALSE))
 case<-py$model; J<-ncol(dat); C<-4L; N<-nrow(dat)
 stopifnot(sum(is.na(dat))==py$mask,N==py$N,J==py$J)
 nodes<-matrix(py$z); w<-py$w; t<-drop(nodes)
 stopifnot(length(t)==61,abs(sum(w)-1)<1e-12)
 width<-switch(case,NRM=6L,PCM=3L,4L)
 Y<-do.call(cbind,lapply(seq_len(J),function(j) outer(dat[,j],0:3,"==")*1))
 Y[is.na(Y)]<-0
 evaluate<-function(v){
   V<-matrix(v,J,width,byrow=TRUE)
   lp<-matrix(0,length(t),4*J)
   ds<-vector("list",J)
   for(j in seq_len(J)){
     x<-V[j,]; a<-if(case=="PCM")1 else x[1]
     b<-tail(x,3); ix<-4*(j-1)+1:4
     if(case=="GRM"){
       if(min(diff(b))<=1e-6)return(list(val=-1e100,g=v*0))
       h<-outer(t,b,"-")
       z<-a*h
       L<-plogis(z); U<-plogis(-z)
       P<-cbind(U[,1],L[,1:2]*U[,2:3]*(-expm1(z[,2:3]-z[,1:2])),L[,3])
       lp[,ix]<-log(P)
       ds[[j]]<-list(P=P,s=L*U,h=h)
     }else{
       Z<-if(case=="NRM")outer(t,c(0,x[1:3]))+rep(c(0,b),each=length(t)) else
            a*(outer(t,0:3)-rep(c(0,cumsum(b)),each=length(t)))
       Z<-Z-apply(Z,1,max)
       lp[,ix]<-Z-log(rowSums(exp(Z)))
     }
   }
   l<-sweep(tcrossprod(Y,lp),2,log(w),"+")
   mx<-apply(l,1,max)
   den<-mx+log(rowSums(exp(l-mx)))
   W<-crossprod(exp(l-den),Y)
   G<-V*0
   for(j in seq_len(J)){
     ix<-4*(j-1)+1:4
     if(case=="GRM"){
       z<-ds[[j]]
       D<-W[,ix]/z$P
       D<-(D[,2:4]-D[,1:3])*z$s
       G[j,]<-c(sum(z$h*D),-V[j,1]*colSums(D))
     }else{
       dif<-W[,ix]-exp(lp[,ix])*rowSums(W[,ix])
       if(case=="NRM")G[j,]<-c(colSums(dif[,2:4]*t),colSums(dif[,2:4]))
       else{
         S<-cbind(rowSums(dif[,2:4]),rowSums(dif[,3:4]),dif[,4])
         G[j,]<-if(case=="PCM")-colSums(S) else
            c(sum(S*outer(t,V[j,2:4],"-")),-V[j,1]*colSums(S))
       }
     }
   }
   list(val=sum(den),g=as.vector(t(G)),P=exp(lp))
 }
 save<-function(x,n)write_json(x,file.path(target,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
 out<-list(passed=FALSE,R=R.version.string,mirt="1.48")
 persist<-function()save(out,"reference.json")
 cold<-rep(switch(case,NRM=c(.5,1,1.5,0,0,0),PCM=-1:1,c(1,-1:1)),J)
 lo<-rep(switch(case,NRM=c(rep(-5,3),rep(-6,3)),PCM=rep(-6,3),c(.1,-6,-6,-6)),J)
 hi<-rep(switch(case,NRM=c(rep(5,3),rep(6,3)),PCM=rep(6,3),c(5,6,6,6)),J)
 cached<-local({last<-NULL;rec<-NULL;function(v){
   if(!identical(last,v)){last<<-v;rec<<-evaluate(v)}
   rec
 }})
 old<-fromJSON(file.path(d,"reference.json"))
 rv<-as.double(old$point)
 opt<-old$optimizer
 if(case=="GRM"){
   stopifnot(all(rv==cold),old$KKT>1e-5,as.character(packageVersion("nloptr"))=="2.2.1")
   A<-kronecker(diag(J),rbind(c(0,1,-1,0),c(0,0,1,-1)))
   sol<-nloptr::nloptr(rv,eval_f=function(v){
      z<-cached(v)
      list(objective=-z$val/N,gradient=-z$g/N)
   },lb=lo,ub=hi,eval_g_ineq=function(v)list(constraints=drop(A%*%v)+1e-6,jacobian=A),
   opts=list(algorithm="NLOPT_LD_SLSQP",maxeval=5000,xtol_rel=1e-12))
   rv<-sol$solution
   opt<-list(par=rv,value=-evaluate(rv)$val,status=sol$status,message=sol$message,
             convergence=if(sol$status %in% 1:4)0L else 1L,iterations=sol$iterations)
 }else{
   stopifnot(case %in% c("GPCM","NRM"),opt$convergence==0L,old$KKT<=1e-5)
   stopifnot(abs(evaluate(rv)$val+opt$value)<=1e-6)
 }
 out$optimizer<-opt
 out$point<-rv
 out$KKT<-max(abs(evaluate(rv)$g))/N
 out$gap<-max(abs(rv-py$center))
 out$objective<-abs(-opt$value-py$LL)
 persist()
 info<-function(v){
   getH<-function(step){
     h<-step*pmax(1,abs(v))
     -sapply(seq_along(v),function(i){
       e<-rep(0,length(v));e[i]<-h[i]
       (evaluate(v+e)$g-evaluate(v-e)$g)/(2*h[i])
     })
   }
   B<-getH(5e-5); A<-getH(1e-4)
   I<-(4*B-A)/3
   S<-(I+t(I))/2
   E<-eigen(S,symmetric=TRUE,only.values=TRUE)$values
   stopifnot(min(E)>0,max(E)/min(E)<=1e8)
   stability<-max(abs(A-B)/sqrt(outer(diag(S),diag(S))))
   stopifnot(stability<=.001)
   V<-solve(S)
   se<-sqrt(diag(V))
   list(cov=unname(V),condition=max(E)/min(E),stability=stability,
        SE=max(abs(se-py$SE)),ratio=max(abs(se-py$SE)/(1e-5+.001*se)),
        scaled=max(abs(V-py$covariance)/outer(se,se)))
 }
 out$common<-old$common
 persist()
 if(case=="GRM"){
   for(field in c("prob","center","jacobian","LL"))out[[field]]<-old[[field]]
 }else{
 # Pinned fixed-point mirt. Same physical-to-mirt chart as the existing
 # univariate reference. No R item estimation claimed for this evaluation.
 v<-py$center
 unpack<-function(v){
  if(case=="NRM"){z<-matrix(v,J,2*(C-1),byrow=TRUE);a<-cbind(0,z[,seq_len(C-1),drop=FALSE]);b<-cbind(0,z[,C-1+seq_len(C-1),drop=FALSE]);c<-NULL}
  else if(case=="PCM"){a<-rep(1,J);b<-matrix(v,J,C-1,byrow=TRUE);c<-NULL}
  else{z<-matrix(v,J,C,byrow=TRUE);a<-z[,1];b<-z[,-1,drop=FALSE];c<-NULL}
  list(a=a,b=b,c=c)
 }
 type<-switch(case,GRM="graded",PCM="gpcm",GPCM="gpcm",NRM="nominal")
 sv<-mirt(dat,1,itemtype=type,pars="values",verbose=FALSE);point<-unpack(v)
 for(j in seq_len(J)){
  it<-colnames(dat)[j];ix<-sv$item==it
  sv$value[ix&sv$name=="a1"]<-if(case=="NRM")1 else point$a[j]
  if(case=="NRM"){
   for(k in 0:(C-1)){sv$value[ix&sv$name==paste0("ak",k)]<-point$a[j,k+1];sv$value[ix&sv$name==paste0("d",k)]<-point$b[j,k+1]}
  }else{
   ds<-if(case=="GRM")-point$a[j]*point$b[j,]else c(0,-point$a[j]*cumsum(point$b[j,]))
   keys<-if(case=="GRM")paste0("d",1:(C-1))else paste0("d",0:(C-1))
   for(k in seq_along(keys))sv$value[ix&sv$name==keys[k]]<-ds[k]
  }
 }
 sv$value[sv$name=="MEAN_1"]<-0;sv$value[sv$name=="COV_11"]<-1;sv$est[]<-FALSE;sv$prior.type<-"none";sv$prior_1<-sv$prior_2<-NA_real_
 clean<-mirt(dat,1,itemtype=type,pars=sv,TOL=NaN,SE=FALSE,quadpts=61,verbose=FALSE,technical=list(customTheta=nodes,customPriorFun=function(Theta,Etable)w))
 stopifnot(max(abs(mod2values(clean)$value-sv$value))<=1e-12)
 items<-lapply(seq_len(J),function(j)extract.item(clean,j));original<-lapply(items,function(it)slot(it,"par"));fields<-lapply(seq_len(J),function(j)sv$name[sv$item==colnames(dat)[j]])
 map<-function(v){
  z<-unpack(v)
  lapply(seq_len(J),function(j){
   p<-original[[j]];fn<-fields[[j]];p[fn=="a1"]<-if(case=="NRM")1 else z$a[j]
   if(case=="NRM"){
    for(k in 0:(C-1)){p[fn==paste0("ak",k)]<-z$a[j,k+1];p[fn==paste0("d",k)]<-z$b[j,k+1]}
   }else{
    ds<-if(case=="GRM")-z$a[j]*z$b[j,]else c(0,-z$a[j]*cumsum(z$b[j,]));keys<-if(case=="GRM")paste0("d",1:(C-1))else paste0("d",0:(C-1))
    for(k in seq_along(keys))p[fn==keys[k]]<-ds[k]
   };p
  })
 }
 center_gap<-max(abs(unlist(map(v))-unlist(original)));stopifnot(center_gap<=1e-12)
 # Full rectangular physical-to-native item coordinate Jacobian, including ties and logit guessing.
 A<-matrix(0,length(unlist(original)),length(v));offset<-0L
 for(j in seq_len(J)){
  fn<-fields[[j]];ix<-offset+seq_along(fn);offset<-offset+length(fn)
  put<-function(field,col,value){row<-ix[fn==field];if(length(row)&&length(col))A[row,col]<<-value}
  if(case=="NRM"){
   base<-(j-1)*2*(C-1)
   for(k in seq_len(C-1)){put(paste0("ak",k),base+k,1);put(paste0("d",k),base+C-1+k,1)}
  }else{
   B<-if(case=="PCM")C-1 else C;base<-(j-1)*B;ai<-if(case=="PCM")integer()else base+1L;bi<-base+seq_len(C-1)+as.integer(case!="PCM")
   put("a1",ai,1)
   for(k in seq_len(C-1)){
    put(paste0("d",k),ai,if(case=="GRM")-point$b[j,k]else -sum(point$b[j,seq_len(k)]))
    if(case=="GRM")put(paste0("d",k),bi[k],-point$a[j])else for(l in seq_len(k))put(paste0("d",k),bi[l],-point$a[j])
   }
  }
 }
 jacobian_gap<-max(abs(A-jacobian(function(z)unlist(map(z)),v)));stopifnot(jacobian_gap<=1e-8)
 save(list(analytic=unname(A),max_gap=jacobian_gap),"R_JACOBIAN.json")
 traceAt<-function(x)do.call(cbind,lapply(items,function(it)probtrace(it,matrix(x))))
 P<-traceAt(t)
 out$prob<-max(abs(P-evaluate(v)$P),abs(P-do.call(cbind,lapply(seq_len(J),function(i)py$probability[i,,]))))
 out$center<-center_gap
 out$jacobian<-jacobian_gap
 marginal<-function(P,w){
   L<-sweep(tcrossprod(Y,log(P)),2,log(w),"+")
   mx<-apply(L,1,max)
   mx+log(rowSums(exp(L-mx)))
 }
 out$LL<-abs(sum(marginal(P,w))-py$LL)
 if(file.exists(file.path(d,"person.json"))){
   ref<-fromJSON(file.path(d,"person.json"))
   # R traces at GH241. Products for observed categories only.
   T<-traceAt(ref$z)
   B<-matrix(1,N,length(ref$z))
   for(j in 1:J){
     keep<-which(!is.na(dat[,j]))
     B[keep,]<-B[keep,]*t(T[,4*(j-1)+1+dat[keep,j],drop=FALSE])
   }
   B<-sweep(B,2,ref$w,"*"); B<-B/rowSums(B)
   mu<-drop(B%*%ref$z); sd<-sqrt(drop(B%*%(ref$z^2))-mu^2)
   out$EAP<-max(abs(ref$theta-mu));out$SD<-max(abs(ref$sd-sd))
   out$person<-out$EAP<=.001 && all(abs(ref$sd-sd)<=1e-5+.001*sd)
 }
 }
 persist()
 stopifnot(opt$convergence==0L,out$KKT<=1e-5,min(rv-lo,hi-rv)>1e-4)
 if(case=="GRM")stopifnot(min(apply(matrix(rv,J,4,byrow=TRUE)[,-1],1,diff))>1e-4)
 out$independent<-info(rv)
 out$passed<-out$prob<=1e-10 && out$LL<=1e-6 && out$gap<=.001 && out$objective<=.001 &&
    out$independent$ratio<=1 && out$independent$scaled<=.001 &&
    out$common$ratio<=1 && out$common$scaled<=.001
 persist()
}
indices<-if(commandArgs(TRUE)[2]=="Rordered")c(0,1,2,9) else c(0,1,2,4,5,6,9,10)
for(i in indices){
 d<-file.path(root,i)
 if(!isTRUE(fromJSON(file.path(d,"native.json"))$passed))next
 target<-file.path(d,"correction")
 if(commandArgs(TRUE)[2]=="Rordered"){
   stopifnot(!file.exists(file.path(target,"reference.json")),
             readLines(file.path(target,"errorR"))=="REAL() can only be applied to a 'numeric', not a 'integer'",
             is.integer(fromJSON(file.path(d,"reference.json"))$point))
   target<-file.path(d,"ordered")
 }
 stopifnot(dir.create(target))
 tryCatch(one(d,target),error=function(e)writeLines(conditionMessage(e),file.path(target,"errorR")))
}
