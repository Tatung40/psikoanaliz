
suppressPackageStartupMessages({library(mirt);library(numDeriv);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
root<-"validation-output/master/mfrm_fixed";t0<-proc.time();save<-function(x,name)write_json(x,file.path(root,name),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
tryCatch({
 cfg<-fromJSON(file.path(root,"POINT.json"));ct<-read.csv(file.path(root,"contexts.csv"),stringsAsFactors=FALSE);dat<-as.matrix(read.csv(file.path(root,"wide.csv")));gh<-read.csv(file.path(root,"GH61.csv"));v<-cfg$point;J<-24
 unpack<-function(v){
  out<-list();i<-0
  for(n in names(cfg$levels)){lvs<-cfg$levels[[n]];vals<-v[i+seq_len(length(lvs)-1)];i<-i+length(lvs)-1;out[[n]]<-setNames(c(vals,-sum(vals)),lvs)}
  out$tau<-c(v[i+1:2],-sum(v[i+1:2]));out$mu<-v[i+3];out$variance<-exp(v[i+4]);out
 }
 p<-unpack(v);sv<-mirt(dat,1,itemtype="gpcm",pars="values",verbose=FALSE)
 for(j in seq_len(J)){
  ix<-sv$item==colnames(dat)[j];sv$value[ix&sv$name=="a1"]<-1
  eta<-p$item[[ct$item[j]]]+p$rater[[ct$rater[j]]]+p$facet1[[ct$facet1[j]]]
  ds<-c(0,-cumsum(eta+p$tau))
  for(k in 0:3)sv$value[ix&sv$name==paste0("d",k)]<-ds[k+1]
 }
 sv$est[]<-FALSE;sv$value[sv$name=="MEAN_1"]<-p$mu;sv$value[sv$name=="COV_11"]<-p$variance
 clean<-mirt(dat,1,itemtype="gpcm",pars=sv,TOL=NaN,SE=FALSE,quadpts=61,verbose=FALSE)
 stopifnot(max(abs(mod2values(clean)$value-sv$value))<=1e-12)
 items<-lapply(seq_len(J),function(j)extract.item(clean,j));original<-lapply(items,function(it)slot(it,"par"));fields<-lapply(seq_len(J),function(j)sv$name[sv$item==colnames(dat)[j]])
 map<-function(v){
  p<-unpack(v);lapply(seq_len(J),function(j){
   it<-original[[j]];eta<-p$item[[ct$item[j]]]+p$rater[[ct$rater[j]]]+p$facet1[[ct$facet1[j]]]
   ds<-c(0,-cumsum(eta+p$tau));for(k in 0:3)it[fields[[j]]==paste0("d",k)]<-ds[k+1];it
  })
 }
 mapped<-function(v)c(unlist(map(v)),v[9],exp(v[10]))
 A<-matrix(0,length(mapped(v)),10)
 for(i in 1:8){e<-rep(0,10);e[i]<-1;A[,i]<-mapped(e)-mapped(rep(0,10))}
 A[nrow(A)-1,9]<-1;A[nrow(A),10]<-exp(v[10])
 jgap<-max(abs(A-jacobian(mapped,v)));stopifnot(jgap<=1e-8)
 patterns<-unique(dat);look<-match(apply(dat,1,paste,collapse=":"),apply(patterns,1,paste,collapse=":"));freq<-tabulate(look,nbins=nrow(patterns))
 cache<-new.env(hash=TRUE,parent=emptyenv())
 trace<-function(j,par,nodes){
  key<-paste(j,paste(as.integer(serialize(list(par,nodes),NULL,xdr=FALSE)),collapse="."),sep=":")
  if(exists(key,cache,inherits=FALSE))return(get(key,cache))
  it<-items[[j]];slot(it,"par")<-par;q<-probtrace(it,matrix(nodes,ncol=1));stopifnot(all(q>0),all(is.finite(q)));z<-log(q);assign(key,z,cache);z
 }
 fun<-function(v){
  p<-unpack(v);nodes<-p$mu+sqrt(p$variance)*gh$theta;pars<-map(v);logs<-matrix(0,nrow(patterns),61)
  for(j in seq_len(J)){q<-trace(j,pars[[j]],nodes);logs<-logs+t(q[,patterns[,j]+1L,drop=FALSE])}
  z<-sweep(logs,2,log(gh$weight),"+");mx<-apply(z,1,max);sum(freq*(mx+log(rowSums(exp(z-mx)))))
 }
 score<-max(abs(grad(fun,v)))/250;identity<-abs(fun(v)-cfg$old_GH_logLik);stopifnot(score<=1e-5,identity<=1e-5)
 scale<-pmax(abs(v),.1);scaled<-function(u)fun(v+scale*(u-1));u<-rep(1,10)
 H<-hessian(scaled,u,method.args=list(d=.01,eps=.001,r=4))/outer(scale,scale);H2<-hessian(scaled,u,method.args=list(d=.005,eps=.0005,r=4))/outer(scale,scale)
 I<- -H;V<-solve(I);e<-eigen(I,symmetric=TRUE)$values;s<-sqrt(abs(diag(I)));stable<-max(abs(H-H2)/outer(s,s));stopifnot(min(e)>0,max(e)/min(e)<=1e8,stable<=.001)
 Schur<-I[1:8,1:8]-I[1:8,9:10]%*%solve(I[9:10,9:10],I[9:10,1:8]);sg<-max(abs(V[1:8,1:8]-solve(Schur)));stopifnot(sg<=1e-10)
 probs<-lapply(seq_len(J),function(j)unname(exp(trace(j,map(v)[[j]],p$mu+sqrt(p$variance)*gh$theta))))
 save(list(passed=TRUE,covariance=unname(V),SE=sqrt(diag(V)),score=score,likelihood=fun(v),old_likelihood_gap=identity,Jacobian_gap=jgap,condition=max(e)/min(e),stability=stable,Schur_gap=sg,conditional_block_difference=max(abs(V[1:8,1:8]-solve(I[1:8,1:8]))),probability=probs,center_drift=max(abs(unlist(lapply(items,function(it)slot(it,"par")))-unlist(original)))),"R_INFORMATION.json")
 # Actual fixed-coefficient probabilities for mathematical complete-design score totals.
 fixed<-map(v)
 post<-function(n){
  nodes<-seq(cfg$mean-10*sqrt(cfg$variance),cfg$mean+10*sqrt(cfg$variance),length.out=n);ww<-dnorm(nodes,cfg$mean,sqrt(cfg$variance));ww[c(1,n)]<-ww[c(1,n)]/2
  common<-Reduce("+",lapply(seq_len(J),function(j)trace(j,fixed[[j]],nodes)[,1]));z<-outer(0:72,nodes)+rep(common+log(ww),each=73);mx<-apply(z,1,max);z<-exp(z-mx);z<-z/rowSums(z);mu<-as.numeric(z%*%nodes);sd<-sqrt(as.numeric(z%*%(nodes^2))-mu^2);list(mean=mu,SD=sd)
 }
 a<-post(2001);b<-post(4001);qgap<-max(abs(unlist(a)-unlist(b)));stopifnot(qgap<=1e-6)
 moments<-function(theta,total){
  mm<-ii<-kk3<-kk4<-0
  for(j in seq_len(J)){pp<-as.numeric(exp(trace(j,fixed[[j]],theta)));xx<-0:3;mu<-sum(pp*xx);delta<-xx-mu;mm<-mm+mu;vv<-sum(pp*delta^2);ii<-ii+vv;kk3<-kk3+sum(pp*delta^3);kk4<-kk4+sum(pp*delta^4)-3*vv^2}
  list(g=total-mm+kk3/(2*ii),I=ii,H=ii-(kk4*ii-kk3^2)/(2*ii^2))
 }
 roots<-lapply(0:72,function(total){z<-uniroot(function(theta)moments(theta,total)$g,c(-12,12),tol=1e-10,maxiter=1000);p<-moments(z$root,total);stopifnot(abs(p$g)<=1e-5,p$I>0,p$H>0);list(theta=z$root,SE=1/sqrt(p$I),KKT=abs(p$g))})
 save(list(passed=TRUE,total=0:72,EAP=b$mean,SD=b$SD,quadrature=qgap,WLE=vapply(roots,function(x)x$theta,0.),WLE_SE=vapply(roots,function(x)x$SE,0.),WLE_KKT=max(vapply(roots,function(x)x$KKT,0.)),numerical_only=TRUE),"R_TOTALS.json")
},error=function(e)save(list(passed=FALSE,error=conditionMessage(e)),"R_FAILURE.json"))
save(list(CPU_seconds=unname(sum((proc.time()-t0)[1:2])),elapsed_seconds=unname((proc.time()-t0)[3]),new_itemfits=0,MC=0),"R_TIMING.json")
