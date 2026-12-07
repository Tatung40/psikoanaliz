suppressPackageStartupMessages({library(mirt);library(jsonlite);library(numDeriv);library(TAM)})
stopifnot(packageVersion("mirt")==numeric_version("1.48"),packageVersion("TAM")==numeric_version("4.3-25"))
base<-commandArgs(TRUE)[1]
one<-function(kind){
 root<-file.path(base,kind);start<-proc.time();save<-function(x,n)write_json(x,file.path(root,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
 tryCatch({
 py<-fromJSON(file.path(root,"NATIVE_RAW.json"));stopifnot(py$passed)
 x<-as.matrix(read.csv(file.path(root,"data.csv"),header=FALSE));X<-as.matrix(read.csv(file.path(root,"design.csv"),header=FALSE));N<-nrow(x);L<-ncol(x);D<-ncol(X);K<-3
 nodes<-seq(-6,6,length.out=61)
 dat<-matrix(rep(0:3,L),4,L);colnames(dat)<-paste0("C",1:L)
 sv<-mirt(dat,1,itemtype="gpcm",pars="values",verbose=FALSE);sv$est[]<-FALSE;sv$value[sv$name=="a1"]<-1;sv$value[sv$name=="MEAN_1"]<-0;sv$value[sv$name=="COV_11"]<-1
 clean<-mirt(dat,1,itemtype="gpcm",pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE);items<-lapply(1:L,function(j)extract.item(clean,j))
 pars<-lapply(items,function(it)slot(it,"par"));names<-lapply(1:L,function(j)sv$name[sv$item==colnames(dat)[j]])
 unpack<-function(v){tau<-c(v[D+1:(K-1)],-sum(v[D+1:(K-1)]));list(tau=tau,eta=as.numeric(X%*%v[1:D]),mu=v[length(v)-1],variance=exp(v[length(v)]))}
 probability<-function(v,t){q<-unpack(v);lapply(1:L,function(j){it<-items[[j]];p<-pars[[j]];fn<-names[[j]];p[fn=="a1"]<-1;ds<-c(0,-cumsum(q$tau))-0:K*q$eta[j];for(k in 0:K)p[fn==paste0("d",k)]<-ds[k+1];slot(it,"par")<-p;probtrace(it,matrix(t))})}
 ll<-function(v){q<-unpack(v);probs<-probability(v,nodes);logp<-matrix(0,N,61)
  for(j in 1:L){obs<-which(is.finite(x[,j]));logp[obs,]<-logp[obs,,drop=FALSE]+t(log(probs[[j]][,x[obs,j]+1L,drop=FALSE]))}
  logp<-sweep(logp,2,log(.2)+dnorm(nodes,q$mu,sqrt(q$variance),log=TRUE),"+");mx<-apply(logp,1,max);sum(mx+log(rowSums(exp(logp-mx))))}
 v<-py$center;identity<-abs(ll(v)-py$logLik);stopifnot(identity<=1e-8)
 cold<-c(rep(0,D),-.7,0,0,0);setTimeLimit(cpu=90,elapsed=90,transient=TRUE)
 if(isTRUE(py$archived_base_reused)){opt<-list(par=v,convergence=NULL,message="Actual archived TAM280-iteration converged base reused; no new optimizer")}else{opt<-nlminb(cold,function(v)-ll(v),lower=c(rep(-Inf,length(v)-1),log(.001)),upper=rep(Inf,length(v)),control=list(iter.max=300,eval.max=1200,rel.tol=1e-12,x.tol=1e-10))}
 setTimeLimit(cpu=Inf,elapsed=Inf,transient=TRUE)
 calibration_cpu<-unname(sum((proc.time()-start)[1:2]));rv<-opt$par;save(list(center=rv,termination=opt$convergence,message=opt$message,CPU_seconds=calibration_cpu,logLik=ll(rv)),"R_CALIBRATION_RAW.json");stopifnot((isTRUE(py$archived_base_reused)||isTRUE(opt$convergence==0)),max(abs(rv-v))<=.005,abs(ll(rv)-py$logLik)<=.05,max(abs(grad(ll,rv)))/N<=1e-5)
 scale<-pmax(abs(v),.1)
 hh<-function(d)-hessian(function(u)ll(v+scale*(u-1)),rep(1,length(v)),method.args=list(d=d,eps=d/10,r=4))/outer(scale,scale)
 H<-hh(.01);H2<-hh(.005);V<-solve(H);ev<-eigen(H,symmetric=TRUE)$values;stable<-max(abs(H-H2))/max(abs(H))
 g0<-grad(ll,v);Rscore<-max(abs(grad(ll,rv)))/N
 probs<-probability(v,py$probability_nodes);pgap<-max(vapply(1:L,function(j)max(abs(probs[[j]]-py$probability[,j,])),0.))
 physical<-function(q)c(q[1:D],q[D+1:(K-1)],-sum(q[D+1:(K-1)]),q[length(q)-1],exp(q[length(q)]))
 Jac<-matrix(0,D+K+2,length(v));Jac[1:D,1:D]<-diag(D);Jac[D+1:(K-1),D+1:(K-1)]<-diag(K-1);Jac[D+K,D+1:(K-1)]<- -1;Jac[D+K+1,length(v)-1]<-1;Jac[D+K+2,length(v)]<-exp(v[length(v)])
 jgap<-max(abs(Jac-jacobian(physical,v)));nodegap<-max(abs(nodes-py$probability_nodes));weightgap<-max(abs(.2*dnorm(nodes,unpack(v)$mu,sqrt(unpack(v)$variance))-py$quadrature_weights))

 # Actual public TAM fixed-point likelihood/probability check at the NEW calibrated point.
 AA<-array(0,c(L,4,D+K-1));BB<-array(0,c(L,4,1));CT<-rbind(diag(K-1),-rep(1,K-1));TF<-rbind(rep(0,K-1),-apply(CT,2,cumsum))
 for(j in 1:L)for(k in 0:K){AA[j,k+1,1:D]<- -k*X[j,];AA[j,k+1,D+1:(K-1)]<-TF[k+1,];BB[j,k+1,1]<-k}
 dimnames(AA)<-list(colnames(dat),as.character(0:3),paste0("coef",1:(D+K-1)));colnames(x)<-colnames(dat)
 vv<-unpack(v);fixed<-TAM::tam.mml(resp=x,A=AA,B=BB,xsi.fixed=cbind(1:(D+K-1),v[1:(D+K-1)]),
  beta.fixed=matrix(c(1,1,vv$mu),nrow=1),beta.inits=matrix(c(1,1,vv$mu),nrow=1),variance.fixed=matrix(c(1,1,vv$variance),nrow=1),
  est.variance=TRUE,userfct.variance=function(x)matrix(vv$variance,nrow=1),constraint="cases",verbose=FALSE,
  control=list(nodes=nodes,snodes=0,maxiter=1,acceleration="none",progress=FALSE))
 TAM_LL_gap<-abs(-fixed$ic$deviance/2-ll(v));TAM_prob_gap<-max(vapply(1:L,function(j)max(abs(t(fixed$rprobs[j,,])-probs[[j]])),0.))
 TAM_center_drift<-max(abs(c(fixed$xsi$xsi-v[1:(D+K-1)],as.numeric(fixed$beta)-vv$mu,as.numeric(fixed$variance)-vv$variance)))
 save(list(logLik=-fixed$ic$deviance/2,likelihood_gap=TAM_LL_gap,probability_gap=TAM_prob_gap,center_drift=TAM_center_drift,calibration_claim=FALSE,new_TAM_calibrations=0),"TAM_FIXED_RAW.json")
 gates<-list(TAM_identity=TAM_LL_gap<=1e-8,TAM_probability=TAM_prob_gap<=1e-10,TAM_center=TAM_center_drift<=1e-12,Jacobian=jgap<=1e-8,fixed_nodes=nodegap<=1e-12,fixed_density_weights=weightgap<=1e-12,calibration_converged=if(isTRUE(py$archived_base_reused))isTRUE(py$archived_TAM_converged)else isTRUE(opt$convergence==0),calibration_parameter=max(abs(rv-v))<=.005,calibration_LL=abs(ll(rv)-py$logLik)<=.05,Rscore=Rscore<=1e-5,center_score=max(abs(g0))/N<=1e-5,PD=min(ev)>0,condition=max(ev)/min(ev)<=1e8,Richardson=stable<=.001,probability=pgap<=1e-10,identity=identity<=1e-5)
 save(list(archived_base_reused=isTRUE(py$archived_base_reused),new_R_calibrations=as.integer(!isTRUE(py$archived_base_reused)),passed=all(unlist(gates)),gates=gates,center=v,R_calibration=rv,R_termination=opt$convergence,R_message=opt$message,R_logLik=ll(rv),Hessian=unname(H),covariance=unname(V),SE=sqrt(diag(V)),condition=max(ev)/min(ev),stability=stable,score_per_person=max(abs(g0))/N,R_score_per_person=Rscore,probability_gap=pgap,Jacobian_gap=jgap,fixed_node_gap=nodegap,fixed_density_weight_gap=weightgap,identity_gap=identity,calibration_CPU=calibration_cpu,CPU_seconds=unname(sum((proc.time()-start)[1:2])),new_item_calibrations=as.integer(!isTRUE(py$archived_base_reused))),"R_RAW.json")

 return(list(v=v,rv=rv,V=V,ll=ll,logLik=ll(rv),passed=all(unlist(gates))))
 },error=function(e){save(list(passed=FALSE,error=conditionMessage(e)),"R_RAW.json");NULL})
}
b<-one("base")
if(!is.null(b)&&b$passed){
 i<-one("interaction")
 if(!is.null(i)&&i$passed){
  geom<-fromJSON("validation/global_output_closure/MASTER_THIRD_TAM_INTERACTION_DESIGN.json")$raw$records$interaction
  tab<-geom$xsi_constraints$xsi.table;cons<-geom$xsi_constraints[["xsi.constraints"]];cols<-geom$columns
  P<-13;F<-matrix(0,nrow(tab),P);j<-0L
  for(k in seq_len(nrow(tab))){
   if(tab$constraint[k]==0)F[k,match(tab$parameter[k],cols)]<-1
   else{j<-j+1L;F[k,]<-cons[j,]}
  }
  perm<-c(1,2,3,12,13,4,5,6,7,8,9,10,11);J<-matrix(0,12,15)
  J[,perm]<-F[tab$facet=="item:rater",,drop=FALSE]
  fun<-function(v)as.numeric(J%*%v);gap<-max(abs(J-jacobian(fun,i$v)))
  z<-list(gamma=fun(i$v),gamma_at_independent_optimum=fun(i$rv),covariance=unname(J%*%i$V%*%t(J)),LR=2*(i$logLik-b$logLik),df=6,p_value=NULL,Jacobian_gap=gap,TAM_actual_constraint_mapping=TRUE)
  write_json(z,file.path(base,"R_INTERACTION.json"),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
 }
}
