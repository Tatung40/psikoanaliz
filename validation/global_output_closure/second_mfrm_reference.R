suppressPackageStartupMessages({library(mirt);library(jsonlite);library(numDeriv)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
root<-"validation-output/master/second_mfrm_pilot";start<-proc.time();save<-function(x,n)write_json(x,file.path(root,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
tryCatch({
 py<-fromJSON(file.path(root,"PYTHON_RAW.json"));stopifnot(py$passed)
 x<-as.matrix(read.csv(file.path(root,"data.csv"),header=FALSE));X<-as.matrix(read.csv(file.path(root,"design.csv"),header=FALSE));N<-nrow(x);L<-ncol(x);D<-ncol(X);K<-3
 # GH61 uses the symmetric Jacobi spectral construction independently of SciPy.
 A<-matrix(0,61,61);for(i in 1:60){A[i,i+1]<-sqrt(i);A[i+1,i]<-sqrt(i)};eg<-eigen(A,symmetric=TRUE);ix<-order(eg$values);nodes<-eg$values[ix];h0<-rep(1,61);h1<-nodes;for(n in 1:59){h2<-nodes*h1-n*h0;h0<-h1;h1<-h2};weights<-exp(lgamma(62)-2*log(61)-2*log(abs(h1)));weights<-weights/sum(weights)
 dat<-matrix(rep(0:3,L),4,L);colnames(dat)<-paste0("C",1:L)
 sv<-mirt(dat,1,itemtype="gpcm",pars="values",verbose=FALSE);sv$est[]<-FALSE;sv$value[sv$name=="a1"]<-1;sv$value[sv$name=="MEAN_1"]<-0;sv$value[sv$name=="COV_11"]<-1
 clean<-mirt(dat,1,itemtype="gpcm",pars=sv,TOL=NaN,SE=FALSE,verbose=FALSE);items<-lapply(1:L,function(j)extract.item(clean,j))
 pars<-lapply(items,function(it)slot(it,"par"));names<-lapply(1:L,function(j)sv$name[sv$item==colnames(dat)[j]])
 unpack<-function(v){tau<-c(v[D+1:(K-1)],-sum(v[D+1:(K-1)]));list(tau=tau,eta=as.numeric(X%*%v[1:D]),mu=v[length(v)-1],variance=exp(v[length(v)]))}
 probability<-function(v,t){q<-unpack(v);lapply(1:L,function(j){it<-items[[j]];p<-pars[[j]];fn<-names[[j]];p[fn=="a1"]<-1;ds<-c(0,-cumsum(q$tau))-0:K*q$eta[j];for(k in 0:K)p[fn==paste0("d",k)]<-ds[k+1];slot(it,"par")<-p;probtrace(it,matrix(t))})}
 ll<-function(v){q<-unpack(v);probs<-probability(v,q$mu+sqrt(q$variance)*nodes);logp<-matrix(0,N,61)
  for(j in 1:L){obs<-which(is.finite(x[,j]));logp[obs,]<-logp[obs,,drop=FALSE]+t(log(probs[[j]][,x[obs,j]+1L,drop=FALSE]))}
  logp<-sweep(logp,2,log(weights),"+");mx<-apply(logp,1,max);sum(mx+log(rowSums(exp(logp-mx))))}
 v<-py$center;identity<-abs(ll(v)-py$logLik);stopifnot(identity<=1e-5)
 cold<-c(rep(0,D),-.7,0,0,0);setTimeLimit(cpu=60,elapsed=60,transient=TRUE)
 opt<-nlminb(cold,function(v)-ll(v),lower=py$lower,upper=py$upper,control=list(iter.max=300,eval.max=1200,rel.tol=1e-12,x.tol=1e-10))
 setTimeLimit(cpu=Inf,elapsed=Inf,transient=TRUE)
 calibration_cpu<-unname(sum((proc.time()-start)[1:2]));rv<-opt$par;save(list(center=rv,termination=opt$convergence,message=opt$message,CPU_seconds=calibration_cpu,logLik=ll(rv)),"R_CALIBRATION_RAW.json");scale<-pmax(abs(v),.1)
 hh<-function(d)-hessian(function(u)ll(v+scale*(u-1)),rep(1,length(v)),method.args=list(d=d,eps=d/10,r=4))/outer(scale,scale)
 H<-hh(.01);H2<-hh(.005);V<-solve(H);ev<-eigen(H,symmetric=TRUE)$values;stable<-max(abs(H-H2))/max(abs(H))
 g0<-grad(ll,v);Rscore<-max(abs(grad(ll,rv)))/N
 probs<-probability(v,py$probability_nodes);pgap<-max(vapply(1:L,function(j)max(abs(probs[[j]]-py$probability[,j,])),0.))
 physical<-function(q)c(q[1:D],q[D+1:(K-1)],-sum(q[D+1:(K-1)]),q[length(q)-1],exp(q[length(q)]))
 Jac<-matrix(0,D+K+2,length(v));Jac[1:D,1:D]<-diag(D);Jac[D+1:(K-1),D+1:(K-1)]<-diag(K-1);Jac[D+K,D+1:(K-1)]<- -1;Jac[D+K+1,length(v)-1]<-1;Jac[D+K+2,length(v)]<-exp(v[length(v)])
 jgap<-max(abs(Jac-jacobian(physical,v)));nodegap<-max(abs(nodes-py$GH_nodes));weightgap<-max(abs(weights-py$GH_weights))
 gates<-list(Jacobian=jgap<=1e-8,GH_nodes=nodegap<=1e-12,GH_weights=weightgap<=1e-12,calibration_converged=opt$convergence==0,calibration_parameter=max(abs(rv-v))<=.005,calibration_LL=abs(ll(rv)-py$logLik)<=.05,Rscore=Rscore<=1e-5,center_score=max(abs(g0))/N<=1e-5,PD=min(ev)>0,condition=max(ev)/min(ev)<=1e8,Richardson=stable<=.001,probability=pgap<=1e-10,identity=identity<=1e-5)
 save(list(passed=all(unlist(gates)),gates=gates,center=v,R_calibration=rv,R_termination=opt$convergence,R_message=opt$message,R_logLik=ll(rv),Hessian=unname(H),covariance=unname(V),SE=sqrt(diag(V)),condition=max(ev)/min(ev),stability=stable,score_per_person=max(abs(grad))/N,R_score_per_person=Rscore,probability_gap=pgap,Jacobian_gap=jgap,GH_node_gap=nodegap,GH_weight_gap=weightgap,identity_gap=identity,calibration_CPU=calibration_cpu,CPU_seconds=unname(sum((proc.time()-start)[1:2])),new_item_calibrations=1),"R_RAW.json")
},error=function(e)save(list(error=conditionMessage(e),CPU_seconds=unname(sum((proc.time()-start)[1:2]))),"R_FAILURE.json"))
