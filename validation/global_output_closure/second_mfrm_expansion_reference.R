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
 saved<-list(center=opt$par,termination=opt$convergence,message=opt$message,CPU_seconds=unname(sum((proc.time()-start)[1:2])),logLik=ll(opt$par));save(saved,"R_CALIBRATION_RAW.json")
 rv<-saved$center
 joint<-function(value,needH=FALSE){
  par<-unpack(value);pr<-probability(value,par$mu+sqrt(par$variance)*nodes);nc<-length(value)
  obs<-is.finite(x);y<-x;y[!obs]<-0
  logits<-matrix(0,N,61);G<-array(0,c(N,61,nc));sc<-0:K;stepC<- -rbind(rep(0,K-1),apply(rbind(diag(K-1),rep(-1,K-1)),2,cumsum))
  for(j in 1:L){
   logits<-logits+t(log(pr[[j]][,y[,j]+1,drop=FALSE]))*obs[,j]
   mean<-as.numeric(pr[[j]]%*%sc);resid<-(y[,j]-matrix(mean,N,61,byrow=TRUE))*obs[,j]
   for(k in 1:D)G[,,k]<-G[,,k]-resid*X[j,k]
   for(k in 1:(K-1)){expected<-as.numeric(pr[[j]]%*%stepC[,k]);G[,,D+k]<-G[,,D+k]+(stepC[y[,j]+1,k]-matrix(expected,N,61,byrow=TRUE))*obs[,j]}
   G[,,nc-1]<-G[,,nc-1]+resid;G[,,nc]<-G[,,nc]+sweep(resid,2,.5*sqrt(par$variance)*nodes,"*")
  }
  logits<-sweep(logits,2,log(weights),"+");mx<-apply(logits,1,max);den<-rowSums(exp(logits-mx));posterior<-exp(logits-mx)/den
  meanG<-matrix(0,N,nc);for(k in 1:nc)meanG[,k]<-rowSums(G[,,k]*posterior)
  out<-list(logLik=sum(mx+log(den)),score=colSums(meanG))
  if(!needH)return(out)
  # Conditional Hessian + posterior score covariance (full Louis identity).
  H<-matrix(0,nc,nc)
  for(q in 1:61)for(j in 1:L){
   F<-matrix(0,K+1,nc);F[,1:D]<- -outer(sc,X[j,]);F[,D+1:(K-1)]<-stepC;F[,nc-1]<-sc;F[,nc]<-.5*sqrt(par$variance)*nodes[q]*sc
   ef<-colSums(F*pr[[j]][q,]);C<-crossprod(F,F*pr[[j]][q,])-outer(ef,ef)
   pw<-posterior[,q]*obs[,j];H<-H-sum(pw)*C
   H[nc,nc]<-H[nc,nc]+.25*sqrt(par$variance)*nodes[q]*sum(pw*(y[,j]-sum(pr[[j]][q,]*sc)))
  }
  flat<-matrix(0,N*61,nc);for(k in 1:nc)flat[,k]<-as.vector(G[,,k]*sqrt(posterior))
  H<-H+crossprod(flat)-crossprod(meanG);out$information<- -H;out
 }
 result<-joint(v,TRUE);H<-result$information;V<-solve(H);ev<-eigen(H,symmetric=TRUE)$values
 scale<-pmax(abs(v),.1)
 deriv<-function(d)jacobian(function(u)joint(v+scale*(u-1))$score,rep(1,length(v)),method.args=list(d=d,eps=d/10,r=4))/matrix(scale,length(v),length(v),byrow=TRUE)
 J1<- -deriv(.01);J2<- -deriv(.005);stable<-max(abs(J1-J2))/max(abs(H));analytic_gap<-max(abs(J2-H))/max(abs(H))
 Rscore<-max(abs(joint(rv)$score))/N;probs<-probability(v,py$probability_nodes);pgap<-max(vapply(1:L,function(j)max(abs(probs[[j]]-py$probability[,j,])),0.))
 physical<-function(q)c(q[1:D],q[D+1:(K-1)],-sum(q[D+1:(K-1)]),q[length(q)-1],exp(q[length(q)]))
 Jac<-matrix(0,D+K+2,length(v));Jac[1:D,1:D]<-diag(D);Jac[D+1:(K-1),D+1:(K-1)]<-diag(K-1);Jac[D+K,D+1:(K-1)]<- -1;Jac[D+K+1,length(v)-1]<-1;Jac[D+K+2,length(v)]<-exp(v[length(v)])
 jgap<-max(abs(Jac-jacobian(physical,v)));nodegap<-max(abs(nodes-py$GH_nodes));weightgap<-max(abs(weights-py$GH_weights))
 gates<-list(cold_R_calibration=saved$termination==0,calibration_parameter=max(abs(rv-v))<=.005,calibration_LL=abs(saved$logLik-py$logLik)<=.05,center_drift=max(abs(v-py$center))<=1e-12,Jacobian=jgap<=1e-8,GH_nodes=nodegap<=1e-12,GH_weights=weightgap<=1e-12,Rscore=Rscore<=1e-5,center_score=max(abs(result$score))/N<=1e-5,PD=min(ev)>0,condition=max(ev)/min(ev)<=1e8,Richardson=stable<=.001,analytic_information_check=analytic_gap<=1e-6,probability=pgap<=1e-10,identity=identity<=1e-5)
 save(list(passed=all(unlist(gates)),gates=gates,center=v,R_calibration=rv,R_termination=saved$termination,R_logLik=saved$logLik,Hessian=unname(H),covariance=unname(V),SE=sqrt(diag(V)),condition=max(ev)/min(ev),stability=stable,analytic_information_gap=analytic_gap,score_per_person=max(abs(result$score))/N,R_score_per_person=Rscore,probability_gap=pgap,Jacobian_gap=jgap,GH_node_gap=nodegap,GH_weight_gap=weightgap,identity_gap=identity,previous_R_CPU=0,previous_Native_CPU=py$generation_and_native_CPU,CPU_seconds=unname(sum((proc.time()-start)[1:2])),new_item_calibrations=1,method="Full analytic observed information from actual R mirt probability moments; independent numDeriv score-Jacobian stability; prospective cold R calibration completed once"),"R_ANALYTIC_RAW.json")
},error=function(e)save(list(error=conditionMessage(e),CPU_seconds=unname(sum((proc.time()-start)[1:2]))),"R_ANALYTIC_FAILURE.json"))
