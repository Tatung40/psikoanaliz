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


 saved<-fromJSON(file.path(root,"R_CALIBRATION_RAW.json"));initial<-saved$center;stopifnot(saved$termination==1)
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

 rv<-initial;history<-list();ok<-FALSE;reason<-"bounded iterations";local_start<-proc.time()
 for(iteration in 0:5){
  z<-joint(rv,TRUE);g<-z$score;H<-z$information;ev<-eigen(H,symmetric=TRUE)$values
  history[[length(history)+1]]<-list(iteration=iteration,logLik=z$logLik,score_per_person=max(abs(g))/N)
  if(max(abs(g))/N<=1e-5&&min(ev)>0){ok<-TRUE;reason<-"Original physical score and positive full information";break}
  if(iteration==5||sum((proc.time()-local_start)[1:2])>=10){reason<-"Prospective iteration/CPU limit";break}
  if(min(ev)<=0){reason<-"Nonpositive full information";break}
  direction<-solve(H,g);descent<-sum(direction*g);if(!is.finite(descent)||descent<=0){reason<-"Non-ascent";break}
  accepted<-FALSE
  for(k in 0:15){
   candidate<-rv+2^(-k)*direction
   if(any(candidate<=py$lower+1e-4)||any(candidate>=py$upper-1e-4))next
   value<-joint(candidate)$logLik
   if(is.finite(value)&&value>=z$logLik+1e-4*2^(-k)*descent){rv<-candidate;accepted<-TRUE;break}
  };if(!accepted){reason<-"Likelihood-preserving line search refused";break}
 }
 final<-joint(rv,TRUE);old<-fromJSON(file.path(root,"R_ANALYTIC_RAW.json"));old_info_gates<-old$gates[setdiff(names(old$gates),c("cold_R_calibration","Rscore"))]
 gates<-list(refinement_converged=ok,nondecreasing_LL=final$logLik>=saved$logLik,parameters=max(abs(rv-py$center))<=.005,likelihood=abs(final$logLik-py$logLik)<=.05,score_per_person=max(abs(final$score))/N<=1e-5,positive_full_information=min(eigen(final$information,symmetric=TRUE)$values)>0,condition=max(eigen(final$information,symmetric=TRUE)$values)/min(eigen(final$information,symmetric=TRUE)$values)<=1e8,prior_fixed_information=all(unlist(old_info_gates)))
 save(list(passed=all(unlist(gates)),gates=gates,initial_R_nlminb_termination=saved$termination,initial_R_logLik=saved$logLik,initial_R_score_per_person=history[[1]]$score_per_person,center=rv,logLik=final$logLik,score_per_person=max(abs(final$score))/N,reason=reason,history=history,CPU_seconds=unname(sum((proc.time()-start)[1:2])),new_item_calibrations=0,local_refinements=1,no_repeated_nlminb=TRUE),"R_BOUNDED_NEWTON_RAW.json")
},error=function(e)save(list(error=conditionMessage(e),CPU_seconds=unname(sum((proc.time()-start)[1:2]))),"R_BOUNDED_NEWTON_FAILURE.json"))
