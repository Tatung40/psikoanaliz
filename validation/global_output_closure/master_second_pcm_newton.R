
suppressPackageStartupMessages({library(plink);library(numDeriv);library(jsonlite)})
stopifnot(gsub("-",".",as.character(packageVersion("plink")))=="1.5.1")
root<-"validation-output/master/second_pcm_newton";save<-function(x,n)write_json(x,file.path(root,n),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
t0<-proc.time()
tryCatch({
 proof<-fromJSON("validation/global_output_closure/MASTER_PCM_LINK_EVIDENCE.json");native<-fromJSON(file.path(root,"PYTHON_RAW.json"));old<-fromJSON(file.path(root,"R_RAW.json"))
 stopifnot(proof$passed,all(vapply(old$methods,function(z)z$convergence==1,TRUE)),all(vapply(native$methods,function(z)z$passed,TRUE)))
 theta<-native$theta;w<-native$weight;center<-c(proof$forms$X$center,proof$forms$Y$center)
 stopifnot(max(abs(center-native$center))<=1e-12)
 V<-matrix(0,48,48);V[1:24,1:24]<-proof$forms$X$R_covariance;V[25:48,25:48]<-proof$forms$Y$R_covariance
 probs<-function(steps,nodes)as.matrix(gpcm(cbind(a=1,matrix(steps,8,3,byrow=TRUE)),cat=rep(4,8),theta=nodes,D=1)@prob[,-1])
 QGH<-function(v,method){
  A<-v[1];B<-v[2]
  if(!is.finite(A)||A<=0||!is.finite(B))return(list(value=Inf))
  z<-(theta-B)/A;p<-probs(v[3:26],z);q<-probs(v[27:50],theta);dp<-d2p<-p
  for(j in 1:8){ix<-(j-1)*4+1:4;mu<-as.numeric(p[,ix]%*%(0:3));variance<-as.numeric(p[,ix]%*%((0:3)^2))-mu^2
   delta<-sweep(matrix(0:3,30,4,byrow=TRUE),1,mu,"-");dp[,ix]<-p[,ix]*delta;d2p[,ix]<-p[,ix]*sweep(delta^2,1,variance,"-")}
  za<- -z/A;zb<- -1/A;aa<-2*z/A^2;ab<-1/A^2
  pa<-dp*za;pb<-dp*zb;paa<-d2p*za^2+dp*aa;pab<-d2p*za*zb+dp*ab;pbb<-d2p*zb^2;d<-p-q
  if(method=="HB"){
   total<-function(x)sum(w*rowSums(x))/32
   value<-total(d^2);g<-2*c(total(d*pa),total(d*pb))
   H<-2*matrix(c(total(pa^2+d*paa),total(pa*pb+d*pab),total(pa*pb+d*pab),total(pb^2+d*pbb)),2,2)
  }else{
   sc<-rep(0:3,8);d<-as.numeric(d%*%sc);pa<-as.numeric(pa%*%sc);pb<-as.numeric(pb%*%sc);paa<-as.numeric(paa%*%sc);pab<-as.numeric(pab%*%sc);pbb<-as.numeric(pbb%*%sc)
   total<-function(x)sum(w*x);value<-total(d^2);g<-2*c(total(d*pa),total(d*pb))
   H<-2*matrix(c(total(pa^2+d*paa),total(pa*pb+d*pab),total(pa*pb+d*pab),total(pb^2+d*pbb)),2,2)
  }
  list(value=value,gradient=g,Hessian=H,probability=p)
 }
 solve_newton<-function(method){
  b<-c(1,mean(center[25:48])-mean(center[1:24]));history<-list();passed<-FALSE;reason<-"iteration limit"
  for(iteration in 0:30){
   z<-QGH(c(b,center),method);history[[length(history)+1]]<-list(iteration=iteration,AB=b,objective=z$value,gradient=max(abs(z$gradient)))
   if(!is.finite(z$value)||any(!is.finite(z$gradient))){reason<-"nonfinite";break}
   ev<-eigen(z$Hessian,symmetric=TRUE)$values
   if(max(abs(z$gradient))<=1e-10&&min(ev)>0){passed<-TRUE;reason<-"original-coordinate gradient criterion and positive full Hessian";break}
   if(iteration==30)break
   damping<-max(0,1e-10-min(ev));direction<- -solve(z$Hessian+diag(damping,2),z$gradient)
   descent<-sum(z$gradient*direction);if(!is.finite(descent)||descent>=0){reason<-"non-descent";break}
   accepted<-FALSE
   for(backtrack in 0:25){step<-2^(-backtrack);candidate<-b+step*direction;q<-QGH(c(candidate,center),method)$value
    if(is.finite(q)&&q<=z$value+1e-4*step*descent){b<-candidate;accepted<-TRUE;break}}
   if(!accepted){reason<-"line search refused";break}
  }
  list(passed=passed,AB=b,reason=reason,iterations=iteration,history=history)
 }
 output<-list()
 for(method in c("HB","SL")){
  opt<-solve_newton(method);value<-c(opt$AB,center);z<-QGH(value,method);scale<-pmax(abs(value),.1)
  derivative<-function(d)jacobian(function(u)QGH(value+scale*(u-1),method)$gradient,rep(1,50),method.args=list(d=d,eps=d/10,r=4))/matrix(scale,2,50,byrow=TRUE)
  G<-derivative(.01);G2<-derivative(.005);H<-z$Hessian;ev<-eigen(H,symmetric=TRUE)$values;D<- -solve(H,G[,3:50]);C<-D%*%V%*%t(D)
  gradient_gap<-max(abs(z$gradient-grad(function(b)QGH(c(b,center),method)$value,opt$AB)))
  Hessian_gap<-max(abs(H-hessian(function(b)QGH(c(b,center),method)$value,opt$AB)))
  implicit_H_gap<-max(abs(H-G[,1:2]));stable<-max(abs(G-G2))/max(abs(G))
  physical<-function(b)c(rep(1/b[1],8),b[1]*center[1:24]+b[2])
  expected<-rbind(cbind(rep(-1/opt$AB[1]^2,8),0),cbind(center[1:24],1));jgap<-max(abs(jacobian(physical,opt$AB)-expected))
  package_gap<-max(abs(old$methods[[method]]$package_AB-opt$AB))
  gates<-list(Newton=opt$passed,gradient=max(abs(z$gradient))<=1e-10,gradient_numeric=gradient_gap<=1e-8,Hessian_numeric=Hessian_gap<=1e-8,Hessian_implicit=implicit_H_gap<=1e-8,physical_Jacobian=jgap<=1e-8,PD=min(ev)>0,condition=max(ev)/min(ev)<=1e8,Richardson=stable<=.001,previous_package_point=package_gap<=1e-5,covariance_PD=min(eigen(C,symmetric=TRUE)$values)>0)
  output[[method]]<-list(passed=all(unlist(gates)),gates=gates,AB=opt$AB,objective=z$value,gradient_max=max(abs(z$gradient)),gradient_numeric_gap=gradient_gap,Hessian_numeric_gap=Hessian_gap,implicit_Hessian_gap=implicit_H_gap,physical_Jacobian_gap=jgap,condition=max(ev)/min(ev),stability=stable,Jacobian=unname(D),covariance=unname(C),SE=sqrt(diag(C)),probability=unname(z$probability),solver="Independent analytic R Newton with objective-preserving backtracking",Newton=opt,old_failed_nlminb_convergence=old$methods[[method]]$convergence,old_plink_point=old$methods[[method]]$package_AB)
 }
 save(list(methods=output,CPU_seconds=unname(sum((proc.time()-t0)[1:2])),new_itemfits=0,MC=0,item_center_drift=max(abs(center-native$center)),old_successful_form_information_reruns=0,old_failed_reference_preserved=TRUE),"R_NEWTON_RAW.json")
},error=function(e)save(list(error=conditionMessage(e),CPU_seconds=unname(sum((proc.time()-t0)[1:2]))),"R_NEWTON_FAILURE.json"))
