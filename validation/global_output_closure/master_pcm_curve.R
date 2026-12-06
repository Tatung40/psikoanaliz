
suppressPackageStartupMessages({library(plink);library(numDeriv);library(jsonlite)})
stopifnot(gsub("-",".",as.character(packageVersion("plink")))=="1.5.1")
root<-"validation-output/master/pcm_curve";save<-function(x,n)write_json(x,file.path(root,n),auto_unbox=TRUE,digits=NA,matrix="rowmajor")
t0<-proc.time()
tryCatch({
 p<-fromJSON("validation/global_output_closure/MASTER_PCM_LINK_EVIDENCE.json");raw<-fromJSON(file.path(root,"PYTHON_RAW.json"));theta<-raw$theta;w<-raw$weight;center<-c(p$forms$X$center,p$forms$Y$center)
 V<-matrix(0,48,48);V[1:24,1:24]<-p$forms$X$R_covariance;V[25:48,25:48]<-p$forms$Y$R_covariance
 probs<-function(steps,nodes)as.matrix(gpcm(cbind(a=1,matrix(steps,8,3,byrow=TRUE)),cat=rep(4,8),theta=nodes,D=1)@prob[,-1])
 QG<-function(v,method){
  A<-v[1];B<-v[2];z<-(theta-B)/A;px<-probs(v[3:26],z);py<-probs(v[27:50],theta)
  dp<-px
  for(j in 1:8){ix<-(j-1)*4+1:4;mu<-as.numeric(px[,ix]%*%(0:3));dp[,ix]<-px[,ix]*sweep(matrix(0:3,30,4,byrow=TRUE),1,mu,"-")}
  da<-dp*(-z/A);db<- -dp/A;diff<-px-py
  if(method=="HB"){q<-sum(w*rowSums(diff^2))/32;g<-2*c(sum(w*rowSums(diff*da)),sum(w*rowSums(diff*db)))/32}else{
   scores<-rep(0:3,8);d<-as.numeric(diff%*%scores);a<-as.numeric(da%*%scores);b<-as.numeric(db%*%scores);q<-sum(w*d^2);g<-2*c(sum(w*d*a),sum(w*d*b))}
  list(value=q,gradient=g,probability=px)
 }
 pm<-as.poly.mod(8,"gpcm",list(1:8));mats<-lapply(list(center[1:24],center[25:48]),function(v)cbind(a=1,matrix(v,8,3,byrow=TRUE)))
 pars<-as.irt.pars(list(X=mats[[1]],Y=mats[[2]]),common=cbind(1:8,1:8),cat=list(rep(4,8),rep(4,8)),poly.mod=list(pm,pm),grp.names=c("X","Y"))
 output<-list()
 for(method in c("HB","SL")){
  linked<-plink(pars,base.grp=2,D=1,method=method,weights.t=list(theta,w),weights.f=list(theta,w),symmetric=FALSE)
  lc<-link.con(linked,method=method);if(is.list(lc))lc<-lc[[1]];packageAB<-as.numeric(lc[1,])
  initial<-c(1,mean(center[25:48])-mean(center[1:24]))
  objective<-function(b)QG(c(b,center),method)$value;gradient<-function(b)QG(c(b,center),method)$gradient
  opt<-nlminb(initial,objective,gradient,control=list(rel.tol=1e-13,x.tol=1e-12,iter.max=100,eval.max=1000))
  value<-c(opt$par,center);qg<-QG(value,method);scale<-pmax(abs(value),.1)
  derivative<-function(d)jacobian(function(u)QG(value+scale*(u-1),method)$gradient,rep(1,50),method.args=list(d=d,eps=d/10,r=4))/matrix(scale,2,50,byrow=TRUE)
  G<-derivative(.01);G2<-derivative(.005);H<-(G[,1:2]+t(G[,1:2]))/2;ev<-eigen(H,symmetric=TRUE)$values;D<- -solve(H,G[,3:50]);C<-D%*%V%*%t(D)
  gradient_gap<-max(abs(gradient(opt$par)-grad(objective,opt$par)))
  stable<-max(abs(G-G2))/max(abs(G))
  # Physical parameter mapping: transformed slopes1/A and thresholds A*b+B.
  physical<-function(b)c(rep(1/b[1],8),b[1]*center[1:24]+b[2])
  expected<-rbind(cbind(rep(-1/opt$par[1]^2,8),0),cbind(center[1:24],1));jgap<-max(abs(jacobian(physical,opt$par)-expected))
  passed<-opt$convergence==0&&opt$par[1]>0&&max(abs(qg$gradient))<=1e-8&&min(ev)>0&&max(ev)/min(ev)<=1e8&&stable<=.001&&gradient_gap<=1e-8&&jgap<=1e-8&&max(abs(packageAB-opt$par))<=1e-5&&min(eigen(C,symmetric=TRUE)$values)>0
  output[[method]]<-list(passed=passed,AB=opt$par,package_AB=packageAB,objective=qg$value,gradient_max=max(abs(qg$gradient)),gradient_numeric_gap=gradient_gap,physical_Jacobian_gap=jgap,condition=max(ev)/min(ev),stability=stable,Jacobian=unname(D),covariance=unname(C),SE=sqrt(diag(C)),convergence=opt$convergence,probability=unname(qg$probability))
 }
 save(list(methods=output,CPU_seconds=unname(sum((proc.time()-t0)[1:2])),new_itemfits=0,MC=0,actual_R_probability_API="plink1.5-1 gpcm; actual plink HB/SL point check; stats nlminb unrounded objective"),"R_RAW.json")
},error=function(e)save(list(error=conditionMessage(e),CPU_seconds=unname(sum((proc.time()-t0)[1:2]))),"R_FAILURE.json"))
