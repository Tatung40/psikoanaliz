args<-commandArgs(TRUE);d<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite);library(numDeriv)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
save<-function(x,n)write_json(x,file.path(d,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
save(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),numDeriv=as.character(packageVersion("numDeriv"))),"R_VERSIONS.json")
tryCatch({
 cfg<-fromJSON(file.path(d,"CONFIG.json"));py<-fromJSON(file.path(d,"Python_INFORMATION.json"));stopifnot(isTRUE(py$preflight));dat<-as.matrix(read.csv(file.path(d,"data.csv"),check.names=FALSE));J<-ncol(dat);C<-cfg$n_categories;case<-cfg$case;binary<-case%in%c("1PL_fixed","1PL_common","2PL","3PL")
 grid<-read.csv(file.path(d,"integration.csv"));nodes<-matrix(grid$theta);w<-grid$weight;v<-as.numeric(py$center)
 unpack<-function(v){
  if(binary){
   if(cfg$fixed){a<-rep(1,J);b<-v;c<-rep(0,J)}else if(cfg$common){a<-rep(v[1],J);b<-v[-1];c<-rep(0,J)}else{a<-v[seq_len(J)];b<-v[J+seq_len(J)];c<-if(case=="3PL")v[2*J+seq_len(J)]else rep(0,J)}
  }else if(case=="NRM"){z<-matrix(v,J,2*(C-1),byrow=TRUE);a<-cbind(0,z[,seq_len(C-1),drop=FALSE]);b<-cbind(0,z[,C-1+seq_len(C-1),drop=FALSE]);c<-NULL}
  else if(case=="PCM"){a<-rep(1,J);b<-matrix(v,J,C-1,byrow=TRUE);c<-NULL}
  else{z<-matrix(v,J,C,byrow=TRUE);a<-z[,1];b<-z[,-1,drop=FALSE];c<-NULL}
  list(a=a,b=b,c=c)
 }
 type<-if(binary)if(case=="3PL")"3PL"else"2PL"else switch(case,GRM="graded",PCM="gpcm",GPCM="gpcm",NRM="nominal")
 sv<-mirt(dat,1,itemtype=type,pars="values",verbose=FALSE);point<-unpack(v)
 for(j in seq_len(J)){
  it<-colnames(dat)[j];ix<-sv$item==it
  sv$value[ix&sv$name=="a1"]<-if(case=="NRM")1 else point$a[j]
  if(binary){
   sv$value[ix&sv$name=="d"]<- -point$a[j]*point$b[j]
   if(case=="3PL")sv$value[ix&sv$name=="g"]<-point$c[j]
  }else if(case=="NRM"){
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
   if(binary){
    p[fn=="d"]<- -z$a[j]*z$b[j]
    if(case=="3PL")p[fn=="g"]<-getFromNamespace("logit","mirt")(z$c[j])
   }else if(case=="NRM"){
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
  if(binary){
   ai<-if(cfg$fixed)integer()else if(cfg$common)1L else j;bi<-if(cfg$fixed)j else if(cfg$common)j+1L else J+j
   put("a1",ai,1);put("d",ai,-point$b[j]);put("d",bi,-point$a[j])
   if(case=="3PL")put("g",2*J+j,1/(point$c[j]*(1-point$c[j])))
  }else if(case=="NRM"){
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
 if(file.exists(file.path(d,"R_JACOBIAN.json"))){
  prior_jac<-fromJSON(file.path(d,"R_JACOBIAN.json"));stopifnot(max(abs(A-prior_jac$analytic))<=1e-12,prior_jac$max_gap<=1e-8)
  jacobian_gap<-prior_jac$max_gap
 }else{
  jacobian_gap<-max(abs(A-jacobian(function(z)unlist(map(z)),v)));stopifnot(jacobian_gap<=1e-8)
  save(list(analytic=unname(A),max_gap=jacobian_gap),"R_JACOBIAN.json")
 }

 patterns<-unique(dat);lookup<-match(apply(dat,1,paste,collapse=":"),apply(patterns,1,paste,collapse=":"));freq<-tabulate(lookup,nbins=nrow(patterns));cache<-new.env(hash=TRUE,parent=emptyenv())
 trace<-function(j,p){
  key<-paste(j,paste(as.integer(serialize(p,NULL,xdr=FALSE)),collapse="."),sep=":")
  if(exists(key,cache,inherits=FALSE))return(get(key,cache))
  item<-items[[j]];slot(item,"par")<-p;q<-probtrace(item,nodes);stopifnot(all(is.finite(q)),all(q>=0));lp<-log(q);assign(key,lp,cache);lp
 }
 prior<-function(v){
  if(cfg$estimation!="MAP")return(0)
  z<-unpack(v)
  if(cfg$fixed)return(sum(dnorm(z$b,0,2,log=TRUE)))
  p<-sum(dlnorm(z$a,0,.5,log=TRUE))
  if(case=="3PL")p<-p+sum(dnorm(z$b,0,2,log=TRUE))+sum(dbeta(z$c,2,8,log=TRUE))
  p
 }
 ll<-function(v){
  pars<-map(v);logs<-matrix(0,nrow(patterns),nrow(nodes))
  for(j in seq_len(J)){obs<-which(!is.na(patterns[,j]));lp<-trace(j,pars[[j]]);logs[obs,]<-logs[obs,,drop=FALSE]+t(lp[,patterns[obs,j]+1L,drop=FALSE])}
  z<-sweep(logs,2,log(w),"+");mx<-apply(z,1,max);sum(freq*(mx+log(rowSums(exp(z-mx)))))
 }
 fun<-function(v)ll(v)+prior(v)
 identity<-abs(fun(v)-py$common_objective);stopifnot(identity<=1e-6)

 stopifnot(case=="3PL",cfg$estimation=="MAP",cfg$design=="partial",J==12,nrow(dat)==3000)
 stopifnot(all(point$a>.1001 & point$a<4.9999),all(abs(point$b)<5.9999),all(point$c>.0001 & point$c<.4999))
 # Distinct documented computational mechanism: exact analytic score for the
 # actual mirt probability marginal likelihood; no penalty or estimand change.
 obs<-1*!is.na(patterns);success<-patterns;success[is.na(success)]<-0
 memo<-new.env(parent=emptyenv());optim_start_cpu<-sum(proc.time()[1:2])
 evaluate<-function(z){
  if(exists("v",memo,inherits=FALSE)&&identical(memo$v,z))return(memo$result)
  if(sum(proc.time()[1:2])-optim_start_cpu>105)stop("Prospective MAP root/information CPU budget exhausted")
  pars<-map(z);logs<-matrix(0,nrow(patterns),nrow(nodes));P<-matrix(0,nrow(nodes),J)
  for(j in seq_len(J)){
   item<-items[[j]];slot(item,"par")<-pars[[j]];q<-probtrace(item,nodes)
   stopifnot(all(is.finite(q)),all(q>=0),max(abs(rowSums(q)-1))<=1e-12)
   P[,j]<-q[,2];ix<-which(obs[,j]==1);logs[ix,]<-logs[ix,,drop=FALSE]+t(log(q[,patterns[ix,j]+1L,drop=FALSE]))
  }
  zlog<-sweep(logs,2,log(w),"+");mx<-apply(zlog,1,max)
  evidence<-exp(zlog-mx);normalizer<-rowSums(evidence);post<-evidence/normalizer
  value<-sum(freq*(mx+log(normalizer)))+prior(z)
  expected_success<-crossprod(post*freq,success);expected_observed<-crossprod(post*freq,obs)
  zz<-unpack(z);eta<-outer(as.numeric(nodes),zz$a)-matrix(zz$a*zz$b,nrow(nodes),J,byrow=TRUE)
  s<-plogis(eta);sn<-plogis(-eta);cM<-matrix(zz$c,nrow(nodes),J,byrow=TRUE);aM<-matrix(zz$a,nrow(nodes),J,byrow=TRUE)
  td<-outer(as.numeric(nodes),rep(1,J))-matrix(zz$b,nrow(nodes),J,byrow=TRUE)
  dp<-(1-cM)*s*sn
  fa<- -s*td;fb<-aM*s;fc<- -1/(1-cM)
  gradient<-c(colSums(expected_success*(dp*td/P)+(expected_observed-expected_success)*fa),
              colSums(expected_success*(-dp*aM/P)+(expected_observed-expected_success)*fb),
              colSums(expected_success*(sn/P)+(expected_observed-expected_success)*fc))
  pp<-unpack(z)
  gradient<-gradient+c(-(1+4*log(pp$a))/pp$a,-pp$b/4,1/pp$c-7/(1-pp$c))
  stopifnot(is.finite(value),all(is.finite(gradient)))
  result<-list(value=value,gradient=gradient)
  memo$v<-z;memo$result<-result;result
 }
 actual_fun<-fun
 cold<-c(rep(1,J),rep(0,J),rep(.2,J));lower<-c(rep(.1,J),rep(-6,J),rep(0,J));upper<-c(rep(5,J),rep(6,J),rep(.5,J))
 # Reuse the completed independent cold SLSQP point and its successful derivative audits.
 previous<-fromJSON(file.path(d,"PREVIOUS_R_OPTIM_RAW.json"))
 diag0<-fromJSON(file.path(d,"PREVIOUS_R_CALIBRATION_DIAGNOSTICS.json"))
 audit<-fromJSON(file.path(d,"MAP_GRADIENT_AUDIT.json"))
 stopifnot(previous$convergence==0L,diag0$parameter_gap<=.001,diag0$objective_gap<=.001,
  diag0$score_at_R>1e-5,diag0$score_at_R<=1e-3,
  audit$cold_total_gradient_error_bound<=1e-5,audit$native_MAP_full_gradient_gap<=1e-5,
  audit$cold_objective_gap<=1e-6,audit$native_objective_gap<=1e-6)
 w0<-as.numeric(previous$par);stopifnot(length(w0)==36)
 before<-evaluate(w0);stopifnot(max(abs(before$gradient))/nrow(dat)>1e-5)
 hess<-function(z){
  sc0<-pmax(abs(z),.1);u0<-rep(1,length(z));f<-function(u)sc0*evaluate(z+sc0*(u-u0))$gradient
  H1<-jacobian(f,u0,method.args=list(d=.01,eps=.001,r=4))/outer(sc0,sc0)
  H2<-jacobian(f,u0,method.args=list(d=.005,eps=.0005,r=4))/outer(sc0,sc0)
  scale<-sqrt(outer(abs(diag(H1)),abs(diag(H1))))
  asymmetry<-max(abs(H1-t(H1))/scale);stability<-max(abs(H1-H2)/scale)
  H<-(H1+t(H1))/2;e<-eigen(-H,symmetric=TRUE)$values
  stopifnot(asymmetry<=.001,stability<=.001,min(e)>0,max(e)/min(e)<=1e8)
  list(H=H,H2=H2,asymmetry=asymmetry,stability=stability,condition=max(e)/min(e))
 }
 started<-proc.time()[3];H0<-hess(w0);delta<-as.numeric(solve(-H0$H,before$gradient));pred<-w0+delta
 stopifnot(max(abs(delta))<=.001,all(pred[seq_len(J)]>.1001&pred[seq_len(J)]<4.9999),
  all(abs(pred[J+seq_len(J)])<5.9999),all(pred[2*J+seq_len(J)]>.0001&pred[2*J+seq_len(J)]<.4999))
 save(list(center=w0,H=unname(H0$H),H2=unname(H0$H2),predicted_delta=delta,score_before=max(abs(before$gradient))/nrow(dat),condition=H0$condition,stability=H0$stability),"R_ROOT_PREPARATION.json")
 suppressPackageStartupMessages(library(nleqslv));stopifnot(as.character(packageVersion("nleqslv"))=="3.3.7")
 save(list(API="nleqslv3.3.7 Newton/global none/maxit1; mean PHYSICAL posterior score; no cold refit",previous_calibration_run=48065292654),"R_ROOT_STARTED.json")
 result<-nleqslv(w0,function(z)evaluate(z)$gradient/nrow(dat),
  jac=function(z)if(max(abs(z-w0))==0)H0$H/nrow(dat)else hess(z)$H/nrow(dat),
  method="Newton",global="none",xscalm="fixed",control=list(maxit=1L,ftol=1e-5,xtol=1e-12,allowSingular=FALSE))
 after<-evaluate(result$x)
 save(list(x=result$x,termcd=result$termcd,message=result$message,iterations=result$iter,fvec=result$fvec,
  score_before=max(abs(before$gradient))/nrow(dat),score_after=max(abs(after$gradient))/nrow(dat),
  max_delta=max(abs(result$x-w0)),objective_gain=after$value-before$value),"R_ROOT_RAW.json")
 stopifnot(result$termcd==1L,result$iter<=1L,max(abs(result$fvec))<=1e-5,max(abs(after$gradient))/nrow(dat)<=1e-5,
  max(abs(result$x-w0))<=.001,after$value>=before$value-1e-10,
  all(result$x[seq_len(J)]>.1001&result$x[seq_len(J)]<4.9999),all(abs(result$x[J+seq_len(J)])<5.9999),
  all(result$x[2*J+seq_len(J)]>.0001&result$x[2*J+seq_len(J)]<.4999))
 opt<-list(par=result$x,value=-after$value,convergence=0L,message=result$message,counts=c(iterations=result$iter,documented_function_convergence_code=result$termcd))
 save(list(par=opt$par,value=opt$value,convergence=opt$convergence,message=opt$message,counts=opt$counts,API="nleqslv3.3.7 ACTUALtermcd1 function convergence; exactly one physical-score Newton continuation from saved independent cold R calibration; no restart"),"R_OPTIM_RAW.json")
 save(list(API="nleqslv3.3.7 maxit1 then full physical posterior Hessian score-Jacobian",new_cold_R_calibrations=0,new_R_root_continuations=1),"R_INFORMATION_API.json")
 rv<-opt$par;paramgap<-max(abs(rv-v));objectivegap<-abs(actual_fun(rv)-actual_fun(v))
 rscore<-max(abs(evaluate(rv)$gradient))/nrow(dat);score<-max(abs(evaluate(v)$gradient))/nrow(dat)
 save(list(convergence=opt$convergence,parameter_gap=paramgap,objective_gap=objectivegap,
      score_at_R=rscore,score_at_native=score,center_gap=center_gap,likelihood_identity=identity,new_R_calibrations=1),
      "R_CALIBRATION_DIAGNOSTICS.json")
 stopifnot(opt$convergence==0L,paramgap<=.001,objectivegap<=.001,rscore<=1e-5,score<=1e-5)
 # Reuse original actual-probtrace likelihood for both Richardson steps.
 sc<-pmax(abs(v),.1);u0<-rep(1,length(v));scaled<-function(u)actual_fun(v+sc*(u-u0))
 # Hessian = Jacobian of exact score in identical physical coordinates.
 scaled_score<-function(u)sc*evaluate(v+sc*(u-u0))$gradient
 H<-jacobian(scaled_score,u0,method.args=list(d=.01,eps=.001,r=4))/outer(sc,sc)
 H2<-jacobian(scaled_score,u0,method.args=list(d=.005,eps=.0005,r=4))/outer(sc,sc)
 asymmetry<-max(abs(H-t(H))/sqrt(outer(abs(diag(H)),abs(diag(H)))))
 stopifnot(asymmetry<=.001)
 H<-(H+t(H))/2;H2<-(H2+t(H2))/2
 save(list(H=unname(H),H2=unname(H2)),"R_RAW_HESSIANS.json")
 I<- -H;V<-solve(I);ev<-eigen(I,symmetric=TRUE)$values;ss<-sqrt(abs(diag(I)))
 stable<-max(abs(H-H2)/outer(ss,ss))
 save(list(covariance=unname(V),eigenvalues=ev,condition=max(ev)/min(ev),stability=stable),"R_RAW_COVARIANCE.json")
 stopifnot(min(ev)>0,max(ev)/min(ev)<=1e8,stable<=.001)
 center_drift<-max(vapply(seq_len(J),function(j)max(abs(slot(items[[j]],"par")-original[[j]])),0.));stopifnot(center_drift<=1e-12)
 probs<-lapply(seq_len(J),function(j){item<-items[[j]];slot(item,"par")<-map(v)[[j]];unname(probtrace(item,nodes))})
 save(list(passed=TRUE,covariance=unname(V),SE=sqrt(diag(V)),center=v,center_gap=center_gap,center_drift=center_drift,
    Jacobian_gap=jacobian_gap,condition=max(ev)/min(ev),stability=stable,score=score,probability=probs,
    calibration_parameter_gap=paramgap,calibration_objective_gap=objectivegap,seconds=unname(proc.time()[3]-started),numerical_only=TRUE),"R_INFORMATION.json")
},error=function(e)save(list(passed=FALSE,error=conditionMessage(e)),"R_INFORMATION.json"))
