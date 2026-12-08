args<-commandArgs(TRUE);d<-args[1]
suppressPackageStartupMessages({library(mirt);library(jsonlite);library(numDeriv)})
stopifnot(as.character(packageVersion("mirt"))=="1.48")
save<-function(x,n)write_json(x,file.path(d,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
save(list(R=R.version.string,mirt=as.character(packageVersion("mirt")),numDeriv=as.character(packageVersion("numDeriv"))),"R_VERSIONS.json")
tryCatch({
 cfg<-fromJSON(file.path(d,"CONFIG.json"));py<-fromJSON(file.path(d,"Python_INFORMATION.json"));stopifnot(isTRUE(py$preflight));dat<-as.matrix(read.csv(file.path(d,"data.csv"),check.names=FALSE));J<-ncol(dat);C<-cfg$n_categories;case<-cfg$case;binary<-case%in%c("1PL_fixed","1PL_common","2PL","3PL","4PL")
 grid<-read.csv(file.path(d,"integration.csv"));nodes<-matrix(grid$theta);w<-grid$weight;v<-as.numeric(py$center)
 unpack<-function(v){
  if(binary){
   if(cfg$fixed){a<-rep(1,J);b<-v;c<-rep(0,J)}else if(cfg$common){a<-rep(v[1],J);b<-v[-1];c<-rep(0,J)}else{a<-v[seq_len(J)];b<-v[J+seq_len(J)];c<-if(case%in%c("3PL","4PL"))v[2*J+seq_len(J)]else rep(0,J)};u<-if(case=="4PL")v[3*J+seq_len(J)]else rep(1,J)
  }else if(case=="NRM"){z<-matrix(v,J,2*(C-1),byrow=TRUE);a<-cbind(0,z[,seq_len(C-1),drop=FALSE]);b<-cbind(0,z[,C-1+seq_len(C-1),drop=FALSE]);c<-NULL}
  else if(case=="PCM"){a<-rep(1,J);b<-matrix(v,J,C-1,byrow=TRUE);c<-NULL}
  else{z<-matrix(v,J,C,byrow=TRUE);a<-z[,1];b<-z[,-1,drop=FALSE];c<-NULL}
  list(a=a,b=b,c=c,u=if(binary)u else NULL)
 }
 type<-if(binary)if(case=="4PL")"4PL"else if(case=="3PL")"3PL"else"2PL"else switch(case,GRM="graded",PCM="gpcm",GPCM="gpcm",NRM="nominal")
 sv<-mirt(dat,1,itemtype=type,pars="values",verbose=FALSE);point<-unpack(v)
 for(j in seq_len(J)){
  it<-colnames(dat)[j];ix<-sv$item==it
  sv$value[ix&sv$name=="a1"]<-if(case=="NRM")1 else point$a[j]
  if(binary){
   sv$value[ix&sv$name=="d"]<- -point$a[j]*point$b[j]
   if(case%in%c("3PL","4PL"))sv$value[ix&sv$name=="g"]<-point$c[j]
   if(case=="4PL")sv$value[ix&sv$name=="u"]<-point$u[j]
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
    if(case%in%c("3PL","4PL"))p[fn=="g"]<-getFromNamespace("logit","mirt")(z$c[j])
    if(case=="4PL")p[fn=="u"]<-getFromNamespace("logit","mirt")(z$u[j])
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
   if(case%in%c("3PL","4PL"))put("g",2*J+j,1/(point$c[j]*(1-point$c[j])))
   if(case=="4PL")put("u",3*J+j,1/(point$u[j]*(1-point$u[j])))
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
 jacobian_gap<-max(abs(A-jacobian(function(z)unlist(map(z)),v)));stopifnot(jacobian_gap<=1e-8)
 save(list(analytic=unname(A),max_gap=jacobian_gap),"R_JACOBIAN.json")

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
  if(case%in%c("3PL","4PL"))p<-p+sum(dnorm(z$b,0,2,log=TRUE))+sum(dbeta(z$c,2,8,log=TRUE))
  if(case=="4PL")p<-p+sum(dbeta(z$u,8,2,log=TRUE))
  p
 }
 ll<-function(v){
  pars<-map(v);logs<-matrix(0,nrow(patterns),nrow(nodes))
  for(j in seq_len(J)){obs<-which(!is.na(patterns[,j]));lp<-trace(j,pars[[j]]);logs[obs,]<-logs[obs,,drop=FALSE]+t(lp[,patterns[obs,j]+1L,drop=FALSE])}
  z<-sweep(logs,2,log(w),"+");mx<-apply(z,1,max);sum(freq*(mx+log(rowSums(exp(z-mx)))))
 }
 fun<-function(v)ll(v)+prior(v)
 identity<-abs(fun(v)-py$common_objective);stopifnot(identity<=1e-6)
 z<-unpack(v);cold<-v*0;lower<-v*0-6;upper<-v*0+6
 if(binary){
  if(cfg$fixed)cold[]<-0 else if(cfg$common){cold[1]<-1;lower[1]<-.1;upper[1]<-5}else{cold[seq_len(J)]<-1;lower[seq_len(J)]<-.1;upper[seq_len(J)]<-5}
  if(case%in%c("3PL","4PL")){cold[2*J+seq_len(J)]<-.2;lower[2*J+seq_len(J)]<-0;upper[2*J+seq_len(J)]<-.5}
  if(case=="4PL"){cold[3*J+seq_len(J)]<-.8;lower[3*J+seq_len(J)]<-.5;upper[3*J+seq_len(J)]<-1}
 }else if(case=="NRM"){
  cold<-as.vector(t(cbind(matrix(rep(seq_len(C-1),J),J,C-1,byrow=TRUE),matrix(0,J,C-1))))
  for(j in seq_len(J)){ix<-(j-1)*2*(C-1)+seq_len(C-1);lower[ix]<- -5;upper[ix]<-5}
 }else if(case=="PCM")cold<-rep(seq(-1,1,length.out=C-1),J)
 else{
  cold<-rep(c(1,seq(-1,1,length.out=C-1)),J);ix<-(seq_len(J)-1)*C+1;lower[ix]<-.1;upper[ix]<-5
 }
 objective<-function(v){
  if(case=="GRM"&&any(apply(unpack(v)$b,1,function(z)any(diff(z)<=1e-6))))return(1e100)
  q<-fun(v);if(!is.finite(q))return(1e100);-q
 }
 suppressPackageStartupMessages(library(nloptr))
 # Independent analytic 4PL posterior score (stats priors; P recomputed from the ICC formula and checked against probtrace).
 scorefn<-function(v){
  z<-unpack(v);th<-nodes[,1];Q<-length(th);logs<-matrix(0,nrow(patterns),Q);Pm<-matrix(0,Q,J)
  for(j in seq_len(J)){Pm[,j]<-z$c[j]+(z$u[j]-z$c[j])*plogis(z$a[j]*(th-z$b[j]));obs<-which(!is.na(patterns[,j]));y<-patterns[obs,j]
   logs[obs,]<-logs[obs,,drop=FALSE]+outer(y,log(Pm[,j]))+outer(1-y,log(1-Pm[,j]))}
  zz<-sweep(logs,2,log(w),"+");mx<-apply(zz,1,max);W<-exp(zz-mx);W<-W/rowSums(W);Wf<-W*freq;g<-numeric(4*J)
  for(j in seq_len(J)){obs<-which(!is.na(patterns[,j]));y<-patterns[obs,j];t<-th-z$b[j];F<-plogis(z$a[j]*t);gF<-F*(1-F);D<-z$u[j]-z$c[j];P<-Pm[,j]
   R<-outer(y,P,"-")/matrix(P*(1-P),length(obs),Q,byrow=TRUE);s<-colSums(Wf[obs,,drop=FALSE]*R)
   g[j]<-sum(s*D*gF*t);g[J+j]<-sum(-s*D*gF*z$a[j]);g[2*J+j]<-sum(s*(1-F));g[3*J+j]<-sum(s*F)}
  g[seq_len(J)]<-g[seq_len(J)]-log(z$a)/(z$a*.25)-1/z$a;g[J+seq_len(J)]<-g[J+seq_len(J)]-z$b/4
  g[2*J+seq_len(J)]<-g[2*J+seq_len(J)]+1/z$c-7/(1-z$c);g[3*J+seq_len(J)]<-g[3*J+seq_len(J)]+7/z$u-1/(1-z$u)
  list(gradient=g,P=Pm)}
 pt<-sapply(seq_len(J),function(j){item<-items[[j]];slot(item,"par")<-map(v)[[j]];probtrace(item,nodes)[,2]})
 icc_gap<-max(abs(scorefn(v)$P-pt))
 audit<-sapply(list(cold,v),function(p)max(abs(scorefn(p)$gradient-grad(fun,p))))
 save(list(ICC_formula_vs_probtrace=icc_gap,analytic_vs_numDeriv_gradient=audit,points=c("cold","native")),"R_SCORE_AUDIT.json")
 stopifnot(icc_gap<=1e-12,max(audit)<=1e-4)
 N<-nrow(dat)
 # v3: optimize in (a,b,logit c,logit d) = mirt's own internal g/u coordinates; same open feasible set (prior density 0 at c=0,d=1), no barrier.
 K<-2*J;tr<-function(z)c(z[seq_len(K)],plogis(z[K+seq_len(2*J)]))
 f3<-function(z){p<-tr(z);q<-fun(p);if(!is.finite(q))stop("non-finite posterior inside open feasible set")
  g<-scorefn(p)$gradient;cc<-p[K+seq_len(2*J)];list(objective=-q/N,gradient=-c(g[seq_len(K)],g[K+seq_len(2*J)]*cc*(1-cc))/N)}
 z0<-c(cold[seq_len(K)],qlogis(cold[K+seq_len(2*J)]))
 lb<-c(lower[seq_len(K)],rep(-Inf,J),rep(0,J));ub<-c(upper[seq_len(K)],rep(0,J),rep(Inf,J))
 started<-proc.time()[3]
 direct<-nloptr(x0=z0,eval_f=f3,lb=lb,ub=ub,opts=list(algorithm="NLOPT_LD_SLSQP",maxeval=5000L,maxtime=300,xtol_rel=1e-12,ftol_rel=0))
 sol<-tr(direct$solution)
 opt<-list(par=sol,value=-fun(sol),convergence=if(direct$status%in%1:4)0L else 1L,message=direct$message,counts=c(status=direct$status,iterations=direct$iterations))
 save(list(par=opt$par,value=opt$value,convergence=opt$convergence,message=opt$message,counts=opt$counts,seconds=unname(proc.time()[3]-started),API="v3 nloptr NLOPT_LD_SLSQP in (a,b,logit c,logit d); independent analytic score (chain rule); actual mirt1.48 probtrace + stats priors; 1/N; cold a=1,b=0,c=.2,d=.8; original a/b bounds, c<=.5, d>=.5; xtol_rel1e-12, ftol disabled, maxeval5000"),"R_OPTIM_RAW.json")
 rv<-opt$par
 if(case=="NRM"){
  sign<-sign(unpack(v)$a[1,C]*unpack(rv)$a[1,C])
  if(sign<0)for(j in seq_len(J)){ix<-(j-1)*2*(C-1)+seq_len(C-1);rv[ix]<- -rv[ix]}
 }
 paramgap<-max(abs(rv-v));objectivegap<-abs(fun(rv)-fun(v));rscore<-max(abs(grad(fun,rv)))/nrow(dat);score<-max(abs(grad(fun,v)))/nrow(dat)
 save(list(convergence=opt$convergence,parameter_gap=paramgap,objective_gap=objectivegap,score_at_R=rscore,score_at_native=score,center_gap=center_gap,likelihood_identity=identity,prior=cfg$prior,mask=is.na(dat),new_R_calibrations=1),"R_CALIBRATION_DIAGNOSTICS.json")
 stopifnot(opt$convergence==0L,paramgap<=.001,objectivegap<=.001,rscore<=1e-5,score<=1e-5)
 sc<-pmax(abs(v),.1);u0<-rep(1,length(v));scaled<-function(u)fun(v+sc*(u-u0))
 H<-hessian(scaled,u0,method.args=list(d=.01,eps=.001,r=4))/outer(sc,sc);H2<-hessian(scaled,u0,method.args=list(d=.005,eps=.0005,r=4))/outer(sc,sc)
 save(list(H=unname(H),H2=unname(H2)),"R_RAW_HESSIANS.json")
 I<- -H;V<-solve(I);ev<-eigen(V,symmetric=TRUE)$values;ss<-sqrt(abs(diag(I)));stable<-max(abs(H-H2)/outer(ss,ss))
 save(list(covariance=unname(V),eigenvalues=ev,condition=max(ev)/min(ev),stability=stable),"R_RAW_COVARIANCE.json");stopifnot(min(ev)>0,max(ev)/min(ev)<=1e8,stable<=.001)
 center_drift<-max(vapply(seq_len(J),function(j)max(abs(slot(items[[j]],"par")-original[[j]])),0.));stopifnot(center_drift<=1e-12)
 probs<-lapply(seq_len(J),function(j){item<-items[[j]];slot(item,"par")<-map(v)[[j]];unname(probtrace(item,nodes))})
 save(list(passed=TRUE,covariance=unname(V),SE=sqrt(diag(V)),center=v,center_gap=center_gap,center_drift=center_drift,Jacobian_gap=jacobian_gap,condition=max(ev)/min(ev),stability=stable,score=score,probability=probs,calibration_parameter_gap=paramgap,calibration_objective_gap=objectivegap,seconds=unname(proc.time()[3]-started),numerical_only=TRUE),"R_INFORMATION.json")
},error=function(e)save(list(passed=FALSE,error=conditionMessage(e)),"R_INFORMATION.json"))
