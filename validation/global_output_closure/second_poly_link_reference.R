args<-commandArgs(TRUE);family<-args[1];root<-file.path("validation-output/master/second_poly_link",family)
suppressPackageStartupMessages({library(mirt);library(numDeriv);library(jsonlite)})
stopifnot(as.character(packageVersion("mirt"))=="1.48");start<-proc.time()
save_root<-function(x,n)write_json(x,file.path(root,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
tryCatch({
 make_form<-function(d){
  save<-function(x,n)write_json(x,file.path(d,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor")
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

  sc<-pmax(abs(v),.1);u0<-rep(1,length(v));H<- -hessian(function(u)ll(v+sc*(u-1)),u0,method.args=list(d=.01,eps=.001,r=4))/outer(sc,sc)
  H2<- -hessian(function(u)ll(v+sc*(u-1)),u0,method.args=list(d=.005,eps=.0005,r=4))/outer(sc,sc)
  save(list(H=unname(H),H2=unname(H2)),"R_RAW_HESSIANS.json")
  V<-solve(H);ev<-eigen(H,symmetric=TRUE)$values;se<-sqrt(diag(V));ss<-sqrt(abs(diag(H)));stability<-max(abs(H-H2)/outer(ss,ss));score<-max(abs(grad(ll,v)))/nrow(dat)
  pp<-lapply(1:J,function(j){it<-items[[j]];slot(it,"par")<-map(v)[[j]];unname(probtrace(it,nodes))})
  gap<-max(vapply(1:J,function(j)max(abs(pp[[j]]-py$probability[,j,])),0.));drift<-max(vapply(1:J,function(j)max(abs(slot(items[[j]],"par")-original[[j]])),0.))
  gates<-list(PD=min(ev)>0,condition=max(ev)/min(ev)<=1e8,stability=stability<=.001,score=score<=1e-5,center_drift=drift<=1e-12,Jacobian=jacobian_gap<=1e-8,probability=gap<=1e-10,LL_identity=identity<=1e-6)
  record<-list(passed=all(unlist(gates)),gates=gates,center=v,covariance=unname(V),SE=se,condition=max(ev)/min(ev),stability=stability,score_per_person=score,probability_gap=gap,Jacobian_gap=jacobian_gap,center_drift=drift,new_R_calibrations=0)
  save(record,"R_FIXED_INFORMATION.json");stopifnot(record$passed)
  curve<-function(coef,t){
   pars<-map(coef);physical<-unpack(coef);p<-lapply(1:J,function(j){it<-items[[j]];slot(it,"par")<-pars[[j]];probtrace(it,matrix(t))});dp<-d2<-p
   for(j in 1:J){
    a<-physical$a[j]
    if(case=="GPCM"){
     mu<-as.numeric(p[[j]]%*%(0:3));var<-as.numeric(p[[j]]%*%((0:3)^2))-mu^2;delta<-sweep(matrix(0:3,length(t),4,byrow=TRUE),1,mu,"-");dp[[j]]<-a*p[[j]]*delta;d2[[j]]<-a^2*p[[j]]*sweep(delta^2,1,var,"-")
    }else{
     S<-plogis(a*outer(t,physical$b[j,],"-"));D1<-a*S*(1-S);D2<-a^2*S*(1-S)*(1-2*S)
     D1<-cbind(0,D1,0);D2<-cbind(0,D2,0);dp[[j]]<-D1[,1:4]-D1[,2:5];d2[[j]]<-D2[,1:4]-D2[,2:5]
    }
   };list(p=do.call(cbind,p),dp=do.call(cbind,dp),d2=do.call(cbind,d2))
  };list(record=record,curve=curve)
 }
 X<-make_form(file.path(root,"X"));Y<-make_form(file.path(root,"Y"));p<-fromJSON(file.path(root,"PYTHON_CURVE_RAW.json"));center<-c(X$record$center,Y$record$center);stopifnot(max(abs(center-p$center))<=1e-12)
 V<-matrix(0,64,64);V[1:32,1:32]<-X$record$covariance;V[33:64,33:64]<-Y$record$covariance;t<-p$theta;w<-p$weight
 QGH<-function(v,method){
  A<-v[1];B<-v[2];if(!is.finite(A)||A<=0||!is.finite(B))return(list(value=Inf))
  z<-(t-B)/A;x<-X$curve(v[3:34],z);y<-Y$curve(v[35:66],t);r<-x$p-y$p;za<- -z/A
  pa<-x$dp*za;pb<- -x$dp/A;paa<-x$d2*za^2+x$dp*(2*z/A^2);pab<- -x$d2*za/A+x$dp/A^2;pbb<-x$d2/A^2
  if(method=="HB"){sumw<-function(v)sum(w*rowSums(v))/32}else{score<-rep(0:3,8);r<-as.numeric(r%*%score);pa<-as.numeric(pa%*%score);pb<-as.numeric(pb%*%score);paa<-as.numeric(paa%*%score);pab<-as.numeric(pab%*%score);pbb<-as.numeric(pbb%*%score);sumw<-function(v)sum(w*v)}
  list(value=sumw(r^2),gradient=2*c(sumw(r*pa),sumw(r*pb)),Hessian=2*matrix(c(sumw(pa^2+r*paa),sumw(pa*pb+r*pab),sumw(pa*pb+r*pab),sumw(pb^2+r*pbb)),2,2))
 }
 solve_newton<-function(method){
  cx<-matrix(center[1:32],8,4,byrow=TRUE);cy<-matrix(center[33:64],8,4,byrow=TRUE);b<-c(1,mean(cy[,-1]-cx[,-1]));history<-list();ok<-FALSE
  for(i in 0:30){
   r<-QGH(c(b,center),method);history[[length(history)+1]]<-list(iteration=i,AB=b,objective=r$value,gradient=max(abs(r$gradient)))
   if(max(abs(r$gradient))<=1e-10&&min(eigen(r$Hessian,symmetric=TRUE)$values)>0){ok<-TRUE;break}
   if(i==30)break
   ev<-eigen(r$Hessian,symmetric=TRUE)$values;direction<- -solve(r$Hessian+diag(max(0,1e-10-min(ev)),2),r$gradient);descent<-sum(direction*r$gradient);if(!is.finite(descent)||descent>=0)break
   accepted<-FALSE
   for(j in 0:25){alpha<-2^(-j);candidate<-b+alpha*direction;v<-QGH(c(candidate,center),method)$value;if(is.finite(v)&&v<=r$value+1e-4*alpha*descent){b<-candidate;accepted<-TRUE;break}}
   if(!accepted)break
  };list(passed=ok,AB=b,history=history)
 }
 records<-list()
 for(method in c("HB","SL")){
  fit<-solve_newton(method);v<-c(fit$AB,center);r<-QGH(v,method);scale<-pmax(abs(v),.1)
  derivative<-function(d)jacobian(function(u)QGH(v+scale*(u-1),method)$gradient,rep(1,66),method.args=list(d=d,eps=d/10,r=4))/matrix(scale,2,66,byrow=TRUE)
  G1<-derivative(.01);G2<-derivative(.005);H<-r$Hessian;ev<-eigen(H,symmetric=TRUE)$values;D<- -solve(H,G1[,3:66]);C<-D%*%V%*%t(D)
  numeric_g<-max(abs(grad(function(b)QGH(c(b,center),method)$value,fit$AB)-r$gradient));numeric_H<-max(abs(hessian(function(b)QGH(c(b,center),method)$value,fit$AB)-H));implicit_H<-max(abs(G1[,1:2]-H));stable<-max(abs(G1-G2))/max(abs(G1))
  physical<-function(b){z<-matrix(center[1:32],8,4,byrow=TRUE);c(z[,1]/b[1],as.numeric(t(b[1]*z[,-1]+b[2])))}
  z<-matrix(center[1:32],8,4,byrow=TRUE);J<-rbind(cbind(-z[,1]/fit$AB[1]^2,0),cbind(as.numeric(t(z[,-1])),1));jgap<-max(abs(J-jacobian(physical,fit$AB)))
  gates<-list(Newton=fit$passed,gradient=max(abs(r$gradient))<=1e-10,numeric_gradient=numeric_g<=1e-8,numeric_Hessian=numeric_H<=1e-8,implicit_Hessian=implicit_H<=1e-8,Jacobian=jgap<=1e-8,PD=min(ev)>0,condition=max(ev)/min(ev)<=1e8,Richardson=stable<=.001,covariance_PD=min(eigen(C,symmetric=TRUE)$values)>0)
  records[[method]]<-list(passed=all(unlist(gates)),gates=gates,AB=fit$AB,SE=sqrt(diag(C)),covariance=unname(C),Jacobian=unname(D),gradient_max=max(abs(r$gradient)),condition=max(ev)/min(ev),stability=stable,Newton=fit)
  save_root(list(methods=records,CPU_seconds=unname(sum((proc.time()-start)[1:2])),new_R_calibrations=0,MC=0),"R_CURVE_RAW.json")
 }
},error=function(e)save_root(list(error=conditionMessage(e),CPU_seconds=unname(sum((proc.time()-start)[1:2]))),"R_FAILURE.json"))
