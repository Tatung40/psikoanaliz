
stopifnot(cfg$estimation=="ML",case%in%c("GRM","3PL"))
cold<-mirt(dat,1,itemtype=type,pars="values",verbose=FALSE)
cold$prior.type<-"none";cold$prior_1<-cold$prior_2<-NA_real_
cold$est[grepl("^(MEAN|COV)_",cold$name)]<-FALSE
cold$value[cold$name=="MEAN_1"]<-0;cold$value[cold$name=="COV_11"]<-1
for(j in seq_len(J)){
 ix<-cold$item==colnames(dat)[j]
 cold$value[ix&cold$name=="a1"]<-1
 cold$lbound[ix&cold$name=="a1"]<-.1;cold$ubound[ix&cold$name=="a1"]<-5
 if(case=="3PL"){
  cold$value[ix&cold$name=="d"]<-0;cold$value[ix&cold$name=="g"]<-.2
  cold$lbound[ix&cold$name=="g"]<-0;cold$ubound[ix&cold$name=="g"]<-.5
 }else for(k in seq_len(C-1))cold$value[ix&cold$name==paste0("d",k)]<- -seq(-1,1,length.out=C-1)[k]
}
freecold<-cold[cold$est,];nfree<-nrow(freecold);stopifnot(nfree==length(v))
lo<-rep(-30,nfree);hi<-rep(30,nfree)
lo[freecold$name=="a1"]<-.1;hi[freecold$name=="a1"]<-5
if(case=="3PL"){lo[freecold$name=="g"]<- -Inf;hi[freecold$name=="g"]<-0}
Aineq<-matrix(0,0,nfree)
for(j in seq_len(J)){
 ai<-which(freecold$item==colnames(dat)[j]&freecold$name=="a1")
 di<-which(freecold$item==colnames(dat)[j]&grepl("^d",freecold$name))
 for(k in di){
  row<-rep(0,nfree);row[ai]<- -6;row[k]<-1;Aineq<-rbind(Aineq,row)
  row[k]<- -1;Aineq<-rbind(Aineq,row)
 }
 if(case=="GRM")for(k in seq_len(length(di)-1)){
  row<-rep(0,nfree);row[ai]<-1e-6;row[di[k+1]]<-1;row[di[k]]<- -1;Aineq<-rbind(Aineq,row)
 }
}
write.csv(cold,file.path(d,"R_EM_START_VALUES.csv"),row.names=FALSE)
save(list(A=unname(Aineq),lower=lo,upper=hi,free_parameter_order=freecold[,c("item","name","parnum")],bounds="Physical a[.1,5], b[-6,6], 3PL c[0,.5]; exact inequalities; g logit coordinate",method="mirt1.48 EM/nloptr SLSQP",Native_center_not_used_for_start=TRUE),"R_EM_CONFIG.json")
started<-proc.time()[3]
emfit<-mirt(dat,1,itemtype=type,pars=cold,method="EM",optimizer="nloptr",
 nloptr_args=list(lb=lo,ub=hi,eval_g_ineq=function(p,optim_args)as.vector(Aineq%*%p),eval_jac_g_ineq=function(p,optim_args)Aineq,opts=list(algorithm="NLOPT_LD_SLSQP",maxeval=2000,xtol_rel=1e-10,ftol_rel=1e-12)),
 TOL=1e-8,SE=FALSE,quadpts=61,accelerate="Ramsay",verbose=FALSE,
 technical=list(NCYCLES=1000,customTheta=nodes,customPriorFun=function(Theta,Etable)w))
saveRDS(emfit,file.path(d,"R_EM_FIT.rds"))
evs<-mod2values(emfit);write.csv(evs,file.path(d,"R_EM_FINAL_VALUES.csv"),row.names=FALSE)
getval<-function(j,key)evs$value[evs$item==colnames(dat)[j]&evs$name==key]
aa<-vapply(seq_len(J),function(j)getval(j,"a1"),0.)
if(case=="3PL"){
 bb<- -vapply(seq_len(J),function(j)getval(j,"d"),0.)/aa
 gg<-vapply(seq_len(J),function(j)getval(j,"g"),0.);rpar<-c(aa,bb,gg)
}else{
 bb<-t(vapply(seq_len(J),function(j)-vapply(seq_len(C-1),function(k)getval(j,paste0("d",k)),0.)/aa[j],numeric(C-1)))
 rpar<-as.vector(t(cbind(aa,bb)))
}
conv<-isTRUE(extract.mirt(emfit,"converged"))
opt<-list(par=rpar,value=-fun(rpar),convergence=if(conv)0L else 1L,message="Actual mirt EM flag; OptimInfo retained",counts=list(EM_cycles=extract.mirt(emfit,"iterations")))
save(list(par=rpar,value=opt$value,convergence=opt$convergence,actual_mirt_converged=conv,OptimInfo=slot(emfit,"OptimInfo"),seconds=unname(proc.time()[3]-started),API="mirt1.48 documented EM/nloptr/SLSQP, independent cold start, exact physical bounds"),"R_OPTIM_RAW.json")
