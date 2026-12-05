args<-commandArgs(TRUE);d<-args[1];dir.create(d,recursive=TRUE,showWarnings=FALSE)
suppressPackageStartupMessages({library(equate);library(kequate);library(equateIRT);library(jsonlite)})
stopifnot(as.character(packageVersion("equate"))=="2.0.9",as.character(packageVersion("kequate"))=="1.6.4",as.character(packageVersion("equateIRT"))=="2.5.2")
save<-function(x,n)write_json(x,file.path(d,n),digits=NA,auto_unbox=TRUE,matrix="rowmajor",na="null")
save(list(R=R.version.string,equate=as.character(packageVersion("equate")),kequate=as.character(packageVersion("kequate")),equateIRT=as.character(packageVersion("equateIRT"))),"VERSIONS.json")
writeLines(capture.output(print(equate:::sglse)),file.path(d,"SG_LSE_SOURCE.txt"))
writeLines(capture.output(print(equateIRT::modIRT)),file.path(d,"MODIRT_SOURCE.txt"))
writeLines(capture.output(print(equateIRT:::import.mirt)),file.path(d,"IMPORT_MIRT_SOURCE.txt"))
save(list(sglse=as.character(body(equate:::sglse)),modIRT_formals=names(formals(modIRT)),direc_formals=names(formals(direc)),supported_mirt_import=c("Rasch","2PL","3PL"),rejected_mirt_import=c("GRM","GPCM","PCM"),linking_prerequisite="Existing equating fixtures have coefficients only, not matched calibrated response data/free masks/joint ML covariance; no valid modIRT(var=) input yet. No diagonal/MAP/cross-form placeholder supplied."),"LINK_API.json")
P<-outer(0:7,0:7,function(i,j)2+(3*i+5*j+i*j)%%7);PP<-outer(0:7,0:3,function(i,j)2+(i+3*j+i*j)%%7);QQ<-outer(0:7,0:3,function(i,j)3+(2*i+j+2*i*j)%%7)
fx<-2+(0:7*3+1)%%7;fy<-3+(0:7*5+2)%%9
X<-freqtab(rep(0:7,fx),scales=0:7);Y<-freqtab(rep(0:7,fy),scales=0:7)
# freqtab on explicit paired public synthetic scores, not a transpose assumption.
sg<-data.frame(x=rep(rep(0:7,8),as.vector(P)),y=rep(rep(0:7,each=8),as.vector(P)))
XY<-freqtab(sg,scales=list(0:7,0:7))
for(name in c("SG_linear","SG_equipercentile","EG_equipercentile"))tryCatch({
 paired<-substr(name,1,2)=="SG";type<-if(name=="SG_linear")"linear"else"equipercentile";set.seed(2026120501)
 bt<-if(paired)equate::bootstrap(XY,reps=64,args=list(z=list(type=type,boot=FALSE)),eqs=TRUE)else equate::bootstrap(X,Y,reps=64,args=list(z=list(type=type,boot=FALSE)),eqs=TRUE)
 # Replay ONLY the documented sampler's identical RNG stream to retain each actual frequency draw.
 set.seed(2026120501);draws<-lapply(1:64,function(k)if(paired)list(x=unclass(equate:::sample.freqtab(XY,sum(XY))))else list(x=as.numeric(equate:::sample.freqtab(X,sum(X))),y=as.numeric(equate:::sample.freqtab(Y,sum(Y)))))
 save(list(name=name,design=if(paired)"SG"else"EG",type=type,reps=64,seed=2026120501,fx=fx,fy=fy,P=P,draws=draws,point_draws=bt$eqs,SEE=bt$se,API="equate::bootstrap.freqtab; exact native sample.freqtab stream",seconds=0),paste0(name,".json"))
},error=function(e)save(list(error=conditionMessage(e)),paste0(name,".json")))
# Positive full-saturated multinomial DM reproduces empirical joint probabilities, with within-group covariance.
DM<-function(P)diag(length(P))[,-1,drop=FALSE]
for(name in c("kernel_SG","kernel_NEAT"))tryCatch({
 started<-proc.time()[3]
 if(name=="kernel_SG"){
  ob<-kequate("SG",0:7,0:7,P/sum(P),DM=DM(P),N=sum(P),smoothed=TRUE,kernel="gaussian")
 }else{
  ob<-kequate("NEAT_CE",0:7,0:7,0:3,PP/sum(PP),QQ/sum(QQ),DMP=DM(PP),DMQ=DM(QQ),N=sum(PP),M=sum(QQ),smoothed=TRUE,kernel="gaussian")
 }
 z<-getEquating(ob);see<-getSee(ob);hh<-as.list(getH(ob));eAx<-NULL
 if(name=="kernel_NEAT"){
  rp<-rowSums(PP)/sum(PP);tp<-colSums(PP)/sum(PP);xx<-0:7;aa<-0:3
  mx<-sum(xx*rp);ma<-sum(aa*tp);vx<-sum(PP)/(sum(PP)-1)*sum(rp*(xx-mx)^2);va<-sum(PP)/(sum(PP)-1)*sum(tp*(aa-ma)^2)
  cx<-kequate:::cdf(rp,hh$hxP,mx,vx,"gaussian",1,.5)
  eAx<-kequate:::eqinvCE(cx,tp,xx,aa,va,ma,hh$haP,"gaussian",1,.5)
 }
 stopifnot(length(see)==8,all(is.finite(see)))
 save(list(name=name,P=if(name=="kernel_SG")P else PP,Q=if(name=="kernel_SG")NULL else QQ,h=hh,eAx=eAx,point=z$eqYx,SEE=see,seconds=unname(proc.time()[3]-started),smoothing="full saturated multinomial design; same empirical proportions; bandwidth conditional",API="kequate1.6.4::kequate/getSee/getEquating/getH"),paste0(name,".json"))
},error=function(e)save(list(error=conditionMessage(e)),paste0(name,".json")))
