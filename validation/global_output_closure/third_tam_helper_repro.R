# Deterministic mathematical fixture, no participant data, fit or Monte Carlo.
# Pinned TAM legacy R helper; public msq.itemfit uses a separate compiled path.
source("validation/global_output_closure/upstream/TAM_msq_itemfit_R_pinned.R")
N<-3L;TP<-2L;I<-2L;K<-4L
p<-array(0,c(I,TP,K))
p[1,1,]<-c(.45,.30,.20,.05);p[1,2,]<-c(.15,.25,.40,.20)
p[2,1,]<-c(.10,.20,.30,.40);p[2,2,]<-c(.50,.10,.25,.15)
responses<-matrix(c(0,1,1,2,3,0),N,I,byrow=TRUE)
posterior<-matrix(c(.7,.3,.4,.6,.2,.8),N,TP,byrow=TRUE)
probs<-array(0,c(N,K,TP,I));expected<-variance<-kurtosis<-stand<-array(0,c(N,TP,I))
for(i in seq_len(I))for(t in seq_len(TP)){
 q<-p[i,t,];mu<-sum((0:3)*q);v<-sum(((0:3)-mu)^2*q);k<-sum(((0:3)-mu)^4*q)
 for(n in seq_len(N)){
  probs[n,,t,i]<-q;expected[n,t,i]<-mu;variance[n,t,i]<-v;kurtosis[n,t,i]<-k
  stand[n,t,i]<-(responses[n,i]-mu)/sqrt(v)
 }
}
res<-list(probs.categ=probs,expected=expected,variance=variance,stand.resid=stand)
invoke<-function(order){
 r<-lapply(res,function(a)if(length(dim(a))==4)a[,,,order,drop=FALSE]else a[,,order,drop=FALSE])
 msq.itemfit.R(data.frame(fitgroup=1,Outfit=NA,Outfit_t=NA,Infit=NA,Infit_t=NA),
  FF=1,fitindices=c(1,1),fitgroups=1,res=r,post1=posterior,N=N,TP=TP,I=I,K=K,resp=responses[,order,drop=FALSE])
}
forward<-invoke(1:2);reverse<-invoke(2:1)
# Independent definition sums EACH item's fourth central moment before division.
residual_sum<-sum(sapply(seq_len(I),function(i)rowSums(posterior*stand[,,i]^2*variance[,,i])))
variance_sum<-sum(sapply(seq_len(I),function(i)rowSums(posterior*variance[,,i])))
fourth_variance_sum<-sum(sapply(seq_len(I),function(i)rowSums(posterior*(kurtosis[,,i]-variance[,,i]^2))))
infit<-residual_sum/variance_sum
q<-fourth_variance_sum/(variance_sum^2)
correct_t<-(infit^(1/3)-1)*3/sqrt(q)+sqrt(q)/3
gap<-abs(forward$Infit_t-reverse$Infit_t)
point_gap<-abs(forward$Infit-reverse$Infit)
stopifnot(all(is.finite(c(forward$Infit_t,reverse$Infit_t,correct_t))),
 point_gap<=1e-12,abs(forward$Outfit-reverse$Outfit)<=1e-12,
 gap>1e-6,abs(forward$Infit_t-correct_t)>1e-6,abs(reverse$Infit_t-correct_t)>1e-6)
out<-sprintf('{"confirmed":true,"forward_Infit_t":%.17g,"reverse_Infit_t":%.17g,"independent_Infit_t":%.17g,"item_order_gap":%.17g,"point_Infit_gap":%.17g,"scope":"Pinned legacy R helper only; public compiled API not certified affected","new_calibrations":0,"MC":0}',forward$Infit_t,reverse$Infit_t,correct_t,gap,point_gap)
dir.create("validation-output/master/third_upstream",recursive=TRUE,showWarnings=FALSE)
writeLines(out,"validation-output/master/third_upstream/TAM_HELPER_RAW.json")
cat("THIRD_TAM_HELPER_RAW=",out,"\n",sep="")
