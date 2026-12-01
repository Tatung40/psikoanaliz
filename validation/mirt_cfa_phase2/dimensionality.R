# Registered dimensionality evidence (Phase 2 protocol B). Input: complete-case item CSVs (not committed).
args<-commandArgs(TRUE);suppressPackageStartupMessages({library(psych);library(GPArotation);library(jsonlite)})
set.seed(as.integer(20261201031 %% .Machine$integer.max))
res<-list(versions=list(R=R.version.string,psych=as.character(packageVersion('psych')),GPArotation=as.character(packageVersion('GPArotation'))))
for(name in c('M255','Nihai')){
 x<-read.csv(file.path(args[1],paste0(name,'_items.csv')));pc<-polychoric(x)$rho
 pa<-fa.parallel(x,cor='poly',fa='fa',n.iter=20,plot=FALSE)
 k<-pa$nfact;rec<-list(N=nrow(x),items=names(x),pa_nfact=k,pa_ncomp=pa$ncomp,fa_values=pa$fa.values,fa_sim=pa$fa.sim,polychoric=pc)
 steps<-list()
 repeat{
  if(k<1)break
  f<-fa(pc,nfactors=k,n.obs=nrow(x),fm='minres',rotate=if(k>1)'oblimin' else 'none')
  L<-unclass(f$loadings);assign<-rep(NA_integer_,nrow(L))
  for(i in seq_len(nrow(L))){a<-abs(L[i,]);o<-order(a,decreasing=TRUE);if(a[o[1]]>=.30 && (length(a)==1 || a[o[2]]<.30))assign[i]<-o[1]}
  counts<-tabulate(assign[!is.na(assign)],k)
  steps[[length(steps)+1]]<-list(k=k,loadings=L,phi=if(k>1)f$Phi else NULL,assign=assign,counts=counts)
  if(all(counts>=3))break
  k<-k-1
 }
 rec$rule_steps<-steps;rec$final_k<-k;res[[name]]<-rec
}
write_json(res,file.path(args[1],'dimensionality.json'),auto_unbox=TRUE,pretty=TRUE,digits=NA)
