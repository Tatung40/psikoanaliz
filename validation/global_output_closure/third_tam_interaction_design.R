# Pure documented design API: no fit, scoring, response-person data or Monte Carlo.
suppressPackageStartupMessages({library(TAM);library(jsonlite)})
stopifnot(packageVersion("TAM")==numeric_version("4.3-25"))
start<-proc.time();out<-list()
resp<-matrix(rep(0:3,12),nrow=12,ncol=4);colnames(resp)<-paste0("I",1:4)
facets<-data.frame(rater=factor(rep(paste0("R",1:3),each=4)))
for(kind in c("base","interaction")){
 f<-if(kind=="base")~item+rater+step else ~item+rater+item:rater+step
 z<-TAM::designMatrices.mfr(resp,formulaA=f,facets=facets,constraint="items",ndim=1,Q=matrix(1,4,1),progress=FALSE)
 A<-z$A$A.3d.0;B<-z$B$B.3d.0;F<-matrix(aperm(sweep(A,c(1,3),A[,1,],"-"),c(1,2,3)),ncol=dim(A)[3])
 out[[kind]]<-list(dim=dim(A),columns=dimnames(A)[[3]],A=unname(A),B=unname(B),A_flat=unname(z$A$A.flat),
  X=z$X$X,xsi_constraints=z$xsi.constr,
  rank_A=qr(F)$rank,rank_with_mean=qr(cbind(F,as.numeric(B)))$rank,
  new_calibrations=0,API="TAM4.3-25::designMatrices.mfr constraint=items")
}
result<-list(schema=1,records=out,CPU_seconds=unname(sum((proc.time()-start)[1:2])),new_fits=0,new_scores=0,MC=0)
write_json(result,"TAM_INTERACTION_DESIGN_RAW.json",digits=NA,auto_unbox=TRUE,matrix="rowmajor",dataframe="rows")
cat("THIRD_TAM_DESIGN_RAW=",toJSON(result,digits=NA,auto_unbox=TRUE,matrix="rowmajor",dataframe="rows"),"\n",sep="")
