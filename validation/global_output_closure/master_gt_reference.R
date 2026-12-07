args<-commandArgs(TRUE);root<-args[1];start<-proc.time();library(jsonlite)
out<-list()
for(case in c("4","9")){
 d<-read.csv(file.path(root,case,"data.csv"));v<-read.csv(file.path(root,case,"variance.csv"))
 names(v$Variance)<-v$source;n<-nrow(d);y<-d$score
 sources<-c("p","r","r:i","p:r","p:i:r");v<-v$Variance[match(sources,v$source)]
 kernels<-lapply(sources,function(term){
  if(term=="p:i:r")return(diag(n))
  parts<-strsplit(term,":",fixed=TRUE)[[1]]
  z<-apply(d[,parts,drop=FALSE],1,paste,collapse=":")
  outer(z,z,"==")*1
 })
 V<-Reduce("+",Map(function(k,s)k*s,kernels,v));IV<-solve(V);one<-rep(1,n)
 P<-IV-tcrossprod(IV%*%one)/as.numeric(t(one)%*%IV%*%one);py<-P%*%y
 ll<--.5*((n-1)*log(2*pi)+as.numeric(determinant(V,logarithm=TRUE)$modulus)+log(as.numeric(t(one)%*%IV%*%one))+as.numeric(t(y)%*%P%*%y))
 g<-sapply(kernels,function(k).5*(sum(diag(P%*%k))-as.numeric(t(py)%*%k%*%py)))
 H<-matrix(0,5,5)
 for(j in 1:5)for(k in 1:5)H[j,k]<-.5*(-sum(diag(P%*%kernels[[j]]%*%P%*%kernels[[k]]))+as.numeric(t(py)%*%(kernels[[j]]%*%P%*%kernels[[k]]+kernels[[k]]%*%P%*%kernels[[j]])%*%py))
 out[[case]]<-list(logLik=ll,gradient=g,Hessian=H,variance=v,CPU_seconds=unname(sum((proc.time()-start)[1:2])))
}
write_json(out,file.path(root,"R_RAW.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
