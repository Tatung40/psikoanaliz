library(lavaan)
z=read.csv("main/tests/data/test11.csv")[,1:4]
for(k in -2:2){
 s=10^k
 m=as.data.frame(lavaanify("a=~V1+V2+V3+V4",auto=TRUE,std.lv=TRUE,meanstructure=TRUE,int.ov.free=TRUE))
 m$lower=-Inf
 m$lower[m$op=="~~" & m$lhs!="a"]=.005*s^2
 a=cfa(m,z*s,std.lv=TRUE,meanstructure=TRUE,estimator="ML",likelihood="normal")
 print(c(k=k,converged=lavInspect(a,"converged"),admissible=lavInspect(a,"post.check"),LL=as.numeric(logLik(a)),err=min(diag(inspect(a,"est")$theta))/s^2))
 if(lavInspect(a,"converged") && lavInspect(a,"post.check"))
   write.table(c(logLik(a),as.vector(fitted(a)$cov)/s^2),paste0("scale",k),row.names=FALSE,col.names=FALSE)
}
