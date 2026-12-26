# GH61 complete NRM under retained native parameters. No p-values.
library(jsonlite)
d <- "validation-output/poly-recovery/5"
r <- read_json(file.path(d,"native.json"), simplifyVector=TRUE)
stopifnot(r$passed, as.character(getRversion())=="4.6.1",as.character(packageVersion("mirt"))=="1.48")
x <- as.matrix(read.csv(file.path(d,"x.csv")))
counts <- tabulate(1+x%*%4^(0:7),4^8)
items <- lapply(1:8,function(j){
  z <- exp(outer(r$z,r$parameters$slopes[j,])+rep(r$parameters$intercepts[j,],each=61))
  z/rowSums(z)
})
A <- matrix(0,72,72)
s <- mu <- numeric(72)
mass <- 0
for(first in seq(1,4^8,by=2048)){
  ix <- first:(first+2047)
  y <- outer(ix-1,4^(0:7),"%/%")%%4+1
  v <- matrix(r$w,61,length(ix))
  for(j in 1:8) v <- v*items[[j]][,y[,j]]
  den <- colSums(v)
  G <- do.call(cbind,lapply(0:2,function(h){
    weights <- t(v*r$z^h)/den
    do.call(cbind,lapply(1:8,function(j)
       outer(y[,j],2:4,"==")*rowSums(weights)-weights%*%items[[j]][,2:4]))
  }))
  mass <- mass+sum(den)
  A <- A+crossprod(G,G*den)
  mu <- mu+drop(crossprod(G,den))
  s <- s+drop(crossprod(G,counts[ix]))
}
n <- 1:48
g <- 49:72
P <- A[g,n]%*%chol2inv(chol(A[n,n]))
V <- A[g,g]-P%*%A[n,g]
z <- drop(s[g]-P%*%s[n])
T <- sapply(0:7,function(k){
  b <- 3*k+1:3
  sum(backsolve(chol(V[b,b]),z[b],transpose=TRUE)^2)/nrow(x)
})
e <- c(eigen(A,symmetric=TRUE)$values,eigen(V,symmetric=TRUE)$values)
err <- max(abs(T-read_json(file.path(d,"expected.json"),simplifyVector=TRUE)$statistic))
write_json(list(statistic=T,maximum=err,minimum=min(e),mass=mass,mean=max(abs(mu)),
           condition_upper=max(e)/min(e)),file.path(d,"expectedR.json"),digits=NA,auto_unbox=TRUE)
stopifnot(min(e)>0,max(e)/min(e)<=1e8,err<=1e-8,abs(mass-1)<1e-10,max(abs(mu))<1e-10)
