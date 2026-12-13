# R receives only observed event labels and scores. No Python estimates or active sets.
case <- commandArgs(TRUE)[1]
a <- as.matrix(read.csv("/tmp/observed.csv",header=FALSE))
p <- ncol(a)-2L
n <- nrow(a)
y <- as.vector(t(a[,p+1:2]))
X <- kronecker(rep(1,n),diag(2))
Q <- qr.Q(qr(X),complete=TRUE)[,-(1:2)]
z <- drop(crossprod(Q,y))
bases <- list(diag(c(1,0)),matrix(c(0,1,1,0),2),diag(c(0,1)))
cols <- list()
for(j in seq_len(p)){
 Z <- model.matrix(~0+factor(a[,j]))
 H <- tcrossprod(Z)
 for(b in bases) cols[[length(cols)+1]] <- as.vector(crossprod(Q,kronecker(H,b)%*%Q))
}
D <- do.call(cbind,cols)
stopifnot(qr(D)$rank==3*p)
calc <- function(x){
 # Use reverse triangular factors, different from Python.
 t <- matrix(x,3)
 a <- t[1,]; b <- t[2,]; c <- t[3,]
 coords <- as.vector(rbind(a*a+b*b,b*c,c*c))
 V <- matrix(D%*%coords,length(z))
 L <- chol(V)
 W <- chol2inv(L)
 u <- drop(W%*%z)
 val <- sum(log(diag(L)))+.5*(sum(u*z)+length(z)*log(2*pi)+2*log(n))
 G <- matrix(.5*crossprod(D,as.vector(W-tcrossprod(u))),3)
 g <- as.vector(rbind(2*a*G[1,],2*b*G[1,]+c*G[2,],b*G[2,]+2*c*G[3,]))
 list(value=val,gradient=g,components=as.vector(rbind(a*a+b*b,b*c,b*c,c*c)),G=G)
}
start <- proc.time()
fn <- function(x)calc(x)$value
gr <- function(x)calc(x)$gradient
res <- nlminb(rep(c(1.2,.1,.9),p),fn,gradient=gr,control=list(rel.tol=1e-13,iter.max=200,eval.max=500))
x <- res$par
for(i in 1:12){
 r <- calc(x)
 h <- optimHess(x,fn,gr,control=list(ndeps=rep(1e-5,length(x))))
 stopifnot(min(eigen(h,symmetric=TRUE)$values)>0)
 if(max(abs(r$gradient))<1e-11)break
 x <- x-solve(h,r$gradient)
}
r <- calc(x)
stopifnot(max(abs(r$gradient))<1e-9)
for(j in seq_len(p)){
 M <- matrix(r$components[(j-1)*4+1:4],2)
 G <- matrix(r$G[c(1,2,2,3),j]/c(1,2,2,1),2)
 stopifnot(min(eigen(G,symmetric=TRUE)$values)>=-1e-10,max(abs(G%*%M))<=1e-10)
}
cat("R_DENSE",case,R.version.string,"nlminb code",res$convergence,"Newton checks",i,"score",max(abs(r$gradient)),"seconds",(proc.time()-start)[3],"\n")
writeLines(sprintf("%.17g",c(r$value,r$components)),"/tmp/dense.txt")
