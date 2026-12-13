# Independent long-format incidence, QR contrasts and reverse triangular factors.
a <- as.matrix(read.csv("scores.csv",header=FALSE))
d <- max(a[,3])+1
n <- nrow(a)
X <- model.matrix(~0+factor(a[,3]))
Q <- qr.Q(qr(X),complete=TRUE)[,-seq_len(d)]
z <- drop(crossprod(Q,a[,4]))
H <- list(outer(a[,1],a[,1],"=="),outer(a[,2],a[,2],"=="))
H[[3]] <- H[[1]] & H[[2]]
ij <- which(upper.tri(diag(d),diag=TRUE),arr.ind=TRUE)
b <- nrow(ij)
cols <- list()
for(h in H)for(i in seq_len(b)){
 M <- matrix(0,d,d)
 M[ij[i,1],ij[i,2]] <- M[ij[i,2],ij[i,1]] <- 1
 cols[[length(cols)+1]] <- as.vector(crossprod(Q,(h*(X%*%M%*%t(X)))%*%Q))
}
D <- do.call(cbind,cols)
stopifnot(qr(D)$rank==3*b)
cc <- .5*(sum(log(colSums(X)))+length(z)*log(2*pi))
upper <- function(x){
 L <- matrix(0,d,d)
 L[ij] <- x
 L
}
calc <- function(x){
 A <- lapply(split(x,rep(1:3,each=b)),upper)
 C <- lapply(A,tcrossprod)
 V <- matrix(D%*%unlist(lapply(C,function(m)m[ij])),length(z))
 L <- chol(V)
 W <- chol2inv(L)
 u <- drop(W%*%z)
 val <- sum(log(diag(L)))+.5*sum(u*z)+cc
 deriv <- split(drop(.5*crossprod(D,as.vector(W-tcrossprod(u)))),rep(1:3,each=b))
 G <- lapply(deriv,function(x){m<-upper(x);(m+t(m))/2})
 g <- unlist(Map(function(m,l)(2*m%*%l)[ij],G,A))
 list(value=val,gradient=unname(g),C=C,G=G)
}
fn <- function(x)calc(x)$value
gr <- function(x)calc(x)$gradient
initial <- rep((diag(d)*1.1)[ij],3)
res <- nlminb(initial,fn,gradient=gr,control=list(rel.tol=1e-13,iter.max=300,eval.max=600))
x <- res$par
for(it in 1:15){
 r <- calc(x)
 h <- optimHess(x,fn,gr,control=list(ndeps=rep(1e-5,length(x))))
 stopifnot(min(eigen(h,symmetric=TRUE)$values)>0)
 if(max(abs(r$gradient))<1e-11)break
 x <- x-solve(h,r$gradient)
}
r <- calc(x)
stopifnot(max(abs(r$gradient))<1e-9)
for(k in 1:3){
 G <- r$G[[k]]
 M <- r$C[[k]]
 stopifnot(min(eigen(G,symmetric=TRUE)$values)>=-1e-10,max(abs(G%*%M))<=1e-10)
}
cat("R_DENSE",commandArgs(TRUE)[1],R.version.string,"initial",res$convergence,"Newton checks",it,"score",max(abs(r$gradient)),"\n")
writeLines(sprintf("%.17g",c(r$value,unlist(r$C),unlist(r$G))),"reference.txt")
