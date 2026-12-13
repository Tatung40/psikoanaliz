# Independent dense error-contrast REML, base R only. No Python estimates.
mode <- commandArgs(TRUE)[1]
d <- read.csv("validation/gtheory_advanced/examples/multivariate.csv")
mask <- read.csv("validation/gtheory_advanced/examples/reml_1.csv")
use <- paste(d$Person,d$Item) %in% paste(mask$Person,mask$Item)
if(mode=="coordinate") use <- use | d$Dimension=="A"
d <- d[use,]
X <- model.matrix(~0+factor(Dimension), d)
Q <- qr.Q(qr(X),complete=TRUE)[,-(1:2)]
y <- drop(crossprod(Q,d$Score))
H <- list(outer(d$Person,d$Person,"=="),outer(d$Item,d$Item,"=="),outer(d$Person,d$Person,"==") & outer(d$Item,d$Item,"=="))
basis <- list(diag(c(1,0)),matrix(c(0,1,1,0),2),diag(c(0,1)))
D <- list()
for(h in H) for(b in basis) D[[length(D)+1]] <- crossprod(Q,(h*(X%*%b%*%t(X)))%*%Q)
stopifnot(qr(sapply(D,as.vector))$rank==9L)
calc <- function(v){
 V <- Reduce("+",Map(function(M,s) M*s,D,v))
 L <- chol(V)
 W <- chol2inv(L)
 u <- drop(W%*%y)
 value <- sum(log(diag(L)))+.5*(sum(y*u)+length(y)*log(2*pi)+sum(log(colSums(X))))
 grad <- vapply(D,function(A) sum(A*(W-tcrossprod(u)))/2,0.)
 B <- sapply(D,function(A) drop(A%*%u))
 T <- lapply(D,function(A) W%*%A)
 K <- sapply(T,function(A) vapply(T,function(F)sum(A*t(F)),0.))
 list(value=value,g=grad,Fisher=.5*K,J=crossprod(B,W%*%B)-.5*K)
}
# Solve the nine dense likelihood equations locally by Newton.
start <- proc.time()[1:2]
v <- c(38,20,30,7,5.7,7,.13,0,.13)
for(it in 1:30){
 r <- calc(v)
 if(max(abs(r$g))<1e-11)break
 # Globalize with Fisher scoring and retain the observed Newton step near the root.
 info <- if(max(abs(r$g)) < .01 && min(eigen(r$J,symmetric=TRUE)$values)>0) r$J else r$Fisher
 step <- solve(info,r$g)
 for(h in 0:32){
   trial <- v-2^(-h)*step
   a <- trial[c(1,4,7)]; b <- trial[c(2,5,8)]; cdiag <- trial[c(3,6,9)]
   if(any(a<=0 | a*cdiag<=b^2))next
   cand <- calc(trial)
   if(cand$value <= r$value-1e-4*2^(-h)*sum(step*r$g) ||
      (max(abs(r$g))<.01 && max(abs(cand$g)) < max(abs(r$g))))break
 }
 stopifnot(h<32)
 v <- trial
}
r <- calc(v)
stopifnot(max(abs(r$g))<1e-9,min(eigen(r$J,symmetric=TRUE)$values)>0)
expand <- function(v) unlist(lapply(c(1,4,7),function(i)v[i+c(0,1,1,2)]))
stopifnot(all(sapply(split(expand(v),rep(1:3,each=4)),function(x) min(eigen(matrix(x,2),symmetric=TRUE)$values)>0)))
cat("R_DENSE",mode,R.version.string,it,max(abs(r$g)),sum(proc.time()[1:2]-start),"CPU seconds\n")
emit <- function(v){
 r <- calc(v)
 c(r$value,expand(r$g/rep(c(1,2,1),3)))
}
options(digits=17)
writeLines(sprintf("%.17g",expand(v)),"/tmp/fit.txt")
writeLines(sapply(list(v,c(4,2,1,0,0,0,2,.2,1)),function(z) paste(sprintf("%.17g",emit(z)),collapse=" ")),"/tmp/ref.txt")
