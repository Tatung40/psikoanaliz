# Independent base R. No parameter estimates are fitted to the challenge cases.
# Optional arguments are (binary matrix, physical a,b,c,d, Python logLik),
# no CSV headers. See REMEDIATION.md.
s <- 2^-30
for (t in c(6, 6+2^-25, 5.99995, 5.99)) {
  b <- -2*s*t
  score <- function(x) -6*s*expm1(2*s*x+b)/(1+exp(s*x-6)+exp(2*s*x+b))
  stopifnot(score(t)==0,sign(score(6))==sign(t-6),
            sign(score(6-1e-4))==sign(t-(6-1e-4)))
  cat(sprintf("NRM %.17g wall %.12g\n",t,score(6)))
}
# GH symmetry gives marginal correct probability d/2 at a=1, b=c=0.
N <- 4e6
ll <- function(d) log(d/2)+(N-1)*log1p(-d/2)
g <- function(d) (1-N*d/2)/(N*d*(1-d/2))
root <- uniroot(g,c(.Machine$double.eps,1),tol=.Machine$double.eps)$root
stopifnot(abs(root-2/N)<1e-15, ll(root)>ll(1e-6), g(1e-6)<0)
cat(sprintf("4PL d %.16g gain %.12g\n",root,ll(root)-ll(1e-6)))
args <- commandArgs(TRUE)
if(length(args)){
  X <- as.matrix(read.csv(args[1],header=FALSE))
  P <- as.matrix(read.csv(args[2],header=FALSE))
  J <- ncol(X)
  lo <- c(.1,-6,0,0)
  hi <- c(5,6,.5,1)
  stopifnot(nrow(P)==J,ncol(P)==4,all(P[,3]<P[,4]),all(t(P)>=lo),all(t(P)<=hi))
  # Golub-Welsch, standard normal. Differentiate the probability, not the chart.
  H <- matrix(0,41,41)
  i <- 1:40
  H[cbind(i,i+1)] <- H[cbind(i+1,i)] <- sqrt(i)
  E <- eigen(H,symmetric=TRUE)
  z <- outer(E$values,P[,2],"-")
  S <- plogis(sweep(z,2,P[,1],"*"))
  Q <- sweep(sweep(S,2,P[,4]-P[,3],"*"),2,P[,3],"+")
  W <- exp(X%*%t(log(Q))+(1-X)%*%t(log1p(-Q)))
  W <- sweep(W,2,E$vectors[1,]^2,"*")
  L <- sum(log(rowSums(W)))
  W <- W/rowSums(W)
  D <- crossprod(W,X)/Q-crossprod(W,1-X)/(1-Q)
  G <- sweep(D*S*(1-S),2,P[,4]-P[,3],"*")
  score <- cbind(colSums(G*z),-colSums(G)*P[,1],colSums(D*(1-S)),colSums(D*S))
  active <- (t(P)==lo & t(score)<0) | (t(P)==hi & t(score)>0)
  kkt <- max(abs(t(score)[!active]))/nrow(X)
  cat(sprintf("4PL logLik %.16g gap %.4g physical KKT/person %.10g\n",L,abs(L-as.numeric(args[3])),kkt))
  stopifnot(abs(L-as.numeric(args[3]))<1e-8,kkt<=1e-5)
}
