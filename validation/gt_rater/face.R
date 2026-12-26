# Independent dense physical REML calculation at saved points. No optimization.
library(jsonlite)
stopifnot(packageVersion("lme4") == "2.1-0")
ans <- list()
for (j in 0:3) {
  d <- read.csv(sprintf("g%d.csv",j))
  a <- read_json(sprintf("g%d.json",j),simplifyVector=TRUE)
  n <- nrow(d)
  v <- unlist(a$variance)
  K <- lapply(strsplit(names(v),":",fixed=TRUE),function(cols) {
    z <- interaction(d[cols],drop=TRUE)
    outer(as.integer(z),as.integer(z),"==")*1
  })
  V <- Reduce("+",Map("*",v,K))
  inv <- chol2inv(chol(V))
  P <- inv - tcrossprod(rowSums(inv))/sum(inv)
  u <- drop(P %*% d$score)
  ll <- -.5*((n-1)*log(2*pi)+2*sum(log(diag(chol(V))))+log(sum(inv))+sum(d$score*u))
  vk <- sum(v/vapply(K,function(k)n/sum(k[1,]),0))
  spread <- 1/sum(inv)
  delta <- abs(ll-a$logLik)
  stopifnot(delta<1e-6,abs(vk-spread)<1e-10)
  if (j==3) {
    # Fixed intercept-only GLS variance on the regular design.
    fit <- lme4::lmer(score~1+(1|p)+(1|r), d, REML=TRUE,
                     control=lme4::lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=100000)))
    stopifnot(fit@optinfo$conv$opt==0,!length(fit@optinfo$conv$lme4$messages), !lme4::isSingular(fit))
    vc <- as.data.frame(lme4::VarCorr(fit))
    check <- sum(vc$vcov/c(p=25,r=3,Residual=75)[vc$grp])
    stopifnot(abs(check-as.numeric(vcov(fit)[1,1]))<1e-10)
    y <- matrix(d$score,ncol=3,byrow=TRUE)
    icc <- function(unit,type) irr::icc(y,"twoway",type,unit)$value
    refs <- c(icc("single","consistency"),icc("single","agreement"),
              icc("average","consistency"),icc("average","agreement"))
    ans[[j+1]] <- list(ll_gap=delta,variance=spread,icc=refs,mean_error=abs(check-as.numeric(vcov(fit)[1,1])))
    next
  }
  stopifnot(isTRUE(a$audit$passed),abs(a$mean_variance-spread)<1e-10)
  scale2 <- mean((d$score-mean(d$score))^2)
  grad <- vapply(K,function(k).5*sum(k*(tcrossprod(u)-P))*scale2,0)
  free <- which(v>0)
  B <- lapply(K[free],function(k)P%*%k)
  W <- sapply(K[free],function(k)k%*%u)
  H <- (crossprod(W,P%*%W)-.5*sapply(B,function(b)sapply(B,function(c)sum(b*t(c)))))*scale2^2
  ev <- eigen(H,symmetric=TRUE,only.values=TRUE)$values
  kkt <- max(abs(grad[free]))/n
  stopifnot(all(grad[-free]<0),kkt<=1e-5,min(ev)>0,max(ev)/min(ev)<=1e8)
  err <- max(abs(c(grad[-free]-a$audit$boundary_scores,min(ev)-a$audit$free_Hessian_min,
                    max(ev)/min(ev)-a$audit$free_Hessian_condition)))
  stopifnot(err<1e-8)
  ans[[j+1]] <- list(ll_gap=delta,derivative_gap=err,kkt=kkt,mean_error=abs(a$mean_variance-spread))
  if (j==0) {
    ms <- summary(aov(score~factor(p),d))[[1]]$"Mean Sq"
    ans[[1]]$oneway <- c((ms[1]-ms[2])/5,0,ms[2])
    stopifnot(max(abs(v-ans[[1]]$oneway))<1e-5)
  }
}
write_json(ans,"dense.json",digits=16,auto_unbox=TRUE,pretty=TRUE)
