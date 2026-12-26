# Owner's five probes. No upstream contact. Compare unrounded identities.
suppressPackageStartupMessages({library(irr);library(irrCAC);library(psych);library(gtheory)})
options(digits=16)
versions <- sapply(c("irr","irrCAC","psych","gtheory","lme4"),function(p)packageDescription(p)$Version)
stopifnot(all(versions==c("0.85","1.4","2.4.1","0.1.2","2.1-0")))
set.seed(1)
x <- matrix(sample(1:4,160,TRUE),40)
x[,2] <- x[,1]
observed <- sum(apply(x,1,function(r)sum(table(r)^2)-length(r))) / (ncol(x)-1)
alpha <- 1 - (length(x)-observed)*(length(x)-1)/(length(x)^2-sum(table(x)^2))
k1 <- c(irr=irr::kripp.alpha(t(x))$value,empty=irr::kripp.alpha(cbind(t(x),NA))$value,
        direct=alpha,irrCAC=irrCAC::krippen.alpha.raw(x)$est$coeff.val)
u <- sample(1:12,60,TRUE)
v <- pmin(12,pmax(1,u+sample(-2:2,60,TRUE)))
k2 <- c(raw=irr::kappa2(cbind(u,v),"squared")$value,
        offset=irr::kappa2(cbind(u,v)+10,"squared")$value,
        numeric=1-mean((u-v)^2)/mean(outer(u,v,"-")^2))
y <- cbind(a=c(1,2,3,5,6,8,4,7),b=c(2,4,3,6,9,9,5,9),c=c(1,3,5,5,7,9,6,8))
bounds <- function(unit) {
  z <- irr::icc(y,"twoway","agreement",unit)
  c(z$lbound,z$ubound)
}
s <- bounds("single")
ci <- list(average=bounds("average"),SB=3*s/(1+2*s),psych=unname(unlist(psych::ICC(y,lmer=FALSE)$results[5,7:8])))
T <- rbind(c(1,4,2,1,0),c(2,6,12,9,1),c(0,5,5,7,3),c(0,0,1,6,7),c(0,0,0,1,7))
d <- rowSums(T)-colSums(T)
S <- diag(rowSums(T)+colSums(T))-T-t(T)
sm <- c(irr=unname(irr::stuart.maxwell.mh(T)$statistic),direct=drop(crossprod(d[-5],solve(S[-5,-5],d[-5]))))
D <- expand.grid(p=paste0("P",1:20),i=paste0("L",1:5))
D$score <- rnorm(20)[D$p]+rnorm(5)[D$i]+rnorm(100)
E <- setNames(D,c("Person","Task","score"))
h <- function(frame,o,f) {
  a <- gtheory::gstudy(frame,f)
  gtheory::dstudy(a,colname.objects=o,data=frame,colname.scores="score")$generalizability
}
G <- c(i=h(D,"p",score~(1|p)+(1|i)), Task=h(E,"Person",score~(1|Person)+(1|Task)))
model <- lme4::lmer(score~(1|p)+(1|i),D,REML=TRUE)
stopifnot(model@optinfo$conv$opt==0,!length(model@optinfo$conv$lme4$messages),!lme4::isSingular(model))
a <- as.data.frame(lme4::VarCorr(model))
w <- setNames(a$vcov,a$grp)
G <- c(G,formula=unname(w["p"]/(w["p"]+w["Residual"]/5)),
         squared=unname(w["p"]/(w["p"]+w["Residual"]/25)))
res <- list(runtime=R.version.string,packages=as.list(versions),alpha=as.list(k1),weighted=as.list(k2),
            ICC=ci,Stuart=as.list(sm),G=as.list(G))
print(res)
jsonlite::write_json(res,"upstream.json",digits=16,auto_unbox=TRUE,pretty=TRUE)
