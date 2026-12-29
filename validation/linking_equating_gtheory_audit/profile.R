# ML profile limits: dense base R, direct lme4 and the application. Usage: Rscript profile.R data.csv p,i limits.json
# limits.json: {"0.95": [[lower, upper, ML], ...]} from core.gtheory.analyze(..., profile=True), effects in the given order, residual last
a <- commandArgs(TRUE); d <- read.csv(a[1]); terms <- strsplit(a[2],",")[[1]]; y <- d$score; n <- length(y)
Z <- lapply(terms,function(t){f<-interaction(d[strsplit(t,":")[[1]]],drop=TRUE); tcrossprod(outer(f,levels(f),"==")*1)}); Z$e <- diag(n); q <- length(Z)
dev <- function(v){ V <- Reduce(`+`,Map(`*`,v,Z)); L <- tryCatch(chol(V),error=function(e)NULL); if(is.null(L)) return(1e10); u <- backsolve(L,cbind(y,1),transpose=TRUE); b <- sum(u[,1]*u[,2])/sum(u[,2]^2); 2*sum(log(diag(L)))+sum((u[,1]-b*u[,2])^2)+n*log(2*pi) }
o <- optim(rep(log(var(y)/q),q),function(l)dev(exp(l)),method="BFGS",control=list(reltol=1e-15,maxit=500)); o <- optim(o$par,function(l)dev(exp(l)),method="BFGS",control=list(reltol=1e-16,maxit=500)); best <- o$value; ml <- exp(o$par)
prof <- function(k,s,st){ f <- function(l){v<-numeric(q);v[k]<-s;v[-k]<-exp(l);dev(v)}; r <- if(q==2) optimize(f,st+c(-4,4),tol=1e-10) else {z<-optim(st,f,method="BFGS",control=list(reltol=1e-15));list(minimum=z$par,objective=z$value)}; r }
app <- jsonlite::fromJSON(a[3]); worst <- 0
fit <- suppressMessages(lme4::lmer(as.formula(paste("score~1+",paste0("(1|",terms,")",collapse="+"))),d,REML=TRUE)); mlfit <- lme4::refitML(fit); pr <- suppressWarnings(profile(mlfit,signames=FALSE,maxpts=200,delta.cutoff=1/16))
for (lv in names(app)) { p <- as.numeric(lv); cut <- qchisq(p,1); lm <- suppressWarnings(confint(pr,level=p))^2
 for (k in 1:q) { g <- function(ls) prof(k,exp(ls),log(ml[-k]))$objective-best-cut
  lo <- tryCatch(exp(uniroot(g,c(log(ml[k])-6,log(ml[k])),tol=1e-9)$root),error=function(e)NA); hi <- exp(uniroot(g,c(log(ml[k]),log(ml[k])+4),tol=1e-9)$root)
  nm <- if(k==q)"sigma" else grep(paste0("[|]",terms[k],"$"),rownames(lm),value=TRUE); A <- app[[lv]][k,]
  cat(sprintf("%s %-9s base R [%.6f, %.6f] lme4 [%.6f, %.6f] application [%s, %s] ML %.6f/%s\n",lv,c(terms,"residual")[k],lo,hi,lm[nm,1],lm[nm,2],format(A[1],digits=8),format(A[2],digits=8),ml[k],format(A[3],digits=8))) } }
