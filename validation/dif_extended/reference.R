# Independent public R estimators. No installation or network access here.
stopifnot(as.character(getRversion())=="4.6.1", as.character(packageVersion("MASS"))=="7.3.65")
binary <- read.csv("tests/fixtures/irt_b10/data_dif2pl_mixed.csv")
ordinal <- read.csv("validation/dif_classical_r/ordinal_dif078.csv")
# Gauss-Hermite rule for a standard normal via the Jacobi matrix.
gh <- matrix(0,41,41)
gh[cbind(1:40,2:41)] <- sqrt(1:40)
eig <- eigen(gh+t(gh),symmetric=TRUE)
marginal <- function(y,z,d){
    j <- ncol(y)
    nll <- function(b){
        mu <- drop(z %*% b[j+seq_len(ncol(z))])
        offset <- if(d) drop(z[,seq_len(d),drop=FALSE] %*% tail(b,d)) else rep(0,nrow(y))
        # Conditional joint response probability using Rasch sufficient totals.
        eta <- outer(mu,eig$values,"+")
        lp <- rowSums(y)*eta + drop(y %*% b[1:j]) + y[,j]*offset
        for(i in 1:j) lp <- lp + plogis(-eta-b[i]-(if(i==j) offset else 0),log.p=TRUE)
        -sum(log(drop(exp(lp) %*% (eig$vectors[1,]^2))))
    }
    b <- rep(0,j+ncol(z)+d)
    fit <- optim(b,nll,method="BFGS",control=list(ndeps=rep(1e-5,length(b)),reltol=1e-13,maxit=300))
    stopifnot(fit$convergence==0, is.finite(fit$value))
    -fit$value
}
one <- function(data,ord,adjust){
    ymat <- as.matrix(data[,2:5])
    y <- ymat[,4]
    n <- length(y)
    index <- seq_len(n)-1
    g <- factor(index%%3)
    s <- rowSums(ymat[,1:3])
    x <- if(adjust) data.frame(s=s,u=index%%5,v=index%%7) else data.frame(s=s)
    fit <- function(f){
        if(ord) MASS::polr(f,data=x,method="logistic",control=list(reltol=1e-13,maxit=500))
        else glm(f,data=x,family=binomial(),control=glm.control(epsilon=1e-12))
    }
    x$y <- if(ord) ordered(y) else y
    x$g <- g
    base <- if(adjust) y~s+u+v else y~s
    models <- lapply(list(base,update(base,.~.+g),update(base,.~.+g+s:g)),fit)
    stopifnot(all(vapply(models,function(m) if(ord) m$convergence==0 else m$converged,logical(1))))
    ll <- vapply(models,function(m) as.numeric(logLik(m)),numeric(1))
    null <- sum(table(y)*log(prop.table(table(y))))
    r2 <- (1-exp(2*(null-ll)/n))/(1-exp(2*null/n))
    stat <- 2*c(diff(ll),ll[3]-ll[1])
    delta <- c(diff(r2),r2[3]-r2[1])
    df <- c(2,2,4)
    if(!adjust){
        keep <- ave(y,s,FUN=length)>1
        mh <- mantelhaen.test(table(g[keep],y[keep],s[keep]),correct=FALSE)
        stat <- c(unname(mh$statistic),stat)
        df <- c(unname(mh$parameter),df)
        delta <- c(NA,delta)
    }
    if(!ord){
        z <- if(adjust) model.matrix(~g+u+v,x)[,-1] else model.matrix(~g,x)[,-1]
        if(adjust) z[,3:4] <- scale(z[,3:4])
        stat <- c(stat,2*(marginal(ymat,z,2)-marginal(ymat,z,0)))
        df <- c(df,2)
        delta <- c(delta,NA)
    }
    p <- pchisq(stat,df,lower.tail=FALSE)
    data.frame(statistic=stat,df=df,delta_R2=delta,p=p,holm=p.adjust(p,"holm"))
}
write.csv(rbind(one(binary,FALSE,FALSE),one(binary,FALSE,TRUE),
                one(ordinal,TRUE,FALSE),one(ordinal,TRUE,TRUE)),"reference.csv",row.names=FALSE)
print(sessionInfo())
