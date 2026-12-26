# Same-item comparisons only, independent of the cold-start reference fits.
stopifnot(getRversion()=="4.6.1",packageVersion("mirt")=="1.48")
src <- readLines("validation/irt_recovery/verify.R",encoding="UTF-8")
at <- function(s) { i <- grep(s,src,fixed=TRUE);stopifnot(length(i)==1L);i }
eval(parse(text=src[seq_len(at("for(n in if")-1L)]))
# Independent binary WLE calculation. Enumerate all grid peaks and endpoints
# of the bounded objective. No dependence on the Python root for bracketing.
binary_peak <- function(P,x,show) {
    y <- x
    y[is.na(x)] <- 0
    O <- 1*(!is.na(x))
    l <- function(t,y,O) {
        a <- P[1,]; b <- P[2,]; c <- P[3,]
        z <- sweep(outer(t,b,"-"),2,a,"*")
        F <- plogis(z); G <- plogis(-z); C <- rep(c,each=length(t))
        p <- C+(1-C)*F; q <- (1-C)*G
        I <- (rep(a,each=length(t))*F)^2*q/p
        y%*%t(log(p))+(O-y)%*%t(log(q))+.5*log(O%*%t(I))
    }
    grid <- seq(-6,6,.01)
    h <- 2:(length(grid)-1)
    result <- rep(NA_real_,nrow(x))
    for(start in seq(1,nrow(x),by=256)){
        ix <- start:min(nrow(x),start+255)
        f <- l(grid,y[ix,,drop=FALSE],O[ix,,drop=FALSE])
        for(j in seq_along(ix)){
            i <- ix[j]
            if (!show[i]) next
            peak <- h[f[j,h]>=f[j,h-1]&f[j,h]>=f[j,h+1]]
            fun <- function(t) as.numeric(l(t,y[i,,drop=FALSE],O[i,,drop=FALSE]))
            values <- c(-6,6,vapply(peak,function(k)optimize(fun,grid[k+c(-1,1)],maximum=TRUE,tol=1e-10)$maximum,0))
            result[i] <- values[which.max(fun(values))]
        }
    }
    result
}
people <- function(d) {
    eval(parse(text=src[at("M=jsonlite::fromJSON"):at("m=if(po)")]))
    est <- scan(file.path(d,"est"),quiet=TRUE)
    eval(parse(text=src[at("X=as.matrix(read.csv"):at(" E=suppressWarnings")]))
    stopifnot(nrow(E)==sum(keep),length(W1)==sum(keep),nrow(X)==N)
    eval(parse(text=src[at(" dl=function"):at(" pick=which")]))
    scores <- matrix(NA_real_,N,6)
    scores[keep,c(1,2,5)] <- cbind(E,W1)
    for (k in c(3,5)) for (i in pick) if(is.finite(X[i,k])){
        t0 <- X[i,k]
        scores[i,if(k==3)3 else 4] <- uniroot(dl,c(max(-6,t0-.05),min(6,t0+.05)),
            r=x[i,],map=k==3,tol=1e-11,check.conv=TRUE)$root
    }
    if(M$model %in% c("2PL","3PL"))
        scores[,6] <- binary_peak(P,x,is.finite(X[,7]))
    colnames(scores) <- c("EAP","SD","MAP","MLE","WLE_mirt","WLE_grid")
    write.csv(scores,file.path(d,"paired.csv"),row.names=FALSE,na="")
}
for(d in list.dirs(arg[1],recursive=FALSE,full.names=TRUE)){
    if(!file.exists(file.path(d,"people")) || file.exists(file.path(d,"paired.csv")))next
    cat(basename(d),tryCatch({people(d);"OK"},error=function(e)conditionMessage(e)),"\n")
    flush.console()
}
