# Independent reduced-coordinate checks. See PROTOCOL.md.
source("validation/linking_review/independent.R")
forms <- function(name) read.csv(paste0("validation/equating/fixtures/",name,".csv"))
ans <- list()
for (m in c("1PL","PCM")){
    F <- if(m=="PCM")subset(forms("irt_poly"),model=="PCM") else forms("irt_dich")
    if(m=="1PL"){
        F$a <- F$d <- 1; F$c <- 0; F$ncat <- 2
    } else {
        F$b <- 0
        for (j in 1:(max(F$ncat)-1)) F[[paste0("tau",j)]] <- F[[paste0("b",j)]]
    }
    single <- prob
    prob <- function(item,t){
        # Variable category counts: only this item's observed steps.
        single(item[,!is.na(item[1,]),drop=FALSE],t)
    }
    x <- subset(F, form=="X"); y <- subset(F, form=="Y")
    xx <- subset(x,item %in% y$item); yy <- y[match(xx$item,y$item),]
    loc <- function(f) if(m=="1PL")f$b else na.omit(unlist(f[grep("^tau",names(f))]))
    for (how in c("mean","haebara","stocking-lord"))for(sym in if(how=="mean")FALSE else c(FALSE,TRUE)){
        direction <- function(f,g,b){
            delta <- Map("-",pr(f,grid-b),pr(g,grid))
            if(how=="stocking-lord")sum(w*expected(delta)^2) else sum(w*Reduce("+",lapply(delta,function(z)rowSums(z*z))))/(if(m=="PCM")1 else 2)
        }
        B <- mean(loc(yy))-mean(loc(xx))
        if(how!="mean"){
            obj <- function(b)direction(xx,yy,b)+if(sym)direction(yy,xx,-b) else 0
            opt <- optim(0,obj,method="BFGS",hessian=TRUE,control=list(ndeps=1e-6,reltol=1e-14))
            stopifnot(opt$convergence==0,opt$hessian[1]>0)
            B <- opt$par
        }
        f <- marginal(x,grid-B); g <- marginal(y,grid)
        ranks <- round(cumsum(f)-f/2,10)
        obs <- approx(c(0,round(cumsum(g),10)),(0:length(g))-.5,xout=ranks)$y
        true <- c(0,sapply(1:(length(f)-2),function(score){
            root <- uniroot(function(t)expected(pr(x,t))-score,c(-50,50),tol=1e-13)$root
            expected(pr(y,root+B))
        }),length(g)-1)
        ans[[paste(m,how,sym)]] <- list(B=B,obs=obs,true=true)
    }
    prob <- single
}
d <- forms("irt_multi")
d <- subset(d,item %in% names(which(table(d$item)>1)))
ids <- sort(unique(d$form))
J <- matrix(0,30,30); J[cbind(1:29,2:30)] <- sqrt(1:29)
q <- eigen(J+t(J),symmetric=TRUE)
for (slope in c(1,D))for(how in c("irf","trf"))for(base in 1:2){
    loss <- function(par){
        b <- setNames(numeric(3),ids); b[-base] <- par
        consensus <- ave(d$b+b[d$form], d$item)
        delta <- plogis(slope*outer(d$b,q$values,"-"))-
                 plogis(slope*outer(consensus-b[d$form],q$values,"-"))
        if(how=="trf")delta <- rowsum(delta,d$form)
        sum(q$vectors[1,]^2*colSums(delta^2))/2
    }
    fit <- optim(c(0,0),loss,method="BFGS",hessian=TRUE,control=list(ndeps=c(1e-6,1e-6),reltol=1e-15))
    stopifnot(fit$convergence==0,min(eigen(fit$hessian,symmetric=TRUE)$values)>0)
    ans[[paste("network",slope,how,base)]] <- list(B=fit$par,Q=fit$value)
}
jsonlite::write_json(ans,"validation/linking_review/shifts.json",digits=NA,auto_unbox=TRUE)
