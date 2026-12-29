# Original base R fixed-parameter reference. Run at the repository root.
options(digits=17)
grid <- (-20:20)/5
w <- dnorm(grid)/sum(dnorm(grid))
D <- 1.7
prob <- function(item,t) {
    if ("d" %in% names(item)) {
        p <- item$c+(item$d-item$c)*plogis(D*item$a*(t-item$b))
        return(cbind(1-p,p))
    }
    tau <- unlist(item[grep("^tau",names(item))])
    # Adjacent log odds, expanded as a polynomial in the category index
    k <- 0:length(tau)
    l <- D*(outer(t-item$b,k)-matrix(c(0,cumsum(tau)),length(t),length(k),byrow=TRUE))
    p <- exp(l-apply(l,1,max))
    p/rowSums(p)
}
pr <- function(f,t) lapply(seq_len(nrow(f)),function(i) prob(f[i,],t))
expected <- function(L) Reduce("+",lapply(L,function(p) as.vector(p%*%(seq_len(ncol(p))-1))))
mass <- function(f,t) {
    v <- c(1)
    for(p in pr(f,t)) {
        # Polynomial product by collecting equal powers.
        coef <- outer(v,as.numeric(p))
        v <- as.numeric(rowsum(as.vector(coef),as.vector(row(coef)+col(coef))))
    }
    v
}
marginal <- function(f,theta) Reduce("+",Map(function(t,q) q*mass(f,t),theta,w))
check <- function(model,exact){
    df <- read.csv(paste0("examples/equating/",model,".csv"))
    x <- subset(df,form=="X")
    y <- subset(df,form=="Y")
    fixed <- model=="RSM"
    if(exact){
        y <- x
        y$b <- (if(fixed) 1 else 1.2)*x$b+.21
        if(!fixed)y$a <- x$a/1.2
    }
    xx <- x[x$item %in% y$item,]
    yy <- y[match(xx$item,y$item),]
    err <- function(x,y,t,how) {
        a <- pr(x,t)
        b <- pr(y,grid)
        if(how=="stocking-lord")return(sum(w*(expected(a)-expected(b))^2))
        sum(w*Reduce("+",Map(function(p,q) rowSums((p-q)^2),a,b)))/(if(fixed) 1 else 2)
    }
    result <- list()
    moments <- if(fixed) "mean" else c("mean/mean","mean/sigma")
    for(m in c(moments,"haebara","stocking-lord"))for(sym in if(m %in% moments) FALSE else c(FALSE,TRUE)){
        if(m %in% moments){
            A <- switch(m,mean=1,"mean/mean"=mean(xx$a)/mean(yy$a),"mean/sigma"=sd(yy$b)/sd(xx$b))
            B <- mean(yy$b)-A*mean(xx$b)
            if(fixed)B <- B+mean(unlist(yy[1,grep("^tau",names(yy))])-unlist(xx[1,grep("^tau",names(xx))]))
            curvature <- NA
        }else{
            obj <- function(u) {
                A <- if(fixed) 1 else exp(u[2])
                B <- u[1]
                val <- err(xx,yy,(grid-B)/A,m)
                if(sym)val <- val+err(yy,xx,A*grid+B,m)
                val
            }
            opt <- optim(if(fixed) 0 else c(0,0),obj,method="BFGS",control=list(reltol=1e-14,ndeps=rep(1e-6,if(fixed)1 else 2)),hessian=TRUE)
            curvature <- min(eigen(opt$hessian,symmetric=TRUE)$values)
            stopifnot(opt$convergence==0,curvature>0)
            A <- if(fixed)1 else exp(opt$par[2])
            B <- opt$par[1]
        }
        if(exact)stopifnot(abs(A-if(fixed)1 else 1.2)<1e-5,abs(B-.21)<1e-5)
        # Evaluate in the source coordinate, without transforming item parameters.
        tx <- (grid-B)/A
        f <- marginal(x,tx); g <- marginal(y,grid)
        stopifnot(abs(sum(f)-1)<1e-12,abs(sum(g)-1)<1e-12)
        ranks <- round(cumsum(f)-f/2,10)
        ose <- approx(c(0,round(cumsum(g),10)),(0:length(g))-.5,xout=ranks)$y
        target <- 0:(length(f)-1)
        tse <- sapply(target,function(k) {
            # The unit-slope RSM endpoints are limiting expected scores.
            if(fixed && k==0) return(0)
            if(fixed && k==sum(x$ncat-1)) return(sum(y$ncat-1))
            fun <- function(t)expected(pr(x,t))-k
            if(fun(-50)>=0 || fun(50)<=0) return(NA_real_)
            th <- uniroot(fun,c(-50,50),tol=1e-13)$root
            expected(pr(y,A*th+B))
        })
        method <- paste0(m,if(fixed)" (A=1)"else"")
        result[[paste(method,sym,sep=":")]] <- list(A=A,B=B,curvature=curvature,
          X=do.call(cbind,pr(x,tx)),Y=do.call(cbind,pr(y,grid)),f=f,g=g,ose=ose,tse=tse)
    }
    result
}
if (sys.nframe()==0) {
out <- list()
for(model in c("4PL","RSM"))for(exact in c(FALSE,TRUE))out[[paste(model,exact,sep=":")]] <- check(model,exact)
jsonlite::write_json(out,commandArgs(TRUE)[1],digits=NA,auto_unbox=TRUE,na="null")
}
